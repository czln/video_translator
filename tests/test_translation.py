import os
import sys
import tempfile
import textwrap
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from video_translator.translator import (
    DeepGoogleTranslator,
    M2M100Translator,
    _collect_translations,
    _normalize_lang_code,
    translate_segments,
)


class TranslationTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.modules = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(sys, "path", [str(self.modules), *sys.path]))
        self.write_module("deep_translator.py", """
            import os
            import time

            class GoogleTranslator:
                def __init__(self, source, target):
                    self.source = source
                    self.target = target

                def translate(self, text):
                    if text == 'fail':
                        raise OSError('provider unavailable')
                    if text == 'hang':
                        with open(os.environ['TRANSLATION_TEST_PID'], 'w') as pid_file:
                            pid_file.write(str(os.getpid()))
                        time.sleep(3)
                    if text == 'late':
                        time.sleep(0.36)
                    if text == 'empty':
                        return None
                    if text == 'slow':
                        time.sleep(0.18)
                    if text == 'proxy':
                        from urllib.request import getproxies_environment
                        return getproxies_environment()['https']
                    return f'{self.source}/{self.target}/{text}'
        """)

    def write_module(self, name, code):
        path = self.modules / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(code), encoding="utf-8")

    def test_online_success_keeps_order_and_uses_proxy(self):
        segments = [{"text": " slow "}, {"text": "  "}, {"text": "proxy"}]
        before = os.environ.get("HTTPS_PROXY")
        with patch.dict(os.environ, https_proxy="http://old.invalid:3128"):
            result = translate_segments(segments, "fr", proxy="http://example.invalid:3128")
            self.assertEqual(os.environ["https_proxy"], "http://old.invalid:3128")
        self.assertIs(result, segments)
        self.assertEqual([s["translated_text"] for s in result],
                         ["auto/fr/slow", "", "http://example.invalid:3128"])
        self.assertEqual(os.environ.get("HTTPS_PROXY"), before)

    def test_provider_failure_aborts_without_partial_results(self):
        segments = [{"text": "first"}, {"text": "fail"}]
        with self.assertRaisesRegex(RuntimeError, "segment 2/2.*provider unavailable"):
            translate_segments(segments, "fr")
        self.assertTrue(all("translated_text" not in s for s in segments))

    def test_missing_translation_for_nonempty_text_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "segment 1/1"):
            translate_segments([{"text": "empty"}], "fr")

    def test_hung_provider_exits_promptly(self):
        pid_file = self.modules / "worker.pid"
        started = time.monotonic()
        with patch.dict(os.environ, TRANSLATION_TEST_PID=str(pid_file)):
            with self.assertRaisesRegex(RuntimeError, "segment 1/1.*0.1"):
                translate_segments([{"text": "hang"}], "fr", timeout=0.1)
        self.assertLess(time.monotonic() - started, 2)
        if os.name == "posix":
            pid = int(pid_file.read_text())
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_overlapping_segments_keep_their_original_deadlines(self):
        segments = [{"text": "slow"}, {"text": "late"}]
        with self.assertRaisesRegex(RuntimeError, "segment 2/2.*0.25"):
            translate_segments(segments, "fr", timeout=0.25)

    def test_queue_wait_does_not_consume_a_segments_deadline(self):
        segments = [{"text": "slow"} for _ in range(16)]
        translate_segments(segments, "fr", timeout=0.30)
        self.assertEqual([s["translated_text"] for s in segments], ["auto/fr/slow"] * 16)

    def test_argos_translation_failure_reaches_caller(self):
        self.write_module("argostranslate/__init__.py", "")
        self.write_module("argostranslate/package.py", "")
        self.write_module("argostranslate/translate.py", """
            class Language:
                def __init__(self, code):
                    self.code = code

                def get_translation(self, target):
                    return self

                def translate(self, text):
                    raise ValueError('Argos inference failed')

            def get_installed_languages():
                return [Language('en'), Language('fr')]
        """)
        with self.assertRaisesRegex(RuntimeError, "segment 1/1.*Argos inference failed"):
            translate_segments([{"text": "source"}], "fr", src_lang="en", mode="argos")

    def test_model_selection_preserves_canonical_repository_case(self):
        self.write_module("torch.py", "device = str")
        self.write_module("transformers.py", """
            class AutoTokenizer:
                @classmethod
                def from_pretrained(cls, model_name, **options):
                    raise RuntimeError('requested ' + model_name)

            AutoModelForSeq2SeqLM = AutoTokenizer
        """)
        for mode, repo in [("m2m100", "facebook/m2m100_418M"),
                           ("m2m100_418M", "facebook/m2m100_418M"),
                           ("m2m100_1.2B", "facebook/m2m100_1.2B"),
                           ("model:MyOrg/Custom", "MyOrg/Custom")]:
            with self.subTest(mode=mode):
                with self.assertRaises(RuntimeError) as exc:
                    translate_segments([{"text": "text"}], "fr", src_lang="en", mode=mode)
                self.assertIn("requested " + repo, str(exc.exception))

    def test_normalize_lang_code_handles_underscore_and_hyphen(self):
        self.assertEqual(_normalize_lang_code("zh-CN"), "zh")
        self.assertEqual(_normalize_lang_code("zh_CN"), "zh")
        self.assertEqual(_normalize_lang_code("EN_us"), "en")
        self.assertIsNone(_normalize_lang_code(None))

    def test_deep_google_translator_forwards_proxy_and_retries_transient_errors(self):
        attempts = []

        class TooManyRequests(Exception):
            pass

        class FakeGoogleTranslator:
            def __init__(self, source, target, proxies=None):
                self.source = source
                self.target = target
                self.proxies = proxies

            def translate(self, text):
                attempts.append((self.proxies, text))
                if len(attempts) == 1:
                    raise TooManyRequests("rate limited")
                return f"ok:{text}"

        with patch.dict(sys.modules, {"deep_translator": type("M", (), {"GoogleTranslator": FakeGoogleTranslator})}), \
             patch("video_translator.translator.time.sleep"):
            translator = DeepGoogleTranslator("en", "fr", proxy="http://proxy.test:8080", retries=2)
            self.assertEqual(translator.translate("hello"), "ok:hello")
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0][0], {"http": "http://proxy.test:8080", "https": "http://proxy.test:8080"})

    def test_m2m100_indexed_cuda_fallback_eval_truncation_and_tokenizer_check(self):
        class FakeDevice:
            def __init__(self, spec):
                self.spec = spec
                self.type = spec.split(":")[0]

            def __str__(self):
                return self.spec

        class FakeEncoded(dict):
            def to(self, device):
                self["device"] = str(device)
                return self

        class FakeTokenizer:
            def __init__(self):
                self.src_lang = None
                self.call_kwargs = None

            def get_lang_id(self, code):
                return {"en": 1, "zh": 2}[code]

            def __call__(self, text, **kwargs):
                self.call_kwargs = kwargs
                return FakeEncoded(input_ids=[[1, 2]])

            def batch_decode(self, generated, skip_special_tokens=True):
                return [f"decoded:{generated}"]

        class FakeModel:
            def __init__(self):
                self.eval_called = False
                self.moved_to = None

            def to(self, device):
                self.moved_to = str(device)
                return self

            def eval(self):
                self.eval_called = True

            def generate(self, **kwargs):
                return kwargs["forced_bos_token_id"]

        fake_tokenizer = FakeTokenizer()
        fake_model = FakeModel()
        in_inference = []

        class InferenceCtx:
            def __enter__(self):
                in_inference.append(True)

            def __exit__(self, *args):
                in_inference.append(False)

        fake_torch = type(
            "FakeTorch",
            (),
            {
                "device": FakeDevice,
                "cuda": type("Cuda", (), {"is_available": staticmethod(lambda: False)}),
                "inference_mode": staticmethod(lambda: InferenceCtx()),
            },
        )
        fake_transformers = type(
            "FakeTransformers",
            (),
            {
                "AutoTokenizer": type("AT", (), {"from_pretrained": classmethod(lambda cls, name, **kw: fake_tokenizer)}),
                "AutoModelForSeq2SeqLM": type("AM", (), {"from_pretrained": classmethod(lambda cls, name, **kw: fake_model)}),
            },
        )

        with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
            translator = M2M100Translator("en", "zh_CN", device="cuda:0")
            self.assertEqual(str(translator.device), "cpu")
            self.assertEqual(fake_model.moved_to, "cpu")
            self.assertTrue(fake_model.eval_called)
            self.assertEqual(translator.translate("hello"), "decoded:2")
            self.assertTrue(fake_tokenizer.call_kwargs["truncation"])
            self.assertEqual(in_inference, [True, False])

        # Non-M2M100 tokenizer (missing get_lang_id) raises a clear RuntimeError.
        bad_transformers = type(
            "BadTransformers",
            (),
            {
                "AutoTokenizer": type("AT", (), {"from_pretrained": classmethod(lambda cls, name, **kw: object())}),
                "AutoModelForSeq2SeqLM": type("AM", (), {"from_pretrained": classmethod(lambda cls, name, **kw: FakeModel())}),
            },
        )
        with patch.dict(sys.modules, {"torch": fake_torch, "transformers": bad_transformers}):
            with self.assertRaisesRegex(RuntimeError, "missing get_lang_id"):
                M2M100Translator("en", "fr", model_name="custom/non-m2m", device="cpu")

    def test_empty_and_same_language_short_circuit_without_subprocess(self):
        with patch("video_translator.translator.subprocess.Popen") as popen:
            empty_segs = [{"text": "   "}, {"text": ""}]
            translate_segments(empty_segs, "fr", mode="m2m100")
            self.assertEqual([s["translated_text"] for s in empty_segs], ["", ""])

            same_segs = [{"text": "hello"}]
            translate_segments(same_segs, "EN", src_lang="en", mode="argos")
            self.assertEqual(same_segs[0]["translated_text"], "hello")
            popen.assert_not_called()

        # zh-CN -> zh-TW must NOT be treated as identical language.
        diff_variant = [{"text": "hello"}]
        translate_segments(diff_variant, "zh-TW", src_lang="zh-CN", mode="online")
        self.assertEqual(diff_variant[0]["translated_text"], "zh-CN/zh-TW/hello")

    def test_collect_translations_handles_relative_timestamps_and_reports_exit_code(self):
        import json
        import queue

        events = queue.Queue()
        events.put(json.dumps([0.0, "ready", None]))
        events.put(json.dumps([0.05, "started", 0]))
        events.put(json.dumps([0.10, "translated", 0, "bonjour"]))
        self.assertEqual(_collect_translations(events, 1, timeout=1.0), ["bonjour"])

        crashed = queue.Queue()
        crashed.put(None)
        fake_proc = type("Proc", (), {"poll": lambda self: -9})()
        with self.assertRaisesRegex(RuntimeError, r"exit code -9"):
            _collect_translations(crashed, 1, timeout=1.0, process=fake_proc)


if __name__ == "__main__":
    unittest.main()
