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
    HYMTTranslator,
    M2M100Translator,
    NLLBTranslator,
    OpenAICompatibleTranslator,
    TranslateGemmaTranslator,
    _collect_translations,
    _normalize_lang_code,
    resolve_hf_translation_repo,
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
            result = translate_segments(segments, "fr", mode="online", proxy="http://example.invalid:3128")
            self.assertEqual(os.environ["https_proxy"], "http://old.invalid:3128")
        self.assertIs(result, segments)
        self.assertEqual([s["translated_text"] for s in result],
                         ["auto/fr/slow", "", "http://example.invalid:3128"])
        self.assertEqual(os.environ.get("HTTPS_PROXY"), before)

    def test_provider_failure_aborts_without_partial_results(self):
        segments = [{"text": "first"}, {"text": "fail"}]
        with self.assertRaisesRegex(RuntimeError, "segment 2/2.*provider unavailable"):
            translate_segments(segments, "fr", mode="online")
        self.assertTrue(all("translated_text" not in s for s in segments))

    def test_missing_translation_for_nonempty_text_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "segment 1/1"):
            translate_segments([{"text": "empty"}], "fr", mode="online")

    def test_hung_provider_exits_promptly(self):
        pid_file = self.modules / "worker.pid"
        started = time.monotonic()
        with patch.dict(os.environ, TRANSLATION_TEST_PID=str(pid_file)):
            with self.assertRaisesRegex(RuntimeError, "segment 1/1.*0.1"):
                translate_segments([{"text": "hang"}], "fr", mode="online", timeout=0.1)
        self.assertLess(time.monotonic() - started, 2)
        if os.name == "posix":
            pid = int(pid_file.read_text())
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_overlapping_segments_keep_their_original_deadlines(self):
        segments = [{"text": "slow"}, {"text": "late"}]
        with self.assertRaisesRegex(RuntimeError, "segment 2/2.*0.25"):
            translate_segments(segments, "fr", mode="online", timeout=0.25)

    def test_queue_wait_does_not_consume_a_segments_deadline(self):
        segments = [{"text": "slow"} for _ in range(16)]
        translate_segments(segments, "fr", mode="online", timeout=0.30)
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

    def test_resolve_hf_translation_repo_supports_all_gpu_model_families(self):
        cases = {
            "hy-mt": "tencent/HY-MT1.5-1.8B",
            "hy-mt_7b": "tencent/HY-MT1.5-7B",
            "hy-mt2": "tencent/Hy-MT2-1.8B",
            "translategemma": "google/translategemma-4b-it",
            "translategemma_12b": "google/translategemma-12b-it",
            "nllb": "facebook/nllb-200-distilled-600M",
            "nllb_1.3b": "facebook/nllb-200-distilled-1.3B",
            "m2m100": "facebook/m2m100_418M",
            "online": None,
            "llm": None,
        }
        for mode, expected in cases.items():
            with self.subTest(mode=mode):
                self.assertEqual(resolve_hf_translation_repo(mode), expected)

    def test_nllb_translator_maps_languages_and_uses_gpu_bf16(self):
        loaded_kwargs = {}

        class FakeDevice:
            def __init__(self, spec):
                self.spec = spec
                self.type = spec.split(":")[0]

            def __str__(self):
                return self.spec

        class FakeEncoded(dict):
            def to(self, device):
                return self

        class FakeTokenizer:
            unk_token_id = 3

            def __init__(self):
                self.src_lang = None

            def convert_tokens_to_ids(self, token):
                return {"zho_Hant": 256201, "eng_Latn": 256047}.get(token, self.unk_token_id)

            def __call__(self, text, **kwargs):
                return FakeEncoded(input_ids=[[1, 2]])

            def batch_decode(self, generated, skip_special_tokens=True):
                return [f"nllb:{self.src_lang}->{generated}"]

        class FakeModel:
            def to(self, device):
                return self

            def eval(self):
                pass

            def generate(self, **kwargs):
                return kwargs["forced_bos_token_id"]

        fake_torch = type(
            "FakeTorch",
            (),
            {
                "device": FakeDevice,
                "bfloat16": "bf16",
                "float16": "fp16",
                "cuda": type(
                    "Cuda",
                    (),
                    {
                        "is_available": staticmethod(lambda: True),
                        "is_bf16_supported": staticmethod(lambda: True),
                    },
                ),
            },
        )
        fake_transformers = type(
            "FakeTransformers",
            (),
            {
                "AutoTokenizer": type("AT", (), {"from_pretrained": classmethod(lambda cls, name, **kw: FakeTokenizer())}),
                "AutoModelForSeq2SeqLM": type(
                    "AM",
                    (),
                    {
                        "from_pretrained": classmethod(
                            lambda cls, name, **kw: (loaded_kwargs.update(kw) or FakeModel())
                        )
                    },
                ),
            },
        )

        with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
            translator = NLLBTranslator("en", "zh-TW", device="cuda:0")
            self.assertEqual(loaded_kwargs.get("torch_dtype"), "bf16")
            self.assertEqual(translator.translate("hello"), "nllb:eng_Latn->256201")
            with self.assertRaisesRegex(RuntimeError, "Unsupported NLLB-200 language code"):
                NLLBTranslator("xx-unknown", "zh", device="cpu")

    def test_hymt_translator_uses_official_context_prompt_and_slices_output(self):
        seen_prompts = []

        class FakeDevice:
            def __init__(self, spec):
                self.spec = spec
                self.type = spec.split(":")[0]

        class FakeEncoded(dict):
            def to(self, device):
                return self

        class FakeTokenizer:
            pad_token_id = None
            eos_token_id = 2

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                seen_prompts.append(messages[0]["content"])
                return f"<chat>{messages[0]['content']}</chat>"

            def __call__(self, text, **kwargs):
                return FakeEncoded(input_ids=[[10, 11, 12]])

            def decode(self, token_ids, skip_special_tokens=True):
                return "译文:" + ",".join(map(str, token_ids))

        class FakeModel:
            def to(self, device):
                return self

            def eval(self):
                pass

            def generate(self, **kwargs):
                return [[10, 11, 12, 99, 100]]

        fake_torch = type(
            "FakeTorch",
            (),
            {
                "device": FakeDevice,
                "float16": "fp16",
                "cuda": type(
                    "Cuda",
                    (),
                    {
                        "is_available": staticmethod(lambda: True),
                        "is_bf16_supported": staticmethod(lambda: False),
                    },
                ),
            },
        )
        fake_transformers = type(
            "FakeTransformers",
            (),
            {
                "AutoTokenizer": type("AT", (), {"from_pretrained": classmethod(lambda cls, name, **kw: FakeTokenizer())}),
                "AutoModelForCausalLM": type("AM", (), {"from_pretrained": classmethod(lambda cls, name, **kw: FakeModel())}),
            },
        )

        with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
            translator = HYMTTranslator("en", "zh", device="cuda")
            self.assertEqual(translator.dtype, "fp16")
            self.assertEqual(translator.translate("Hello"), "译文:99,100")
            self.assertEqual(translator.translate_with_context("He agreed.", context=["John called."]), "译文:99,100")
        self.assertIn("将以下文本翻译为中文", seen_prompts[0])
        self.assertIn("John called.", seen_prompts[1])
        self.assertIn("参考上面的信息", seen_prompts[1])

    def test_translategemma_uses_official_messages_and_handles_gated_error(self):
        captured = {}

        class FakeDevice:
            def __init__(self, spec):
                self.spec = spec
                self.type = spec.split(":")[0]

        class FakeEncoded(dict):
            def to(self, device):
                return self

        class FakeProcessor:
            def apply_chat_template(self, messages, **kwargs):
                captured["messages"] = messages
                return FakeEncoded(input_ids=[[1, 2]])

            def decode(self, token_ids, skip_special_tokens=True):
                return "Hallo Welt"

        class FakeModel:
            def to(self, device):
                return self

            def eval(self):
                pass

            def generate(self, **kwargs):
                return [[1, 2, 42, 43]]

        fake_torch = type(
            "FakeTorch",
            (),
            {"device": FakeDevice, "cuda": type("Cuda", (), {"is_available": staticmethod(lambda: False)})},
        )
        fake_transformers = type(
            "FakeTransformers",
            (),
            {
                "AutoProcessor": type("AP", (), {"from_pretrained": classmethod(lambda cls, name, **kw: FakeProcessor())}),
                "AutoModelForImageTextToText": type("AM", (), {"from_pretrained": classmethod(lambda cls, name, **kw: FakeModel())}),
            },
        )

        with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
            translator = TranslateGemmaTranslator("en", "de_de", device="cpu")
            self.assertEqual(translator.translate("Hello world"), "Hallo Welt")
        entry = captured["messages"][0]["content"][0]
        self.assertEqual(entry["source_lang_code"], "en")
        self.assertEqual(entry["target_lang_code"], "de-DE")
        self.assertEqual(entry["text"], "Hello world")

        gated_transformers = type(
            "GatedTransformers",
            (),
            {
                "AutoProcessor": type(
                    "AP",
                    (),
                    {"from_pretrained": classmethod(lambda cls, name, **kw: (_ for _ in ()).throw(OSError("403 gated repo")))},
                ),
                "AutoModelForImageTextToText": object,
            },
        )
        with patch.dict(sys.modules, {"torch": fake_torch, "transformers": gated_transformers}):
            with self.assertRaisesRegex(RuntimeError, "gated model"):
                TranslateGemmaTranslator("en", "de", device="cpu")

    def test_openai_compatible_translator_sends_context_and_retries_429(self):
        calls = []

        class FakeResponse:
            def __init__(self, status_code, body):
                self.status_code = status_code
                self._body = body

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise OSError(f"HTTP {self.status_code}")

            def json(self):
                return self._body

        def fake_post(url, json, headers, proxies, timeout):
            calls.append((url, json, headers))
            if len(calls) == 1:
                return FakeResponse(429, {})
            return FakeResponse(200, {"choices": [{"message": {"content": "你好世界"}}]})

        with patch.dict(sys.modules, {"requests": type("R", (), {"post": staticmethod(fake_post)})}), \
             patch("video_translator.translator.time.sleep"):
            translator = OpenAICompatibleTranslator(
                "en", "zh", api_base="http://127.0.0.1:11434/v1/", model="translategemma:4b", api_key="secret"
            )
            result = translator.translate_with_context("Hello world", context=["Opening scene."])
        self.assertEqual(result, "你好世界")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], "http://127.0.0.1:11434/v1/chat/completions")
        self.assertEqual(calls[0][2]["Authorization"], "Bearer secret")
        self.assertIn("Opening scene.", calls[0][1]["messages"][1]["content"])

    def test_subprocess_passes_context_window_to_hymt_translator(self):
        self.write_module("torch.py", """
            class _Cuda:
                @staticmethod
                def is_available():
                    return False
            cuda = _Cuda()
            device = str
        """)
        self.write_module("transformers.py", """
            class _Encoded(dict):
                def to(self, device):
                    return self

            class _Tok:
                pad_token_id = 0
                eos_token_id = 2

                def __call__(self, text, **kwargs):
                    self._last = text
                    return _Encoded(input_ids=[[1]])

                def decode(self, ids, skip_special_tokens=True):
                    return 'HAS_CTX' if ('参考上面的信息' in self._last and 'Line one' in self._last) else 'NO_CTX'

            class _Model:
                def to(self, device):
                    return self
                def eval(self):
                    pass
                def generate(self, **kwargs):
                    return [[1, 9]]

            class AutoTokenizer:
                @classmethod
                def from_pretrained(cls, model_name, **kwargs):
                    return _Tok()

            class AutoModelForCausalLM:
                @classmethod
                def from_pretrained(cls, model_name, **kwargs):
                    return _Model()
        """)
        segs = [{"text": "Line one"}, {"text": "Line two"}]
        translate_segments(segs, "zh", src_lang="en", mode="hy-mt", context_window=2)
        self.assertEqual([s["translated_text"] for s in segs], ["NO_CTX", "HAS_CTX"])

    def test_translate_segments_defaults_to_offline_hymt_and_surfaces_cache_hint(self):
        self.write_module("torch.py", """
            class _Cuda:
                @staticmethod
                def is_available():
                    return False
            cuda = _Cuda()
            device = str
        """)
        self.write_module("transformers.py", """
            import os

            class AutoTokenizer:
                @classmethod
                def from_pretrained(cls, model_name, **kwargs):
                    if kwargs.get("local_files_only") and os.environ.get("HF_HUB_OFFLINE") == "1":
                        raise OSError(f"LocalEntryNotFoundError for {model_name}")
                    raise RuntimeError(f"online_load:{model_name}:{os.environ.get('HF_HUB_OFFLINE')}")

            AutoModelForCausalLM = AutoTokenizer
        """)
        with self.assertRaisesRegex(RuntimeError, "tencent/HY-MT1.5-1.8B.*offline mode.*--download-models"):
            translate_segments([{"text": "hello"}], "zh", src_lang="en")

        with self.assertRaisesRegex(RuntimeError, "online_load:tencent/HY-MT1.5-1.8B:0"):
            translate_segments([{"text": "hello"}], "zh", src_lang="en", local_files_only=False)


if __name__ == "__main__":
    unittest.main()
