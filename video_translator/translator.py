import concurrent.futures
import contextlib
import inspect
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional


M2M100_MODELS = {
    "m2m100": "facebook/m2m100_418M",
    "m2m100_418m": "facebook/m2m100_418M",
    "m2m100_1.2b": "facebook/m2m100_1.2B",
}


def _normalize_lang_code(code: Optional[str]) -> Optional[str]:
    """Normalize language codes (e.g. 'zh-CN' or 'zh_CN' -> 'zh')."""
    if not code:
        return None
    c = str(code).strip().lower()
    return re.split(r"[-_]", c, maxsplit=1)[0]


def _canonical_lang_tag(code: Optional[str]) -> Optional[str]:
    if not code:
        return None
    return str(code).strip().lower().replace("_", "-")


def resolve_m2m100_repo(mode: str) -> Optional[str]:
    """Return the Hugging Face repo id for M2M100/model modes, or None for non-HF modes."""
    key = mode.strip().lower()
    if key in ("online", "google", "offline", "argos"):
        return None
    if key.startswith("model:"):
        return mode.split(":", 1)[1].strip() or M2M100_MODELS["m2m100"]
    if key in M2M100_MODELS:
        return M2M100_MODELS[key]
    raise ValueError(f"Unknown translation mode: {mode}")


def validate_translator_mode(mode: str) -> None:
    """Raise ValueError if the translation mode is unrecognized."""
    resolve_m2m100_repo(mode)


# --- Translator Classes ---

class BaseTranslator(ABC):
    def __init__(self, src_lang: Optional[str], target_lang: str):
        self.src_lang = src_lang
        self.target_lang = target_lang

    @abstractmethod
    def translate(self, text: str) -> str:
        pass


class DeepGoogleTranslator(BaseTranslator):
    _TRANSIENT_ERROR_NAMES = {
        "TooManyRequests",
        "RequestError",
        "ConnectionError",
        "Timeout",
        "ReadTimeout",
        "ConnectTimeout",
        "HTTPError",
    }

    def __init__(
        self,
        src_lang: Optional[str],
        target_lang: str,
        proxy: Optional[str] = None,
        retries: int = 2,
    ):
        super().__init__(src_lang, target_lang)
        self.proxy = proxy
        self.retries = max(0, int(retries))
        self.src = src_lang if src_lang else "auto"

    @classmethod
    def _is_transient_error(cls, exc: Exception) -> bool:
        return isinstance(exc, (ConnectionError, TimeoutError)) or (
            type(exc).__name__ in cls._TRANSIENT_ERROR_NAMES
        )

    def _build_client(self, translator_cls):
        kwargs = {}
        if self.proxy:
            try:
                sig = inspect.signature(translator_cls.__init__)
                if "proxies" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    kwargs["proxies"] = {"http": self.proxy, "https": self.proxy}
            except (TypeError, ValueError):
                pass
        return translator_cls(source=self.src, target=self.target_lang, **kwargs)

    def translate(self, text: str) -> str:
        try:
            from deep_translator import GoogleTranslator
        except ImportError:
            raise RuntimeError("deep-translator not installed. Run: pip install deep-translator")

        for attempt in range(self.retries + 1):
            client = self._build_client(GoogleTranslator)
            try:
                return client.translate(text)
            except Exception as exc:
                if attempt >= self.retries or not self._is_transient_error(exc):
                    raise
                time.sleep(0.3 * (2 ** attempt))


class ArgoTranslator(BaseTranslator):
    def __init__(self, src_lang: Optional[str], target_lang: str, auto_install: bool = False):
        super().__init__(src_lang, target_lang)

        if not self.src_lang:
            raise RuntimeError("ArgoTranslator requires 'src_lang' to be specified.")

        try:
            import argostranslate.package as argopackage
            import argostranslate.translate as argotrans
        except ImportError:
            raise RuntimeError("argostranslate not installed. Run: pip install argostranslate")

        self.argopackage = argopackage
        self.argotrans = argotrans
        self.translation_obj = self._prepare_translator(auto_install)

    def _prepare_translator(self, auto_install: bool):
        src_norm = _normalize_lang_code(self.src_lang)
        target_norm = _normalize_lang_code(self.target_lang)

        def _get_installed():
            installed = self.argotrans.get_installed_languages()
            from_l = next((l for l in installed if _normalize_lang_code(getattr(l, "code", None)) == src_norm), None)
            to_l = next((l for l in installed if _normalize_lang_code(getattr(l, "code", None)) == target_norm), None)
            if from_l and to_l:
                return from_l.get_translation(to_l)
            return None

        obj = _get_installed()
        if obj:
            return obj

        if not auto_install:
            installed = self.argotrans.get_installed_languages()
            codes = [getattr(l, "code", None) for l in installed]
            raise RuntimeError(
                f"Argos: No installed package for {self.src_lang}->{self.target_lang}. "
                f"Installed: {codes}. Use --auto-install-argos."
            )

        print(f"Argos: Target pair {self.src_lang}->{self.target_lang} not installed. Searching...", file=sys.stderr)
        self.argopackage.update_package_index()
        available = self.argopackage.get_available_packages()

        candidate = None
        for p in available:
            if (
                _normalize_lang_code(getattr(p, "from_code", None)) == src_norm
                and _normalize_lang_code(getattr(p, "to_code", None)) == target_norm
            ):
                candidate = p
                break

        if not candidate:
            raise RuntimeError(f"Argos: No exact package found in registry for {self.src_lang}->{self.target_lang}.")

        print(
            f"Argos: Installing {getattr(candidate, 'from_code', None)}->{getattr(candidate, 'to_code', None)}...",
            file=sys.stderr,
        )
        candidate.install()

        obj = _get_installed()
        if not obj:
            raise RuntimeError(
                f"Argos: Installation failed or package not recognized for {self.src_lang}->{self.target_lang}."
            )

        return obj

    def translate(self, text: str) -> str:
        return self.translation_obj.translate(text)


class M2M100Translator(BaseTranslator):
    def __init__(
        self,
        src_lang: Optional[str],
        target_lang: str,
        model_name: str = "facebook/m2m100_418M",
        device: str = "cpu",
        model_cache_dir: Optional[str] = None,
    ):
        super().__init__(src_lang, target_lang)
        if not self.src_lang:
            raise RuntimeError("M2M100Translator requires 'src_lang' to be specified.")

        from_pretrained_kwargs = {}
        if model_cache_dir:
            hf_dir = os.path.join(os.path.abspath(os.fspath(model_cache_dir)), "hugging_face")
            os.makedirs(hf_dir, exist_ok=True)
            os.environ["HF_HOME"] = hf_dir
            os.environ["HF_HUB_CACHE"] = hf_dir
            os.environ["TORCH_HOME"] = hf_dir
            from_pretrained_kwargs["cache_dir"] = hf_dir

        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            import torch
        except ImportError:
            raise RuntimeError("transformers/torch not installed.")

        self._torch = torch
        requested_device = device
        if requested_device == "auto":
            cuda = getattr(torch, "cuda", None)
            requested_device = "cuda" if (cuda is not None and cuda.is_available()) else "cpu"

        self.device = torch.device(requested_device)
        device_type = getattr(self.device, "type", str(self.device).split(":")[0])
        cuda = getattr(torch, "cuda", None)
        if device_type == "cuda" and (cuda is None or not cuda.is_available()):
            print("Warning: CUDA requested but not available. Falling back to CPU.", file=sys.stderr)
            self.device = torch.device("cpu")

        print(f"M2M100: Loading model {model_name} on {self.device}...", file=sys.stderr)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **from_pretrained_kwargs)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **from_pretrained_kwargs)
        self.model.to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()

        if not hasattr(self.tokenizer, "get_lang_id"):
            raise RuntimeError(
                f"Model '{model_name}' does not use an M2M100-compatible tokenizer (missing get_lang_id)."
            )

        src_norm = _normalize_lang_code(self.src_lang)
        target_norm = _normalize_lang_code(self.target_lang)
        try:
            self.tokenizer.get_lang_id(src_norm)
        except (KeyError, ValueError) as exc:
            raise RuntimeError(f"Unsupported source language for {model_name}: {self.src_lang!r}") from exc
        try:
            self.target_lang_id = self.tokenizer.get_lang_id(target_norm)
        except (KeyError, ValueError) as exc:
            raise RuntimeError(f"Unsupported target language for {model_name}: {self.target_lang!r}") from exc
        self.tokenizer.src_lang = src_norm

    def translate(self, text: str) -> str:
        encoded = self.tokenizer(text, return_tensors="pt", truncation=True).to(self.device)
        inference_ctx = getattr(self._torch, "inference_mode", None) or getattr(self._torch, "no_grad", None)
        ctx = inference_ctx() if callable(inference_ctx) else contextlib.nullcontext()
        with ctx:
            generated = self.model.generate(**encoded, forced_bos_token_id=self.target_lang_id)
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]


def _make_translator(mode, src_lang, target_lang, proxy, auto_install, device, model_cache_dir):
    key = mode.strip().lower()
    if key in ("online", "google"):
        return DeepGoogleTranslator(src_lang, target_lang, proxy), 8
    if key in ("offline", "argos"):
        # CTranslate2 handles CPU parallelism internally; avoid thread oversubscription/races.
        return ArgoTranslator(src_lang, target_lang, auto_install=auto_install), 1

    model_name = resolve_m2m100_repo(mode)
    # A single GPU model must only generate for one segment at a time.
    return M2M100Translator(
        src_lang,
        target_lang,
        model_name=model_name,
        device=device,
        model_cache_dir=model_cache_dir,
    ), 1


def _translation_worker():
    # Keep provider logs (including native code writing to fd 1) off the event pipe.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as events:
        os.dup2(2, 1)
        lock = threading.Lock()
        worker_t0 = time.monotonic()

        def send(*event):
            with lock:
                print(json.dumps([time.monotonic() - worker_t0, *event]), file=events, flush=True)

        try:
            send("ready", None)
            paths, texts, options = json.load(sys.stdin)
            sys.path[:] = paths
            translator, workers = _make_translator(**options)

            def translate(item):
                index, text = item
                try:
                    send("started", index)
                    result = translator.translate(text) if text else ""
                    if text and (not isinstance(result, str) or not result.strip()):
                        raise ValueError("provider returned an empty translation")
                    send("translated", index, result)
                except Exception as exc:
                    send("failed", index, str(exc))

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(translate, enumerate(texts)))
        except Exception as exc:
            send("failed", None, str(exc))


def _collect_translations(events, total, timeout, process=None):
    parent_epoch = None
    results = [None] * total
    deadlines = {}
    completed = 0

    def timeout_error(index):
        return RuntimeError(f"Translation timed out for segment {index + 1}/{total} after {timeout}s")

    while completed < total:
        first = min(deadlines, key=deadlines.get, default=None)
        remaining = None if first is None else max(0.0, deadlines[first] - time.monotonic())
        try:
            line = events.get(timeout=remaining)
        except queue.Empty:
            raise timeout_error(first) from None
        if line is None:
            code = None
            if process is not None:
                code = process.poll()
                if code is None:
                    try:
                        code = process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        code = None
            detail = f" (exit code {code})" if code is not None else ""
            raise RuntimeError(f"Translation worker exited before returning all segments{detail}")

        try:
            payload = json.loads(line)
            if not isinstance(payload, list) or len(payload) < 3:
                raise ValueError("malformed event payload")
            elapsed, kind, index, *data = payload
            if not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed):
                raise ValueError("invalid event timestamp")
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Invalid response from translation worker") from exc

        if parent_epoch is None:
            parent_epoch = time.monotonic() - elapsed
        event_time = parent_epoch + elapsed

        if kind == "ready":
            continue
        if first is not None and event_time > deadlines[first]:
            raise timeout_error(first)
        if kind == "failed":
            message = data[0] if data else "unknown error"
            where = " during setup" if index is None else f" for segment {index + 1}/{total}"
            raise RuntimeError(f"Translation failed{where}: {message}")
        if kind == "started":
            if not isinstance(index, int) or not (0 <= index < total):
                raise RuntimeError("Invalid response from translation worker")
            deadlines[index] = event_time + timeout
        elif kind == "translated":
            if index not in deadlines or not data:
                raise RuntimeError("Invalid response from translation worker")
            del deadlines[index]
            results[index] = data[0]
            completed += 1
            print(f"\rTranslated segment {completed}/{total}", end="", flush=True)
        else:
            raise RuntimeError("Invalid response from translation worker")
    return results


def translate_segments(
    segments: List[Dict],
    target_lang: str,
    mode: str = "online",
    proxy: Optional[str] = None,
    timeout: float = 10.0,
    src_lang: Optional[str] = None,
    auto_install: bool = False,
    device: str = "cpu",
    model_cache_dir: Optional[str] = None,
) -> List[Dict]:
    """Translate each segment within its own deadline, preserving order and metadata."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise RuntimeError("Translation timeout must be a positive, finite number of seconds")
    try:
        validate_translator_mode(mode)
    except ValueError as exc:
        raise RuntimeError(f"Translation failed during setup: {exc}") from exc
    if not segments:
        return segments

    texts = [(segment.get("text") or "").strip() for segment in segments]
    if not any(texts):
        for segment in segments:
            segment["translated_text"] = ""
        return segments

    if src_lang and _canonical_lang_tag(src_lang) == _canonical_lang_tag(target_lang):
        for segment, text in zip(segments, texts):
            segment["translated_text"] = text
        return segments

    options = dict(
        mode=mode,
        src_lang=src_lang,
        target_lang=target_lang,
        proxy=proxy,
        auto_install=auto_install,
        device=device,
        model_cache_dir=os.fspath(model_cache_dir) if model_cache_dir else None,
    )
    env = os.environ.copy()
    if proxy:
        env.update(HTTP_PROXY=proxy, HTTPS_PROXY=proxy, http_proxy=proxy, https_proxy=proxy)
    env["PYTHONIOENCODING"] = "utf-8"
    # GoogleTranslator has no request-timeout hook. Keep the provider's HTTP behavior
    # and isolate the batch so a blocked request or native model can be stopped.
    with subprocess.Popen(
        [sys.executable, __file__],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        env=env,
    ) as process:
        events = queue.Queue()

        def read_events():
            try:
                for line in process.stdout:
                    events.put(line)
            finally:
                events.put(None)

        reader = threading.Thread(target=read_events, daemon=True)
        reader.start()
        try:
            with process.stdin:
                paths = [path for path in sys.path if isinstance(path, str)]
                json.dump([paths, texts, options], process.stdin)
            results = _collect_translations(events, len(texts), timeout, process=process)
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        except BrokenPipeError as exc:
            raise RuntimeError("Translation worker exited during setup") from exc
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            reader.join()

    for segment, translated in zip(segments, results):
        segment["translated_text"] = translated
    print()
    return segments


if __name__ == "__main__":
    _translation_worker()
