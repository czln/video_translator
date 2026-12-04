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
from typing import Dict, List, Optional, Tuple


DEFAULT_TRANSLATION_MODE = "hy-mt"
DEFAULT_HF_TRANSLATION_REPO = "tencent/HY-MT1.5-1.8B"
DEFAULT_LLM_API_BASE = "http://127.0.0.1:11434/v1"

HYMT_MODELS = {
    "hy-mt": "tencent/HY-MT1.5-1.8B",
    "hy-mt_1.8b": "tencent/HY-MT1.5-1.8B",
    "hy-mt_7b": "tencent/HY-MT1.5-7B",
    "hy-mt1.5_1.8b": "tencent/HY-MT1.5-1.8B",
    "hy-mt1.5_7b": "tencent/HY-MT1.5-7B",
    "hy-mt2": "tencent/Hy-MT2-1.8B",
    "hy-mt2_1.8b": "tencent/Hy-MT2-1.8B",
    "hy-mt2_7b": "tencent/Hy-MT2-7B",
}

TRANSLATEGEMMA_MODELS = {
    "translategemma": "google/translategemma-4b-it",
    "translategemma_4b": "google/translategemma-4b-it",
    "translategemma_12b": "google/translategemma-12b-it",
    "translategemma_27b": "google/translategemma-27b-it",
}

NLLB_MODELS = {
    "nllb": "facebook/nllb-200-distilled-600M",
    "nllb_600m": "facebook/nllb-200-distilled-600M",
    "nllb_1.3b": "facebook/nllb-200-distilled-1.3B",
    "nllb_3.3b": "facebook/nllb-200-3.3B",
}

M2M100_MODELS = {
    "m2m100": "facebook/m2m100_418M",
    "m2m100_418m": "facebook/m2m100_418M",
    "m2m100_1.2b": "facebook/m2m100_1.2B",
}

ALL_HF_TRANSLATION_MODELS = {
    **HYMT_MODELS,
    **TRANSLATEGEMMA_MODELS,
    **NLLB_MODELS,
    **M2M100_MODELS,
}

# Common ISO 639-1 / regional tags mapped to FLORES-200 codes used by NLLB-200.
NLLB_LANG_CODES = {
    "ar": "arb_Arab",
    "bg": "bul_Cyrl",
    "bn": "ben_Beng",
    "ca": "cat_Latn",
    "cs": "ces_Latn",
    "da": "dan_Latn",
    "de": "deu_Latn",
    "el": "ell_Grek",
    "en": "eng_Latn",
    "es": "spa_Latn",
    "et": "est_Latn",
    "fa": "pes_Arab",
    "fi": "fin_Latn",
    "fr": "fra_Latn",
    "he": "heb_Hebr",
    "hi": "hin_Deva",
    "hr": "hrv_Latn",
    "hu": "hun_Latn",
    "id": "ind_Latn",
    "it": "ita_Latn",
    "iw": "heb_Hebr",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "lt": "lit_Latn",
    "lv": "lvs_Latn",
    "ms": "zsm_Latn",
    "nb": "nob_Latn",
    "nl": "nld_Latn",
    "no": "nob_Latn",
    "pl": "pol_Latn",
    "pt": "por_Latn",
    "ro": "ron_Latn",
    "ru": "rus_Cyrl",
    "sk": "slk_Latn",
    "sl": "slv_Latn",
    "sr": "srp_Cyrl",
    "sv": "swe_Latn",
    "sw": "swh_Latn",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "th": "tha_Thai",
    "tl": "tgl_Latn",
    "tr": "tur_Latn",
    "uk": "ukr_Cyrl",
    "ur": "urd_Arab",
    "vi": "vie_Latn",
    "zh": "zho_Hans",
    "zh-cn": "zho_Hans",
    "zh-hans": "zho_Hans",
    "zh-sg": "zho_Hans",
    "zh-tw": "zho_Hant",
    "zh-hk": "zho_Hant",
    "zh-mo": "zho_Hant",
    "zh-hant": "zho_Hant",
}

# Language display names (English, Chinese) used by HY-MT and LLM prompt templates.
LANGUAGE_DISPLAY_NAMES: Dict[str, Tuple[str, str]] = {
    "ar": ("Arabic", "阿拉伯语"),
    "cs": ("Czech", "捷克语"),
    "da": ("Danish", "丹麦语"),
    "de": ("German", "德语"),
    "el": ("Greek", "希腊语"),
    "en": ("English", "英语"),
    "es": ("Spanish", "西班牙语"),
    "fa": ("Persian", "波斯语"),
    "fi": ("Finnish", "芬兰语"),
    "fr": ("French", "法语"),
    "he": ("Hebrew", "希伯来语"),
    "hi": ("Hindi", "印地语"),
    "hu": ("Hungarian", "匈牙利语"),
    "id": ("Indonesian", "印尼语"),
    "it": ("Italian", "意大利语"),
    "ja": ("Japanese", "日语"),
    "ko": ("Korean", "韩语"),
    "ms": ("Malay", "马来语"),
    "nl": ("Dutch", "荷兰语"),
    "no": ("Norwegian", "挪威语"),
    "pl": ("Polish", "波兰语"),
    "pt": ("Portuguese", "葡萄牙语"),
    "ro": ("Romanian", "罗马尼亚语"),
    "ru": ("Russian", "俄语"),
    "sv": ("Swedish", "瑞典语"),
    "th": ("Thai", "泰语"),
    "tl": ("Filipino", "菲律宾语"),
    "tr": ("Turkish", "土耳其语"),
    "uk": ("Ukrainian", "乌克兰语"),
    "ur": ("Urdu", "乌尔都语"),
    "vi": ("Vietnamese", "越南语"),
    "zh": ("Chinese", "中文"),
    "zh-cn": ("Simplified Chinese", "简体中文"),
    "zh-hans": ("Simplified Chinese", "简体中文"),
    "zh-tw": ("Traditional Chinese", "繁体中文"),
    "zh-hk": ("Traditional Chinese", "繁体中文"),
    "zh-hant": ("Traditional Chinese", "繁体中文"),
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


def _format_bcp47_tag(code: str) -> str:
    """Format BCP-47 tags for TranslateGemma (e.g. 'zh_cn' -> 'zh-CN', 'en' -> 'en')."""
    parts = re.split(r"[-_]", str(code).strip())
    if not parts:
        return ""
    formatted = [parts[0].lower()]
    for part in parts[1:]:
        if len(part) == 2:
            formatted.append(part.upper())
        elif len(part) == 4:
            formatted.append(part.title())
        else:
            formatted.append(part.lower())
    return "-".join(formatted)


def _resolve_nllb_lang(code: Optional[str]) -> str:
    if not code:
        raise RuntimeError("NLLBTranslator requires non-empty source and target language codes.")
    raw = str(code).strip()
    if re.fullmatch(r"[A-Za-z]{3}_[A-Za-z]{4}", raw):
        lang, script = raw.split("_", 1)
        return f"{lang.lower()}_{script.title()}"
    canonical = _canonical_lang_tag(raw)
    if canonical in NLLB_LANG_CODES:
        return NLLB_LANG_CODES[canonical]
    base = _normalize_lang_code(raw)
    if base in NLLB_LANG_CODES:
        return NLLB_LANG_CODES[base]
    raise RuntimeError(
        f"Unsupported NLLB-200 language code {code!r}. Pass a standard ISO code (e.g. 'en', 'zh', 'zh-TW') "
        "or a FLORES-200 code (e.g. 'eng_Latn', 'zho_Hans')."
    )


def _language_display_name(code: str, chinese: bool = False) -> str:
    canonical = _canonical_lang_tag(code)
    if canonical in LANGUAGE_DISPLAY_NAMES:
        return LANGUAGE_DISPLAY_NAMES[canonical][1 if chinese else 0]
    base = _normalize_lang_code(code)
    if base in LANGUAGE_DISPLAY_NAMES:
        return LANGUAGE_DISPLAY_NAMES[base][1 if chinese else 0]
    return str(code).strip()


def resolve_hf_translation_repo(mode: str) -> Optional[str]:
    """Return the Hugging Face repo id for HF translation modes, or None for non-HF modes."""
    key = mode.strip().lower()
    if key in ("online", "google", "offline", "argos", "llm", "openai"):
        return None
    if key.startswith("model:"):
        return mode.split(":", 1)[1].strip() or DEFAULT_HF_TRANSLATION_REPO
    if key in ALL_HF_TRANSLATION_MODELS:
        return ALL_HF_TRANSLATION_MODELS[key]
    raise ValueError(f"Unknown translation mode: {mode}")


# Backward-compatible alias
resolve_m2m100_repo = resolve_hf_translation_repo


def _infer_hf_backend(repo_id: str) -> str:
    lower = repo_id.lower()
    if "hy-mt" in lower or "hymt" in lower:
        return "hy-mt"
    if "translategemma" in lower:
        return "translategemma"
    if "nllb" in lower:
        return "nllb"
    return "m2m100"


def validate_translator_mode(mode: str) -> None:
    """Raise ValueError if the translation mode is unrecognized."""
    resolve_hf_translation_repo(mode)


def _prepare_hf_cache(model_cache_dir: Optional[str], local_files_only: bool = True) -> Dict[str, object]:
    offline_val = "1" if local_files_only else "0"
    os.environ["HF_HUB_OFFLINE"] = offline_val
    os.environ["TRANSFORMERS_OFFLINE"] = offline_val
    kwargs: Dict[str, object] = {}
    if local_files_only:
        kwargs["local_files_only"] = True
    if model_cache_dir:
        hf_dir = os.path.join(os.path.abspath(os.fspath(model_cache_dir)), "hugging_face")
        os.makedirs(hf_dir, exist_ok=True)
        os.environ["HF_HOME"] = hf_dir
        os.environ["HF_HUB_CACHE"] = hf_dir
        os.environ["TORCH_HOME"] = hf_dir
        kwargs["cache_dir"] = hf_dir
    return kwargs


def _raise_hf_load_error(exc: Exception, model_name: str, local_files_only: bool) -> None:
    low = str(exc).lower()
    if local_files_only and any(
        token in low for token in ("local_files_only", "offline", "cannot find", "localentrynotfound", "not found")
    ):
        raise RuntimeError(
            f"Model '{model_name}' is not available in local cache (offline mode). "
            "Run '--download-models' first, or pass '--allow-download'."
        ) from exc
    if any(token in low for token in ("401", "403", "gated", "unauthorized")):
        raise RuntimeError(
            f"Failed to access gated model {model_name}. Accept its license on Hugging Face "
            "and authenticate with `huggingface-cli login` or HF_TOKEN."
        ) from exc
    raise exc


def _resolve_torch_device(torch_mod, device: str):
    cuda = getattr(torch_mod, "cuda", None)
    cuda_available = bool(cuda is not None and cuda.is_available())
    requested = device
    if requested == "auto":
        requested = "cuda" if cuda_available else "cpu"
    resolved = torch_mod.device(requested)
    device_type = getattr(resolved, "type", str(resolved).split(":")[0])
    if device_type == "cuda" and not cuda_available:
        print("Warning: CUDA requested but not available. Falling back to CPU.", file=sys.stderr)
        resolved = torch_mod.device("cpu")
        device_type = "cpu"
    return resolved, device_type


def _select_torch_dtype(torch_mod, device_type: str):
    if device_type != "cuda":
        return None
    cuda = getattr(torch_mod, "cuda", None)
    bf16_supported = getattr(cuda, "is_bf16_supported", None)
    if callable(bf16_supported) and bf16_supported():
        dtype = getattr(torch_mod, "bfloat16", None)
        if dtype is not None:
            return dtype
    return getattr(torch_mod, "float16", None)


def _inference_context(torch_mod):
    ctx_fn = getattr(torch_mod, "inference_mode", None) or getattr(torch_mod, "no_grad", None)
    return ctx_fn() if callable(ctx_fn) else contextlib.nullcontext()


def _move_inputs_to_device(encoded, device):
    if hasattr(encoded, "to") and callable(encoded.to):
        return encoded.to(device)
    if isinstance(encoded, dict):
        return {k: (v.to(device) if hasattr(v, "to") and callable(v.to) else v) for k, v in encoded.items()}
    return encoded


def _first_sequence_length(encoded) -> int:
    input_ids = encoded["input_ids"]
    shape = getattr(input_ids, "shape", None)
    if shape is not None:
        return int(shape[-1])
    return len(input_ids[0])


# --- Translator Classes ---

class BaseTranslator(ABC):
    def __init__(self, src_lang: Optional[str], target_lang: str):
        self.src_lang = src_lang
        self.target_lang = target_lang

    @abstractmethod
    def translate(self, text: str) -> str:
        pass

    def translate_with_context(self, text: str, context: Optional[List[str]] = None) -> str:
        return self.translate(text)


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
        local_files_only: bool = True,
    ):
        super().__init__(src_lang, target_lang)
        if not self.src_lang:
            raise RuntimeError("M2M100Translator requires 'src_lang' to be specified.")

        from_pretrained_kwargs = _prepare_hf_cache(model_cache_dir, local_files_only=local_files_only)

        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            import torch
        except ImportError:
            raise RuntimeError("transformers/torch not installed.")

        self._torch = torch
        self.device, device_type = _resolve_torch_device(torch, device)
        self.dtype = _select_torch_dtype(torch, device_type)

        print(f"M2M100: Loading model {model_name} on {self.device}...", file=sys.stderr)

        model_kwargs = dict(from_pretrained_kwargs)
        if self.dtype is not None:
            model_kwargs["torch_dtype"] = self.dtype

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, **from_pretrained_kwargs)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **model_kwargs)
        except Exception as exc:
            _raise_hf_load_error(exc, model_name, local_files_only)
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
        encoded = _move_inputs_to_device(self.tokenizer(text, return_tensors="pt", truncation=True), self.device)
        with _inference_context(self._torch):
            generated = self.model.generate(**encoded, forced_bos_token_id=self.target_lang_id)
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]


class NLLBTranslator(BaseTranslator):
    def __init__(
        self,
        src_lang: Optional[str],
        target_lang: str,
        model_name: str = "facebook/nllb-200-distilled-600M",
        device: str = "cpu",
        model_cache_dir: Optional[str] = None,
        local_files_only: bool = True,
    ):
        super().__init__(src_lang, target_lang)
        if not self.src_lang:
            raise RuntimeError("NLLBTranslator requires 'src_lang' to be specified.")

        src_flores = _resolve_nllb_lang(self.src_lang)
        target_flores = _resolve_nllb_lang(self.target_lang)
        from_pretrained_kwargs = _prepare_hf_cache(model_cache_dir, local_files_only=local_files_only)

        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            import torch
        except ImportError:
            raise RuntimeError("transformers/torch not installed.")

        self._torch = torch
        self.device, device_type = _resolve_torch_device(torch, device)
        self.dtype = _select_torch_dtype(torch, device_type)

        print(f"NLLB-200: Loading model {model_name} on {self.device}...", file=sys.stderr)

        model_kwargs = dict(from_pretrained_kwargs)
        if self.dtype is not None:
            model_kwargs["torch_dtype"] = self.dtype

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, **from_pretrained_kwargs)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **model_kwargs)
        except Exception as exc:
            _raise_hf_load_error(exc, model_name, local_files_only)
        self.model.to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()

        target_id = None
        if hasattr(self.tokenizer, "convert_tokens_to_ids"):
            target_id = self.tokenizer.convert_tokens_to_ids(target_flores)
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        if target_id is None or (unk_id is not None and target_id == unk_id):
            lang_map = getattr(self.tokenizer, "lang_code_to_id", None)
            if isinstance(lang_map, dict):
                target_id = lang_map.get(target_flores)
        if target_id is None or (unk_id is not None and target_id == unk_id):
            raise RuntimeError(f"Unsupported NLLB-200 target language token {target_flores!r} for {model_name}")

        self.tokenizer.src_lang = src_flores
        self.target_lang_id = target_id

    def translate(self, text: str) -> str:
        encoded = _move_inputs_to_device(self.tokenizer(text, return_tensors="pt", truncation=True), self.device)
        with _inference_context(self._torch):
            generated = self.model.generate(**encoded, forced_bos_token_id=self.target_lang_id)
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0]


class HYMTTranslator(BaseTranslator):
    """Tencent Hunyuan MT (HY-MT1.5 / Hy-MT2) causal LLM translator with context support."""

    def __init__(
        self,
        src_lang: Optional[str],
        target_lang: str,
        model_name: str = DEFAULT_HF_TRANSLATION_REPO,
        device: str = "cpu",
        model_cache_dir: Optional[str] = None,
        max_new_tokens: int = 512,
        local_files_only: bool = True,
    ):
        super().__init__(src_lang, target_lang)
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        from_pretrained_kwargs = _prepare_hf_cache(model_cache_dir, local_files_only=local_files_only)

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
        except ImportError:
            raise RuntimeError("transformers/torch not installed.")

        self._torch = torch
        self.device, device_type = _resolve_torch_device(torch, device)
        self.dtype = _select_torch_dtype(torch, device_type)

        print(f"HY-MT: Loading model {model_name} on {self.device}...", file=sys.stderr)

        model_kwargs = dict(from_pretrained_kwargs)
        if self.dtype is not None:
            model_kwargs["torch_dtype"] = self.dtype

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, **from_pretrained_kwargs)
            self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        except Exception as exc:
            _raise_hf_load_error(exc, model_name, local_files_only)
        self.model.to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()

        self._involves_zh = (
            _normalize_lang_code(self.src_lang) == "zh"
            or _normalize_lang_code(self.target_lang) == "zh"
        )
        self._target_name = _language_display_name(self.target_lang, chinese=self._involves_zh)

    def _build_prompt(self, text: str, context: Optional[List[str]] = None) -> str:
        clean_context = [line.strip() for line in (context or []) if line and line.strip()]
        if clean_context:
            ctx_block = "\n".join(clean_context)
            if self._involves_zh:
                return (
                    f"{ctx_block}\n"
                    f"参考上面的信息，把下面的文本翻译为{self._target_name}，"
                    f"注意不需要翻译上文，也不要额外解释：\n{text}"
                )
            return (
                f"{ctx_block}\n"
                f"Refer to the context above and translate the following segment into {self._target_name}, "
                f"without translating the context or adding any explanation:\n{text}"
            )

        if self._involves_zh:
            return f"将以下文本翻译为{self._target_name}，注意只需要输出翻译后的结果，不要额外解释：\n{text}"
        return f"Translate the following segment into {self._target_name}, without additional explanation.\n{text}"

    def translate_with_context(self, text: str, context: Optional[List[str]] = None) -> str:
        prompt = self._build_prompt(text, context)
        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                formatted = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                formatted = prompt
        else:
            formatted = prompt

        encoded = _move_inputs_to_device(self.tokenizer(formatted, return_tensors="pt", truncation=True), self.device)
        input_len = _first_sequence_length(encoded)
        gen_kwargs = {"max_new_tokens": self.max_new_tokens, "do_sample": False}
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if pad_id is None and eos_id is not None:
            gen_kwargs["pad_token_id"] = eos_id

        with _inference_context(self._torch):
            outputs = self.model.generate(**encoded, **gen_kwargs)
        generated_ids = outputs[0][input_len:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def translate(self, text: str) -> str:
        return self.translate_with_context(text, context=None)


class TranslateGemmaTranslator(BaseTranslator):
    """Google TranslateGemma translator using the official chat template."""

    def __init__(
        self,
        src_lang: Optional[str],
        target_lang: str,
        model_name: str = "google/translategemma-4b-it",
        device: str = "cpu",
        model_cache_dir: Optional[str] = None,
        max_new_tokens: int = 512,
        local_files_only: bool = True,
    ):
        super().__init__(src_lang, target_lang)
        if not self.src_lang:
            raise RuntimeError("TranslateGemmaTranslator requires 'src_lang' to be specified.")

        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.src_code = _format_bcp47_tag(self.src_lang)
        self.target_code = _format_bcp47_tag(self.target_lang)
        from_pretrained_kwargs = _prepare_hf_cache(model_cache_dir, local_files_only=local_files_only)

        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "TranslateGemma requires torch and transformers>=4.49.0 (with AutoModelForImageTextToText)."
            ) from exc

        self._torch = torch
        self.device, device_type = _resolve_torch_device(torch, device)
        self.dtype = _select_torch_dtype(torch, device_type)

        print(f"TranslateGemma: Loading model {model_name} on {self.device}...", file=sys.stderr)

        model_kwargs = dict(from_pretrained_kwargs)
        if self.dtype is not None:
            model_kwargs["torch_dtype"] = self.dtype

        try:
            self.processor = AutoProcessor.from_pretrained(model_name, **from_pretrained_kwargs)
            self.model = AutoModelForImageTextToText.from_pretrained(model_name, **model_kwargs)
        except Exception as exc:
            _raise_hf_load_error(exc, model_name, local_files_only)

        self.model.to(self.device)
        if hasattr(self.model, "eval"):
            self.model.eval()

    def translate(self, text: str) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "source_lang_code": self.src_code,
                        "target_lang_code": self.target_code,
                        "text": text,
                    }
                ],
            }
        ]
        encoded = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        )
        encoded = _move_inputs_to_device(encoded, self.device)
        input_len = _first_sequence_length(encoded)
        with _inference_context(self._torch):
            outputs = self.model.generate(**encoded, max_new_tokens=self.max_new_tokens, do_sample=False)
        generated_ids = outputs[0][input_len:]
        return self.processor.decode(generated_ids, skip_special_tokens=True).strip()


class OpenAICompatibleTranslator(BaseTranslator):
    """Translate via any OpenAI-compatible /v1/chat/completions endpoint (Ollama, vLLM, cloud APIs)."""

    def __init__(
        self,
        src_lang: Optional[str],
        target_lang: str,
        api_base: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        proxy: Optional[str] = None,
        timeout: float = 30.0,
        retries: int = 2,
    ):
        super().__init__(src_lang, target_lang)
        self.api_base = (api_base or os.getenv("OPENAI_BASE_URL") or DEFAULT_LLM_API_BASE).rstrip("/")
        self.model = model or os.getenv("OPENAI_MODEL")
        if not self.model:
            raise RuntimeError(
                "LLM translator requires --llm-model (or OPENAI_MODEL env var), "
                "e.g. 'translategemma:4b' or 'qwen3:8b'."
            )
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or "EMPTY"
        self.proxies = {"http": proxy, "https": proxy} if proxy else None
        self.timeout = timeout
        self.retries = max(0, int(retries))
        self._target_name = _language_display_name(self.target_lang, chinese=False)

    def translate_with_context(self, text: str, context: Optional[List[str]] = None) -> str:
        try:
            import requests
        except ImportError:
            raise RuntimeError("requests not installed. Run: pip install requests")

        clean_context = [line.strip() for line in (context or []) if line and line.strip()]
        src_hint = f" from {_language_display_name(self.src_lang)}" if self.src_lang else ""
        system_prompt = (
            f"You are a professional subtitle translator. Translate the given subtitle segment{src_hint} "
            f"into natural {self._target_name}. Output ONLY the translated subtitle text with no quotes, "
            "numbering, or commentary."
        )
        if clean_context:
            ctx_block = "\n".join(clean_context)
            user_prompt = (
                f"Previous subtitle lines for context only (DO NOT translate these):\n{ctx_block}\n\n"
                f"Translate this subtitle line into {self._target_name}:\n{text}"
            )
        else:
            user_prompt = text

        url = f"{self.api_base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        for attempt in range(self.retries + 1):
            try:
                response = requests.post(
                    url, json=payload, headers=headers, proxies=self.proxies, timeout=self.timeout
                )
                if response.status_code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    time.sleep(0.3 * (2 ** attempt))
                    continue
                response.raise_for_status()
                body = response.json()
                return body["choices"][0]["message"]["content"].strip()
            except Exception as exc:
                is_transient = isinstance(exc, (ConnectionError, TimeoutError)) or (
                    type(exc).__name__ in {"ConnectionError", "Timeout", "ReadTimeout", "ConnectTimeout"}
                )
                if attempt >= self.retries or not is_transient:
                    raise
                time.sleep(0.3 * (2 ** attempt))

    def translate(self, text: str) -> str:
        return self.translate_with_context(text, context=None)


def _make_translator(
    mode,
    src_lang,
    target_lang,
    proxy,
    auto_install,
    device,
    model_cache_dir,
    llm_api_base=None,
    llm_model=None,
    llm_api_key=None,
    timeout=30.0,
    local_files_only=True,
):
    key = mode.strip().lower()
    if key in ("online", "google"):
        return DeepGoogleTranslator(src_lang, target_lang, proxy), 8
    if key in ("offline", "argos"):
        # CTranslate2 handles CPU parallelism internally; avoid thread oversubscription/races.
        return ArgoTranslator(src_lang, target_lang, auto_install=auto_install), 1
    if key in ("llm", "openai"):
        return OpenAICompatibleTranslator(
            src_lang,
            target_lang,
            api_base=llm_api_base,
            model=llm_model,
            api_key=llm_api_key,
            proxy=proxy,
            timeout=timeout,
        ), 4

    model_name = resolve_hf_translation_repo(mode)
    backend = _infer_hf_backend(model_name)
    hf_kwargs = dict(
        model_name=model_name,
        device=device,
        model_cache_dir=model_cache_dir,
        local_files_only=local_files_only,
    )
    # A single local GPU/PyTorch model must generate for one segment at a time.
    if backend == "hy-mt":
        return HYMTTranslator(src_lang, target_lang, **hf_kwargs), 1
    if backend == "translategemma":
        return TranslateGemmaTranslator(src_lang, target_lang, **hf_kwargs), 1
    if backend == "nllb":
        return NLLBTranslator(src_lang, target_lang, **hf_kwargs), 1
    return M2M100Translator(src_lang, target_lang, **hf_kwargs), 1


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
            context_window = max(0, int(options.pop("context_window", 3)))
            translator, workers = _make_translator(**options)

            def translate(item):
                index, text = item
                try:
                    send("started", index)
                    if text:
                        context = (
                            [t for t in texts[max(0, index - context_window):index] if t]
                            if context_window > 0
                            else None
                        )
                        result = translator.translate_with_context(text, context=context)
                    else:
                        result = ""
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
            if not isinstance(index, int) or isinstance(index, bool) or not (0 <= index < total):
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
    mode: str = DEFAULT_TRANSLATION_MODE,
    proxy: Optional[str] = None,
    timeout: float = 30.0,
    src_lang: Optional[str] = None,
    auto_install: bool = False,
    device: str = "cpu",
    model_cache_dir: Optional[str] = None,
    context_window: int = 3,
    llm_api_base: Optional[str] = None,
    llm_model: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    local_files_only: bool = True,
) -> List[Dict]:
    """Translate each segment within its own deadline, preserving order and metadata."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise RuntimeError("Translation timeout must be a positive, finite number of seconds")
    if context_window < 0:
        raise RuntimeError("context_window must be a non-negative integer")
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
        context_window=context_window,
        llm_api_base=llm_api_base,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        timeout=timeout,
        local_files_only=bool(local_files_only),
    )
    env = os.environ.copy()
    if proxy:
        env.update(HTTP_PROXY=proxy, HTTPS_PROXY=proxy, http_proxy=proxy, https_proxy=proxy)
    env["PYTHONIOENCODING"] = "utf-8"
    offline_val = "1" if local_files_only else "0"
    env["HF_HUB_OFFLINE"] = offline_val
    env["TRANSFORMERS_OFFLINE"] = offline_val
    # Isolate translation so a blocked request or native model can always be stopped cleanly.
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
