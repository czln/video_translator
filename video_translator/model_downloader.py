import gc
import inspect
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from copy import deepcopy
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from .transcriber import DEFAULT_ASR_MODEL, resolve_openai_whisper_model

# NOTE: Do not import `huggingface_hub` at module scope,
# otherwise it may initialize before we set environment variables and
# the HF mirror/endpoint settings may not take effect.

MANIFEST_FILENAME = "model_manifest.json"
DEFAULT_TRANSLATION_REPO = "tencent/HY-MT1.5-1.8B"

CURATED_WHISPER_MAP = {
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}

CURATED_TRANSLATION_REPOS = [
    DEFAULT_TRANSLATION_REPO,
    "tencent/HY-MT1.5-7B",
    "facebook/nllb-200-distilled-600M",
    "facebook/nllb-200-distilled-1.3B",
    "google/translategemma-4b-it",
    "google/translategemma-12b-it",
    "facebook/m2m100_418M",
    "facebook/m2m100_1.2B",
]

DEFAULT_MANIFEST = {
    "last_updated": None,
    # Default manifest mappings (GPU-first: includes large-v3 and large-v3-turbo)
    "whisper_map": {
        "tiny": "Systran/faster-whisper-tiny",
        "base": "Systran/faster-whisper-base",
        "small": "Systran/faster-whisper-small",
        "medium": "Systran/faster-whisper-medium",
        "large-v2": "Systran/faster-whisper-large-v2",
        "large-v3": "Systran/faster-whisper-large-v3",
        **CURATED_WHISPER_MAP,
    },
    # Additional snapshots beyond the default alignment model selected by WhisperX.
    "alignment_repos": [],
    "translation_repos": list(CURATED_TRANSLATION_REPOS),
}


def _supports_kwarg(func, name: str) -> bool:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


class ManifestManager:
    """Manage loading, saving, and network updates for the model manifest file."""

    def __init__(self, root_dir: str):
        self.filepath = os.path.join(root_dir, MANIFEST_FILENAME)
        self.data = self._load()

    def _load(self) -> Dict[str, Any]:
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                # Reset to default if the manifest structure is invalid or too old.
                if not isinstance(data, dict) or not isinstance(data.get("whisper_map"), dict):
                    return deepcopy(DEFAULT_MANIFEST)
                return data
            except Exception as e:
                print(f"Warning: Failed to load manifest {self.filepath}: {e}", file=sys.stderr)
        return deepcopy(DEFAULT_MANIFEST)

    def save(self):
        parent = os.path.dirname(self.filepath) or "."
        os.makedirs(parent, exist_ok=True)
        with TemporaryDirectory(dir=parent) as scratch:
            temporary = os.path.join(scratch, MANIFEST_FILENAME)
            with open(temporary, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
            os.replace(temporary, self.filepath)
        print(f"Manifest saved to: {self.filepath}")

    def update_from_network(self, proxy: Optional[str] = None, mirror: Optional[str] = None):
        """Connect to the Hugging Face API to discover new models and update the manifest."""
        print("Connecting to Hugging Face API to update model list...")

        # 1. Set environment variables (must be done before importing HfApi)
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        if proxy:
            os.environ.update(http_proxy=proxy, https_proxy=proxy, HTTP_PROXY=proxy, HTTPS_PROXY=proxy)
        if mirror:
            mirror = mirror.rstrip("/")
            os.environ["HF_ENDPOINT"] = mirror
            print(f"Using Mirror: {mirror}")

        from huggingface_hub import HfApi

        api_kwargs = {}
        if mirror and _supports_kwarg(HfApi, "endpoint"):
            api_kwargs["endpoint"] = mirror
        api = HfApi(**api_kwargs)

        def model_ids(author, search, limit):
            for model in api.list_models(author=author, search=search, limit=limit):
                yield getattr(model, "id", None) or model.modelId

        print("Searching for Systran/faster-whisper models...")
        prefix = "Systran/faster-whisper-"
        whisper_map = self.data.get("whisper_map")
        if not isinstance(whisper_map, dict):
            whisper_map = deepcopy(DEFAULT_MANIFEST["whisper_map"])
            self.data["whisper_map"] = whisper_map
        for repo in model_ids("Systran", "faster-whisper", 50):
            if repo.startswith(prefix):
                whisper_map[repo[len(prefix):]] = repo
        # Preserve curated turbo mappings hosted outside the Systran namespace.
        for alias, repo in CURATED_WHISPER_MAP.items():
            whisper_map.setdefault(alias, repo)

        print("Searching for translation models (HY-MT, NLLB-200, M2M100)...")
        discovered = set()
        for author, query, limit, needle in (
            ("tencent", "HY-MT", 20, "hy-mt"),
            ("facebook", "nllb-200-distilled", 20, "nllb-200"),
            ("facebook", "m2m100", 20, "m2m100"),
        ):
            for repo in model_ids(author, query, limit):
                low = repo.lower()
                if needle in low and "ggml" not in low and "gguf" not in low:
                    discovered.add(repo)

        if discovered:
            merged = list(CURATED_TRANSLATION_REPOS)
            for repo in sorted(discovered):
                if repo not in merged:
                    merged.append(repo)
            self.data["translation_repos"] = [DEFAULT_TRANSLATION_REPO] + [
                repo for repo in merged if repo != DEFAULT_TRANSLATION_REPO
            ]

        self.data["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.save()
        print("Update successful!")

    @property
    def whisper_map(self) -> Dict[str, str]:
        mapping = self.data.get("whisper_map")
        return mapping if isinstance(mapping, dict) else deepcopy(DEFAULT_MANIFEST["whisper_map"])

    @property
    def whisper_sizes(self) -> List[str]:
        keys = list(self.whisper_map.keys())
        priority = ["tiny", "base", "small", "medium", "large-v2", "large-v3", "large-v3-turbo", "turbo"]
        res = [k for k in priority if k in keys]
        res += [k for k in keys if k not in priority]
        return res

    @property
    def translation_repos(self) -> List[str]:
        repos = self.data.get("translation_repos")
        if not isinstance(repos, list):
            repos = DEFAULT_MANIFEST["translation_repos"]
        if DEFAULT_TRANSLATION_REPO in repos:
            return [DEFAULT_TRANSLATION_REPO] + [r for r in repos if r != DEFAULT_TRANSLATION_REPO]
        return [DEFAULT_TRANSLATION_REPO, *repos]

    @property
    def alignment_repos(self) -> List[str]:
        repos = self.data.get("alignment_repos")
        return list(repos) if isinstance(repos, list) else deepcopy(DEFAULT_MANIFEST["alignment_repos"])


class ModelDownloader:
    def __init__(self, proxy: Optional[str] = None, hf_mirror: Optional[str] = None):
        self.proxy = proxy
        self.proxies = {"http": proxy, "https": proxy} if proxy else None
        self.hf_mirror = hf_mirror.rstrip("/") if hf_mirror else None

        if proxy:
            os.environ.update(http_proxy=proxy, https_proxy=proxy, HTTP_PROXY=proxy, HTTPS_PROXY=proxy)

        if self.hf_mirror:
            os.environ["HF_ENDPOINT"] = self.hf_mirror
            print(f"Hugging Face mirror set as: {self.hf_mirror}")

    def download_all_models(
        self,
        save_root: str = "./model-cache",
        model_size: str = DEFAULT_ASR_MODEL,
        include_openai_whisper: bool = False,
        include_faster_whisper: bool = True,
        include_alignment: bool = True,
        include_m2m100: bool = True,
        include_translation: Optional[bool] = None,
        specific_translation_repo: Optional[str] = None,
        alignment_languages: Optional[List[str]] = None,
    ) -> List[str]:

        results = []
        save_root = os.path.abspath(os.fspath(save_root))
        os.makedirs(save_root, exist_ok=True)

        # Load the manifest
        manifest = ManifestManager(save_root)
        print(f"Using manifest from: {manifest.filepath}")

        whisper_dir = os.path.join(save_root, "whisper")
        hf_dir = os.path.join(save_root, "hugging_face")
        os.makedirs(whisper_dir, exist_ok=True)
        os.makedirs(hf_dir, exist_ok=True)
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        os.environ["HF_HOME"] = hf_dir
        os.environ["HF_HUB_CACHE"] = hf_dir
        os.environ["TORCH_HOME"] = hf_dir

        failures = []

        @contextmanager
        def attempt(label):
            print(f"Downloading {label}...")
            try:
                yield
            except Exception as exc:
                failures.append(f"{label}: {exc}")

        def download_snapshot(repo_id):
            with attempt(repo_id):
                from huggingface_hub import snapshot_download

                kwargs = dict(repo_id=repo_id, cache_dir=hf_dir, repo_type="model")
                if self.hf_mirror and _supports_kwarg(snapshot_download, "endpoint"):
                    kwargs["endpoint"] = self.hf_mirror
                results.append(snapshot_download(**kwargs))

        if include_openai_whisper:
            openai_size = resolve_openai_whisper_model(model_size)
            label = f"OpenAI Whisper: {openai_size}"
            with attempt(label):
                import whisper

                loaded = whisper.load_model(openai_size, device="cpu", download_root=whisper_dir)
                del loaded
                gc.collect()
                results.append(label)

        if include_faster_whisper:
            repo_id = manifest.whisper_map.get(model_size)
            if repo_id:
                download_snapshot(repo_id)
            else:
                # Faster Whisper resolves aliases such as "large" using its installed model map.
                with attempt(f"Faster Whisper: {model_size}"):
                    from faster_whisper.utils import download_model

                    results.append(download_model(model_size, cache_dir=hf_dir))

        if include_alignment:
            languages = list(alignment_languages) if alignment_languages is not None else ["en"]
            for lang in languages:
                label = "WhisperX English alignment" if lang == "en" else f"WhisperX alignment ({lang})"
                with attempt(label):
                    import whisperx

                    loaded = whisperx.load_align_model(language_code=lang, device="cpu", model_dir=hf_dir)
                    del loaded
                    gc.collect()
                    results.append(label)
            for repo in manifest.alignment_repos:
                download_snapshot(repo)

        do_translation = include_m2m100 if include_translation is None else include_translation
        if do_translation:
            download_snapshot(specific_translation_repo or DEFAULT_TRANSLATION_REPO)

        if failures:
            raise RuntimeError("Prefetch failed:\n" + "\n".join(failures))
        return results

    def download(self, source, save_dir="./models", filename=None, repo_type="model"):
        os.makedirs(save_dir, exist_ok=True)

        if source.startswith("http://") or source.startswith("https://"):
            return self._download_from_url(source, save_dir, filename)
        else:
            return self._download_from_hf(source, filename, save_dir, repo_type)

    def _download_from_url(self, url, save_dir, filename=None):
        import requests
        from tqdm import tqdm

        try:
            if not filename:
                filename = os.path.basename(urlparse(url).path)
            if not filename or filename in (".", "..") or os.path.basename(filename) != filename:
                raise ValueError(f"Invalid download filename: {filename!r}")

            file_path = os.path.join(save_dir, filename)
            first_byte = os.path.getsize(file_path) if os.path.isfile(file_path) else 0
            headers = {"Accept-Encoding": "identity"}
            if first_byte:
                headers["Range"] = f"bytes={first_byte}-"

            print(f"Downloading URL: {url}")
            with requests.get(url, headers=headers, stream=True, proxies=self.proxies, timeout=60) as response:
                content_range = response.headers.get("Content-Range", "")
                if (
                    response.status_code == 416
                    and os.path.isfile(file_path)
                    and content_range == f"bytes */{first_byte}"
                ):
                    return file_path
                response.raise_for_status()

                if response.status_code == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if not match:
                        raise ValueError(f"Invalid Content-Range: {content_range!r}")
                    start, end, total_size = map(int, match.groups())
                    if start != first_byte or end < start or end != total_size - 1:
                        raise ValueError(f"Unexpected Content-Range: {content_range!r}")
                elif response.status_code == 200:
                    # The server may ignore Range and return the entire file.
                    first_byte = 0
                    length = response.headers.get("Content-Length")
                    content_encoding = (response.headers.get("Content-Encoding") or "").strip().lower()
                    total_size = int(length) if length and content_encoding in ("", "identity") else None
                else:
                    raise ValueError(f"Unexpected HTTP status {response.status_code}")

                bytes_written = 0
                with open(file_path, "ab" if first_byte else "wb") as f:
                    with tqdm(total=total_size, unit="B", unit_scale=True, initial=first_byte) as progress:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            f.write(chunk)
                            bytes_written += len(chunk)
                            progress.update(len(chunk))
                final_size = first_byte + bytes_written
                if total_size is not None and final_size != total_size:
                    raise OSError(f"Incomplete download: expected {total_size} bytes, got {final_size}")
            return file_path
        except Exception as e:
            print(f"URL Download failed: {e}", file=sys.stderr)
            return None

    def _download_from_hf(self, repo_id, filename, save_dir, repo_type):
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        endpoint = self.hf_mirror or os.getenv("HF_ENDPOINT", "original web site")
        print(f"Downloading from Hugging Face ({endpoint}): {repo_id}...")

        from huggingface_hub import hf_hub_download, snapshot_download

        try:
            if filename:
                kwargs = dict(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type=repo_type,
                    local_dir=save_dir,
                )
                if self.hf_mirror and _supports_kwarg(hf_hub_download, "endpoint"):
                    kwargs["endpoint"] = self.hf_mirror
                return hf_hub_download(**kwargs)
            else:
                kwargs = dict(
                    repo_id=repo_id,
                    revision="main",
                    cache_dir=save_dir,
                    repo_type=repo_type,
                )
                if self.hf_mirror and _supports_kwarg(snapshot_download, "endpoint"):
                    kwargs["endpoint"] = self.hf_mirror
                return snapshot_download(**kwargs)
        except Exception as e:
            print(f"HF Download failed: {e}", file=sys.stderr)
            return None
