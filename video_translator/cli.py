import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

from .model_downloader import ModelDownloader
from .srt import write_srt
from .transcriber import resolve_device, transcribe_with_language
from .translator import resolve_m2m100_repo, translate_segments, validate_translator_mode

# Try importing ffmpeg-python, handle case where user hasn't installed it
try:
    import ffmpeg
except ImportError:
    ffmpeg = None


def _json_default(value):
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _source_version(path):
    stat = path.stat()
    return {
        "path": str(path.resolve()), "device": stat.st_dev, "inode": stat.st_ino,
        "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns,
    }


def _cache_path(directory, input_path, kind, *key):
    # JSON preserves boundaries between language, model and path components.
    identity = json.dumps([str(input_path.resolve()), *key], ensure_ascii=True)
    digest = hashlib.sha256(identity.encode()).hexdigest()[:24]
    return directory / f"{input_path.stem[:40]}.{kind}.{digest}.json"


def _load_cache(path, source):
    try:
        with path.open(encoding="utf-8") as cache:
            data = json.load(cache)
        if data.get("source") == source and isinstance(data.get("segments"), list):
            return data
    except (OSError, ValueError, AttributeError):
        pass
    return None


def _load_audio_source(meta_path):
    try:
        with meta_path.open(encoding="utf-8") as meta:
            data = json.load(meta)
        if isinstance(data, dict):
            return data.get("source")
    except (OSError, ValueError):
        pass
    return None


def _save_cache(path, source, **payload):
    # Publish a complete JSON file even if another process is using this cache.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as cache:
            temporary = Path(cache.name)
            json.dump({"source": source, **payload}, cache, ensure_ascii=False, default=_json_default)
        os.replace(temporary, path)
        temporary = None
    except (OSError, TypeError, ValueError) as exc:
        print(f"Could not save cache {path}: {exc}", file=sys.stderr)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def _audio_for(input_path, cache_dir, source, force):
    cached_audio = None
    cached_meta = None
    if cache_dir is not None:
        path_key = hashlib.sha256(str(input_path.resolve()).encode()).hexdigest()[:24]
        prefix = f"{input_path.stem[:40]}.{path_key}"
        cached_audio = cache_dir / f"{prefix}.audio.wav"
        cached_meta = cache_dir / f"{prefix}.audio.json"
        if (
            not force
            and cached_audio.is_file()
            and cached_audio.stat().st_size
            and _load_audio_source(cached_meta) == source
        ):
            print(f"Reusing cached audio: {cached_audio}")
            yield str(cached_audio)
            return

    with tempfile.TemporaryDirectory(dir=cache_dir) as scratch:
        wav = Path(scratch) / "audio.wav"
        print("Extracting audio...")
        extract_audio(str(input_path), str(wav))
        if cached_audio is not None:
            os.replace(wav, cached_audio)
            _save_cache(cached_meta, source)
            wav = cached_audio
        yield str(wav)


def _resolve_device(device: str) -> str:
    """Resolve 'auto' device to actual device string."""
    return resolve_device(device)


def _configure_model_cache_env(model_cache_dir):
    if not model_cache_dir:
        return None
    root = os.path.abspath(model_cache_dir)
    whisper_dir = os.path.join(root, "whisper")
    hf_dir = os.path.join(root, "hugging_face")
    os.makedirs(whisper_dir, exist_ok=True)
    os.makedirs(hf_dir, exist_ok=True)
    os.environ["HF_HOME"] = hf_dir
    os.environ["HF_HUB_CACHE"] = hf_dir
    os.environ["TORCH_HOME"] = hf_dir
    return root


def extract_audio(video_path: str, out_audio_path: str) -> None:
    """Extract mono 16k WAV using ffmpeg-python."""
    if ffmpeg is None:
        raise ImportError("ffmpeg-python is not installed. Run: pip install ffmpeg-python")

    try:
        # Construct the ffmpeg command graph
        # equivalent to: ffmpeg -y -i input -ar 16000 -ac 1 -vn output.wav
        (
            ffmpeg
            .input(video_path)
            .output(out_audio_path, ar=16000, ac=1, vn=None)
            .overwrite_output()
            .run(quiet=True)
        )
    except FileNotFoundError as e:
        raise RuntimeError("ffmpeg executable not found in PATH. Please install ffmpeg.") from e
    except ffmpeg.Error as e:
        print("FFmpeg Error!", file=sys.stderr)
        if e.stderr:
            print(e.stderr.decode("utf-8", errors="replace"), file=sys.stderr)
        raise RuntimeError("Failed to extract audio using FFmpeg.") from e


def main():
    parser = argparse.ArgumentParser(prog="video-translator")
    parser.add_argument("input", nargs="?", help="Input video file")
    parser.add_argument("--model", "-m", default="small", help="Whisper model name (tiny, base, small, medium, large)")
    parser.add_argument(
        "--transcriber",
        choices=["whisper", "whisperx", "mixed"],
        default="mixed",
        help="Transcriber backend to use: 'whisper', 'whisperx', or 'mixed' (default 'mixed')",
    )
    parser.add_argument(
        "--compute-type",
        default=None,
        help="Compute type for WhisperX/Faster-Whisper (e.g., int8, float16, float32, int8_float16).",
    )
    parser.add_argument("--lang", "-l", default=None, help="Target language code (e.g., fr, es). If omitted, only transcribe.")
    parser.add_argument("--src-lang", default=None, help="Source/speech language code (e.g., en, fr). If omitted Whisper will attempt to detect language.")

    parser.add_argument(
        "--translator-mode",
        default="online",
        help=(
            "Translation backend: 'online' (google), 'offline' (argos), 'm2m100' (418M), "
            "'m2m100_418M', 'm2m100_1.2B', or 'model:<repo_id>' (M2M100-compatible repo)."
        ),
    )

    parser.add_argument("--proxy", default=None, help="HTTP(S) proxy URL for model downloads and translation requests (e.g. http://127.0.0.1:8080).")
    parser.add_argument("--timeout", type=float, default=10.0, help="Per-segment translation timeout in seconds (default 10.0).")
    parser.add_argument("--device", default="auto", help="Device to run Whisper on: 'auto' (default), 'cpu', or 'cuda[:<idx>]' (e.g. 'cuda:0').")
    parser.add_argument("--cache-dir", default=None, help="Directory to store transcript/translation cache files. If omitted caches are stored next to the source video.")
    parser.add_argument("--model-cache-dir", default=None, help="Directory where Hugging Face/Whisper models will be downloaded/cached.")
    parser.add_argument("--hf-mirror", default=None, help="Hugging Face mirror endpoint to use (sets HF_ENDPOINT). e.g. https://hf-mirror.example.com")
    parser.add_argument("--download-models", action="store_true", help="Prefetch common Whisper and Hugging Face models to the model cache and exit.")
    parser.add_argument("--auto-install-argos", action="store_true", help="When using offline translator, automatically download and install Argos Translate language package if available.")
    parser.add_argument("--output", "-o", default=None, help="Output SRT path")
    parser.add_argument("--force", action="store_true", help="Force re-transcribe and re-translate, ignoring caches")
    args = parser.parse_args()

    try:
        validate_translator_mode(args.translator_mode)
    except ValueError as exc:
        parser.error(str(exc))

    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive, finite number of seconds")

    if args.hf_mirror:
        args.hf_mirror = args.hf_mirror.rstrip("/")
        os.environ["HF_ENDPOINT"] = args.hf_mirror

    if args.download_models:
        downloader = ModelDownloader(proxy=args.proxy, hf_mirror=args.hf_mirror)
        root = os.path.abspath(args.model_cache_dir or "./model-cache")
        download_kwargs = {"save_root": root, "model_size": args.model}
        specific_repo = resolve_m2m100_repo(args.translator_mode)
        if specific_repo is not None:
            download_kwargs["specific_translation_repo"] = specific_repo
        if args.src_lang:
            download_kwargs["alignment_languages"] = [args.src_lang]
        try:
            results = downloader.download_all_models(**download_kwargs)
        except RuntimeError as exc:
            parser.exit(1, f"{exc}\n")
        for result in results:
            print(" -", result)
        return

    if not args.input:
        parser.error("input is required unless --download-models is set")
    input_path = Path(args.input)
    if not input_path.is_file():
        parser.error(f"Input file does not exist: {input_path}")

    suffix = f".{args.lang}.srt" if args.lang else ".srt"
    out_srt = Path(args.output) if args.output else input_path.with_suffix(suffix)
    if out_srt.exists():
        if out_srt.is_dir():
            parser.error(f"Output SRT path is a directory: {out_srt}")
        if input_path.samefile(out_srt):
            parser.error("Output SRT must be a different file from the input video")
    elif out_srt.parent.exists() and not out_srt.parent.is_dir():
        parser.error(f"Output parent path is not a directory: {out_srt.parent}")

    try:
        args.device = _resolve_device(args.device)
    except ValueError as exc:
        parser.error(str(exc))

    args.model_cache_dir = _configure_model_cache_env(args.model_cache_dir)

    source = _source_version(input_path)
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
    cache_parent = cache_dir or input_path.parent
    asr_key = (args.model, args.transcriber, args.src_lang)
    if args.compute_type is not None:
        asr_key = (*asr_key, args.compute_type)
    transcript_path = _cache_path(cache_parent, input_path, "transcript", *asr_key)
    transcript = None if args.force else _load_cache(transcript_path, source)
    if transcript is None:
        with _audio_for(input_path, cache_dir, source, args.force) as audio:
            print("Transcribing audio...")
            transcribe_kwargs = dict(
                model_name=args.model,
                language=args.src_lang,
                device=args.device,
                model_cache_dir=args.model_cache_dir,
                mode=args.transcriber,
            )
            if args.compute_type is not None:
                transcribe_kwargs["compute_type"] = args.compute_type
            segments, device, detected = transcribe_with_language(audio, **transcribe_kwargs)
        print(f"Using device: {device}")
        _save_cache(transcript_path, source, segments=segments, language=detected)
    else:
        print(f"Loaded transcript from cache: {transcript_path}")
        segments = transcript["segments"]
        detected = transcript.get("language")

    if args.lang:
        language = args.src_lang
        if language is None and args.translator_mode.lower() not in ("online", "google"):
            language = detected
        translation_path = _cache_path(
            cache_parent, input_path, "translated", *asr_key,
            language, args.translator_mode, args.lang,
        )
        # A forced transcription can change the wording or timing for the same source.
        cues = [(seg.get("start"), seg.get("end"), seg.get("text")) for seg in segments]
        transcript_digest = hashlib.sha256(
            json.dumps(cues, default=_json_default).encode()
        ).hexdigest()
        translation = None if args.force else _load_cache(translation_path, source)
        if translation is None or translation.get("transcript_digest") != transcript_digest:
            print(f"Translating to {args.lang}...")
            try:
                segments = translate_segments(
                    segments, args.lang, mode=args.translator_mode, proxy=args.proxy,
                    timeout=args.timeout, src_lang=language, auto_install=args.auto_install_argos,
                    device=args.device, model_cache_dir=args.model_cache_dir,
                )
            except RuntimeError as exc:
                parser.exit(1, f"Error during translation: {exc}\n")
            _save_cache(translation_path, source, segments=segments, transcript_digest=transcript_digest)
        else:
            print(f"Loaded translation from cache: {translation_path}")
            segments = translation["segments"]

    write_srt(segments, out_srt, use_translated=bool(args.lang))
    print(f"Done. Output: {out_srt}")
