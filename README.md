# video-translator

Command-line tool to extract audio from a video, transcribe speech, translate text, and produce subtitles (SRT).

## Requirements
- `ffmpeg` installed on your system (used to extract audio).
- Python >= 3.9 and packages from `requirements.txt` (see below).

## Install

```bash
python -m pip install -r requirements.txt
# Or install in editable mode to expose `video-translator` and `video-translator-prefetch`:
python -m pip install -e . --no-deps
# WhisperX requires `torch` under the hood. Install `torch` separately
# with an appropriate wheel for your platform. Example (CPU-only):
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Quick usage

```bash
# transcribe only (no translation)
python -m video_translator path/to/video.mp4 --model small

# transcribe and translate to French
python -m video_translator path/to/video.mp4 --model small --lang fr

# specify output SRT file
python -m video_translator path/to/video.mp4 --lang es -o subs.es.srt

# prefetch the selected model size and default translation/alignment models
python -m video_translator --download-models --model small --model-cache-dir ./models

# prefetch a specific translation model and alignment language
python -m video_translator --download-models --model small --src-lang fr --translator-mode m2m100_1.2B --model-cache-dir ./models

# interactive prefetch / manifest management
python -m video_translator.prefetch --preview --model-cache-dir ./models
```

## Notes
- The tool uses `whisper` / `faster-whisper` for speech-to-text and `whisperx` to align timestamps (better SRT timing).
- Choose `--model tiny|base|small|medium|large|large-v2|large-v3` according to available RAM/CPU/GPU.
- Translations support multiple modes: `online` (Google via `deep-translator`), `offline` (via `argostranslate`), and `m2m100` models. See `--translator-mode` for details.
- Note that `whisperx` may download its VAD model on first use; setting `--model-cache-dir` keeps those caches inside `<model-cache-dir>/hugging_face`.

## Files & CLI Options
- `video_translator/cli.py` — CLI entrypoint, caching, and audio extraction
  - `--model`, `-m`: Whisper model size/name (default `small`).
  - `--transcriber`: choose the transcription backend: `whisper`, `whisperx`, or `mixed` (default `mixed`).
  - `--compute-type`: optional compute type for WhisperX/Faster-Whisper (e.g. `int8`, `float16`, `float32`, `int8_float16`). Defaults to `int8` on CPU and `float16` on CUDA.
  - `--lang`, `-l`: target language code (e.g. `fr`, `es`, `zh-CN`). If omitted, only transcribe.
  - `--src-lang`: supply the source speech language (e.g. `en`). Offline translation uses the language detected during transcription when this option is omitted.
  - `--translator-mode`: choose translation backend or specific M2M100 model:
    - `online` — uses `deep-translator`'s `GoogleTranslator` (with retries on transient network/rate-limit errors).
    - `offline` — uses `argostranslate` (requires installed packages).
    - `m2m100` — uses the default `facebook/m2m100_418M` offline model.
    - `m2m100_1.2B`, `m2m100_418M` — selects a specific M2M100 variant (`facebook/m2m100_<variant>`).
    - `model:<repo_id>` — passes an explicit M2M100-compatible Hugging Face repo id (e.g. `model:facebook/m2m100_1.2B`).
  - `--proxy`: HTTP(S) proxy URL used for model downloads and translation requests (e.g. `http://127.0.0.1:8080`).
  - `--timeout`: per-segment translation timeout in seconds (default `10.0`). A timeout or provider error exits with a failure. Rerunning reuses the transcript and retries translation.
  - `--device`: select device for Whisper and M2M100: `auto` (default), `cpu`, or `cuda[:<index>]` (e.g. `cuda:0`).
  - `--cache-dir`: optional shared directory for extracted audio, transcripts and translations. Without it, transcripts and translations are stored beside the video and extracted audio is temporary. Replacing the source or using `--force` triggers fresh extraction and replaces the cached audio in place.
  - `--model-cache-dir`: optional directory where Hugging Face/Whisper models will be downloaded and cached. When provided, the CLI exports `HF_HOME`, `HF_HUB_CACHE`, and `TORCH_HOME` to `<model-cache-dir>/hugging_face` so downstream loaders reuse the cache consistently.
  - `--hf-mirror`: optional Hugging Face mirror endpoint (sets `HF_ENDPOINT` and passes `endpoint` to Hub loaders) to speed up model downloads behind mirrors.
  - `--download-models`: prefetch Whisper, alignment (`--src-lang` or `en`), and translation models (`--translator-mode` or `facebook/m2m100_418M`) to the model cache and exit.
  - `--auto-install-argos`: when using `--translator-mode offline`, automatically attempt to download and install an Argos Translate language package for the requested language pair.
  - `--output`, `-o`: output SRT file path.
  - `--force`: force re-extraction, re-transcription, and re-translation, ignoring caches.
- `video_translator/transcriber.py` — wrapper for OpenAI Whisper / WhisperX transcription and alignment
- `video_translator/translator.py` — isolated subprocess translator supporting Google (`deep-translator`), Argos Translate, and M2M100 with per-segment deadlines
- `video_translator/srt.py` — atomic SRT writer with timestamp clamping and cue sanitization
- `video_translator/model_downloader.py` — manifest manager and resumable model downloader
- `video_translator/prefetch.py` — interactive CLI to preview, update, and prefetch cached models
