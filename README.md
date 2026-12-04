# video-translator

GPU-first command-line tool to extract audio from a video, transcribe speech with WhisperX (`large-v3-turbo`), translate subtitles with modern local GPU models (HY-MT / TranslateGemma / NLLB-200 / local LLM servers), and produce SRT subtitles.

## Requirements
- `ffmpeg` installed on your system (used to extract audio).
- Python >= 3.9 and a CUDA GPU (CPU fallback supported).

## Install

On GPU machines, install your CUDA PyTorch wheel **first** so `whisperx` does not pull in a CPU-only wheel:

```bash
# Example for CUDA 12.6 (check https://pytorch.org/get-started/locally/ for your CUDA version):
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126

python -m pip install -r requirements.txt
# Optional: install in editable mode to expose `video-translator` and `video-translator-prefetch`:
python -m pip install -e . --no-deps
# Optional: install `numba` to accelerate WhisperX GPU forced alignment:
python -m pip install numba
```

## Quick usage

> **Offline-by-default runtime**: transcription and local translation run strictly offline from local caches (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`) by default. Prefetch models once with `--download-models` (or pass `--allow-download` on first run).

```bash
# 1) Prefetch default GPU models once (large-v3-turbo + English alignment + HY-MT1.5-1.8B)
python -m video_translator --download-models --model-cache-dir ./models

# 2) Transcribe only — fully offline from local cache (defaults to WhisperX + large-v3-turbo)
python -m video_translator path/to/video.mp4 --model-cache-dir ./models

# 3) Transcribe and translate locally on GPU to Simplified Chinese — fully offline (defaults to HY-MT1.5-1.8B with context)
python -m video_translator path/to/video.mp4 --lang zh --model-cache-dir ./models

# Allow automatic model download on first run without separate prefetching
python -m video_translator path/to/video.mp4 --lang zh --model-cache-dir ./models --allow-download

# Use TranslateGemma-4B (gated HF repo; run `huggingface-cli login` after accepting license)
python -m video_translator path/to/video.mp4 --lang zh --translator-mode translategemma --model-cache-dir ./models

# Use NLLB-200 for 200-language coverage
python -m video_translator path/to/video.mp4 --lang fr --translator-mode nllb --model-cache-dir ./models

# Use a local Ollama / vLLM / OpenAI-compatible server with context-aware translation
python -m video_translator path/to/video.mp4 --lang zh --translator-mode llm --llm-model translategemma:4b

# Prefetch a specific translation model and alignment language
python -m video_translator --download-models --model large-v3-turbo --src-lang ja --translator-mode nllb_1.3b --model-cache-dir ./models

# Interactive prefetch / manifest management
python -m video_translator.prefetch --preview --model-cache-dir ./models
```

## GPU Model & VRAM Guide

Models are loaded sequentially (ASR is unloaded and CUDA cache cleared before alignment and translation), so peak VRAM is determined by the largest single stage:

| Stage | Preset / Mode | Model Repo | Precision (GPU) | Approx. VRAM | Notes |
| --- | --- | --- | --- | --- | --- |
| **ASR (default)** | `--model large-v3-turbo` | `mobiuslabsgmbh/faster-whisper-large-v3-turbo` | `float16` | ~2–3 GB | Near `large-v3` accuracy, 4–8× faster |
| **ASR (max acc)** | `--model large-v3` | `Systran/faster-whisper-large-v3` | `float16` | ~4–5 GB | Highest Whisper accuracy |
| **MT (default)** | `--translator-mode hy-mt` | `tencent/HY-MT1.5-1.8B` | `bf16`/`fp16` | ~3.6 GB | Ungated, 33 languages, context-aware |
| **MT (7B)** | `--translator-mode hy-mt_7b` | `tencent/HY-MT1.5-7B` | `bf16`/`fp16` | ~14 GB | Ungated, higher quality, context-aware |
| **MT (SOTA 4B)** | `--translator-mode translategemma` | `google/translategemma-4b-it` | `bf16`/`fp16` | ~8 GB | Gated HF repo, 55 languages |
| **MT (SOTA 12B)** | `--translator-mode translategemma_12b` | `google/translategemma-12b-it` | `bf16`/`fp16` | ~24 GB | Gated HF repo, top benchmark quality |
| **MT (200 langs)** | `--translator-mode nllb` / `nllb_1.3b` | `facebook/nllb-200-distilled-600M` / `1.3B` | `bf16`/`fp16` | ~1.2–2.6 GB | Ungated, 200 languages |
| **MT (local API)** | `--translator-mode llm` | Any Ollama / vLLM / OpenAI model | Server-managed | Varies | Context-aware via `/v1/chat/completions` |
| **MT (legacy/CPU)** | `m2m100` / `offline` / `online` | `facebook/m2m100_418M` / Argos / Google | `bf16`/`fp16` or CPU | Low | Backward-compatible fallbacks |

> Note: `whisperx` downloads its Pyannote VAD model on first run; setting `--model-cache-dir` keeps those caches under `<model-cache-dir>/hugging_face`.

## Files & CLI Options
- `video_translator/cli.py` — CLI entrypoint, caching, and audio extraction
  - `--model`, `-m`: Whisper model size/name (default `large-v3-turbo`).
  - `--transcriber`: transcription backend: `whisperx` (default), `mixed`, or `whisper`.
  - `--compute-type`: compute type for WhisperX/Faster-Whisper (e.g. `float16`, `int8_float16`, `float32`, `int8`). Defaults to `float16` on CUDA and `int8` on CPU.
  - `--batch-size`: WhisperX batch size (defaults to `16` on CUDA, `4` on CPU).
  - `--lang`, `-l`: target language code (e.g. `zh`, `zh-TW`, `en`, `fr`, `ja`). If omitted, only transcribe.
  - `--src-lang`: source speech language code (e.g. `en`). Automatically uses the detected language when omitted (except `online` mode, which uses provider auto-detection).
  - `--translator-mode`:
    - `hy-mt` (default, `tencent/HY-MT1.5-1.8B`), `hy-mt_7b`, `hy-mt2`, `hy-mt2_7b`
    - `translategemma` (`google/translategemma-4b-it`), `translategemma_12b`, `translategemma_27b`
    - `nllb` (`facebook/nllb-200-distilled-600M`), `nllb_1.3b`, `nllb_3.3b`
    - `llm` / `openai` — OpenAI-compatible `/v1/chat/completions` endpoint (Ollama, vLLM, LM Studio, cloud APIs)
    - `m2m100`, `m2m100_418M`, `m2m100_1.2B`
    - `online` (`deep-translator` GoogleTranslator) / `offline` (`argostranslate`)
    - `model:<repo_id>` — explicit Hugging Face repo (auto-detects HY-MT, TranslateGemma, NLLB-200, or M2M100)
  - `--context-window`: preceding subtitle lines passed as context to context-aware translators (`hy-mt`, `llm`; default `3`).
  - `--llm-api-base`, `--llm-model`, `--llm-api-key`: OpenAI-compatible endpoint settings for `--translator-mode llm` (also reads `OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_API_KEY`).
  - `--proxy`: HTTP(S) proxy URL for model downloads and translation requests.
  - `--timeout`: per-segment translation timeout in seconds (default `30.0`).
  - `--device`: `auto` (default), `cpu`, or `cuda[:<index>]` (e.g. `cuda:0`).
  - `--cache-dir`: shared directory for extracted audio, transcripts, and translations.
  - `--model-cache-dir`: directory for cached Whisper/Hugging Face models (exports `HF_HOME`, `HF_HUB_CACHE`, and `TORCH_HOME` to `<model-cache-dir>/hugging_face`).
  - `--hf-mirror`: Hugging Face mirror endpoint (sets `HF_ENDPOINT` and passes `endpoint` to Hub loaders).
  - `--download-models`: prefetch selected ASR, alignment, and translation models and exit (explicitly enables network access).
  - `--allow-download`: allow downloading missing models at runtime instead of strict offline cache-only mode.
  - `--auto-install-argos`: automatically download/install Argos language packages when using `--translator-mode offline`.
  - `--output`, `-o`: output SRT file path.
  - `--force`: ignore caches and force re-extraction, re-transcription, and re-translation.
- `video_translator/transcriber.py` — WhisperX / Faster-Whisper / OpenAI Whisper transcription and forced alignment
- `video_translator/translator.py` — isolated subprocess translator supporting HY-MT, TranslateGemma, NLLB-200, OpenAI-compatible LLMs, M2M100, Argos, and Google with GPU mixed precision and context windows
- `video_translator/srt.py` — atomic SRT writer with timestamp clamping and cue sanitization
- `video_translator/model_downloader.py` — manifest manager and resumable model downloader
- `video_translator/prefetch.py` — interactive CLI to preview, update, and prefetch cached models
