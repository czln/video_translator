import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Union


def _format_timestamp(seconds: Optional[float]) -> str:
    value = 0.0 if seconds is None else float(seconds)
    total_ms = max(0, round(value * 1000))
    whole_seconds, millis = divmod(total_ms, 1000)
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _sanitize_srt_text(text: object) -> str:
    if text is None:
        return ""
    normalized = str(text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in normalized.split("\n")]
    return "\n".join(line for line in lines if line)


def write_srt(
    segments: List[Dict],
    out_path: Union[str, os.PathLike],
    use_translated: bool = False,
) -> None:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=target.parent, delete=False, encoding="utf-8"
        ) as f:
            temporary = Path(f.name)
            for i, seg in enumerate(segments, start=1):
                start = _format_timestamp(seg.get("start", 0.0))
                end = _format_timestamp(seg.get("end", 0.0))
                raw_text = seg.get("translated_text") if use_translated else seg.get("text", "")
                text = _sanitize_srt_text(raw_text)
                f.write(f"{i}\n")
                f.write(f"{start} --> {end}\n")
                f.write(f"{text}\n\n")
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
