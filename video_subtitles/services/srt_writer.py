"""Utilities to write translated segments into an SRT file."""

from pathlib import Path
from typing import Any, Dict, List

from utils.atomic import atomic_write
from utils.time_format import format_timestamp

MAX_LINE_CHARS = 24
MIN_DURATION_SEC = 0.8
CHARS_PER_SECOND = 12


def _wrap_subtitle_text(text: str, max_line_chars: int = MAX_LINE_CHARS) -> str:
    """Wrap a long single-line subtitle into balanced lines."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_line_chars:
        return cleaned

    # Balance lines, preferring word and punctuation boundaries.
    lines = []
    while len(cleaned) > max_line_chars:
        count = (len(cleaned) + max_line_chars - 1) // max_line_chars
        mid = len(cleaned) / count
        low = max(1, len(cleaned) - (count - 1) * max_line_chars)
        cuts = range(low, max_line_chars + 1)
        natural = [i for i in cuts if cleaned[i].isspace() or cleaned[i-1] in "、。！？,.!? "]
        cut = min(natural or cuts, key=lambda i: abs(mid - i))
        lines.append(cleaned[:cut].strip())
        cleaned = cleaned[cut:].strip()
    return "\n".join(lines + [cleaned])


def _sanitize_segments(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Adjust presentation only. Keep the original transcription timestamps in JSON."""
    valid = []
    for seg in sorted(segments, key=lambda x: float(x.get("start", 0))):
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start = max(0, round(float(seg.get("start", 0)), 3))
        end = max(start + 0.001, float(seg.get("end", start)))
        if valid:
            prev = valid[-1]
            gap = start - prev["end"]
            short = start - prev["start"] < MIN_DURATION_SEC or end - start < 0.4
            combined = prev["text"] + " " + text
            if start == prev["start"] or (
                "[Error]" not in combined and short and -0.3 <= gap <= 0.25 and len(combined) <= 2 * MAX_LINE_CHARS
                and end - prev["start"] <= 6.5
            ):
                prev.update(text=combined, end=max(prev["end"], end))
                continue
        valid.append({"start": start, "end": end, "text": text})

    for i, seg in enumerate(valid):
        target = max(MIN_DURATION_SEC, len(seg["text"]) / CHARS_PER_SECOND)
        # Avoid extending a caption far into the following silence.
        end = max(seg["end"], min(seg["end"] + 1.5, seg["start"] + target))
        if i + 1 < len(valid):
            end = min(end, valid[i + 1]["start"])
        seg["end"] = end
    return valid


def write_srt(segments: List[Dict[str, Any]], output_path: Path) -> Path:
    """
    Persist a list of segments (start, end, text) as an SRT file.
    """
    lines = []
    sanitized = _sanitize_segments(segments)

    for index, segment in enumerate(sanitized, start=1):
        start = format_timestamp(segment["start"])
        end = format_timestamp(segment["end"])
        text = _wrap_subtitle_text(segment["text"])
        lines.append(f"{index}")
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")  # blank line separator

    atomic_write(output_path, "\n".join(lines))
    return output_path
