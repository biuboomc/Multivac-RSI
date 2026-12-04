"""Built-in task-neutral observation transform plugins."""
from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence

from multivac_rsi.observation.errors import ObservationError
from multivac_rsi.observation.transforms import ObservationItem

_SAFE_STEM = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_output_name(rel_or_path: str, index: int, seen: set[str]) -> str:
    pure = PurePosixPath(rel_or_path or f"item_{index}.txt")
    suffix = pure.suffix if pure.suffix and re.fullmatch(r"\.[A-Za-z0-9]{1,10}", pure.suffix) else ".txt"
    stem = _SAFE_STEM.sub("_", pure.stem).lstrip("._-") or f"item_{index}"
    max_stem = max(1, 56 - len(suffix))
    stem = stem[:max_stem]
    candidate = f"{stem}{suffix}"
    n = 1
    while candidate in seen or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", candidate) or ".." in candidate:
        n += 1
        tag = f"_{n}"
        candidate = f"{stem[:max(1, max_stem - len(tag))]}{tag}{suffix}"
    seen.add(candidate)
    return candidate


class TextExcerptTransform:
    """Bounded UTF-8 head or tail excerpt transform for text observation channels."""

    name = "text_excerpt"
    version = "1"
    input_modalities = ("text",)
    output_modality = "text"

    def validate_options(self, options: Mapping, label: str) -> dict:
        unknown = set(options) - {"max_chars", "mode"}
        if unknown:
            raise ObservationError(f"{label}.transform.options has unknown fields: {', '.join(sorted(unknown))}")
        max_chars = options.get("max_chars", 4096)
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
            raise ObservationError(f"{label}.transform.options.max_chars must be a positive integer")
        mode = options.get("mode", "head")
        if mode not in ("head", "tail"):
            raise ObservationError(f"{label}.transform.options.mode must be 'head' or 'tail'")
        return {"max_chars": max_chars, "mode": mode}

    def apply(self, items: Sequence[ObservationItem], *, options: Mapping) -> list[dict]:
        opts = self.validate_options(options, "text_excerpt")
        max_chars = opts["max_chars"]
        mode = opts["mode"]
        seen: set[str] = set()
        outputs: list[dict] = []
        for idx, item in enumerate(items):
            try:
                text = Path(item.path).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as error:
                raise ObservationError(f"text_excerpt cannot read {item.path!r}: {error}") from error
            excerpt = text[:max_chars] if mode == "head" else text[-max_chars:]
            rel = (item.facts or {}).get("rel") or item.path
            outputs.append({"name": _safe_output_name(str(rel), idx, seen), "text": excerpt})
        return outputs


class VideoKeyframesTransform:
    """Extract bounded PNG keyframes from video observations using ``ffmpeg``."""

    name = "video_keyframes"
    version = "1"
    input_modalities = ("video",)
    output_modality = "image"

    def validate_options(self, options: Mapping, label: str) -> dict:
        unknown = set(options) - {"fps", "max_frames"}
        if unknown:
            raise ObservationError(f"{label}.transform.options has unknown fields: {', '.join(sorted(unknown))}")
        fps = options.get("fps", 1.0)
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
            raise ObservationError(f"{label}.transform.options.fps must be a positive finite number")
        max_frames = options.get("max_frames", 4)
        if isinstance(max_frames, bool) or not isinstance(max_frames, int) or not 1 <= max_frames <= 32:
            raise ObservationError(f"{label}.transform.options.max_frames must be an integer in 1..32")
        return {"fps": float(fps), "max_frames": int(max_frames)}

    def apply(self, items: Sequence[ObservationItem], *, options: Mapping) -> list[dict]:
        opts = self.validate_options(options, "video_keyframes")
        if not items:
            return []
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise ObservationError("video_keyframes requires ffmpeg on PATH")
        fps = opts["fps"]
        remaining = opts["max_frames"]
        outputs: list[dict] = []
        frame_counter = 0
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            for idx, item in enumerate(items):
                if remaining <= 0:
                    break
                pattern = tmp_path / f"v{idx}_%04d.png"
                cmd = [
                    ffmpeg, "-v", "error", "-y", "-i", str(item.path),
                    "-vf", f"fps={fps}", "-frames:v", str(remaining), str(pattern),
                ]
                try:
                    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120)
                except (OSError, subprocess.SubprocessError) as error:
                    raise ObservationError(f"video_keyframes failed on {item.path!r}: {error}") from error
                for frame_path in sorted(tmp_path.glob(f"v{idx}_*.png")):
                    if remaining <= 0:
                        break
                    outputs.append({
                        "name": f"frame_{frame_counter:04d}.png",
                        "bytes": frame_path.read_bytes(),
                    })
                    frame_counter += 1
                    remaining -= 1
        return outputs
