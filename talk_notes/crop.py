"""Find the part of the video frame that shows the presentation.

A vision model looks at a few frames spread over the talk and returns a rough box as fractions
of the frame. Models are imprecise with coordinates, so each side is then snapped to the
strongest straight edge nearby, measured across all sampled frames.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from talk_notes.llm import LLM, LLMError
from talk_notes.util import ffmpeg_exe, log, media_duration

N_FRAMES = 8
SNAP_WINDOW = 0.04  # search this fraction of the frame size on each side of the model's line
SNAP_BOX_FRACTION = 0.15  # ... but at most this fraction of the box's own size
INSET = 2  # pixels trimmed inside the snapped edge, to drop the border line itself

PROMPT = """\
These are {n} frames sampled across a recorded tech talk: {files}.
I want to crop the video to the region that shows the presentation (slides, screen share or
live demo) and cut away everything else: conference branding, banners and lower thirds,
sponsor logos, sidebars, and a speaker camera placed next to the slides.

Rules:
- The layout is fixed, so give one region that fits all frames where the presentation is visible.
- Frames showing only the speaker or the audience are camera cuts; ignore them.
- If the presentation already fills the whole frame, or the video alternates between full-frame
  camera shots and full-frame slides, there is nothing to crop: answer null.
- A small speaker camera overlaid on top of the slide area is part of the region; do not cut
  slide content to avoid it. Report it separately as "camera" instead, so it can be ignored when
  detecting slide changes. Use null if there is no such overlay.

Answer with only this JSON, no other text:
{{"box": [left, top, right, bottom] or null, "camera": [left, top, right, bottom] or null,
  "layout": "<one sentence describing the layout>"}}
where left/right are fractions of the frame width and top/bottom fractions of the frame height,
each between 0 and 1. Both boxes are in the coordinates of the whole frame.
"""


def _sample(video: Path, dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    duration = media_duration(video)
    frames = []
    for i in range(N_FRAMES):
        t = duration * (i + 1) / (N_FRAMES + 1)
        f = dest / f"frame_{i + 1}.jpg"
        subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(video),
                        "-frames:v", "1", "-q:v", "2", str(f)], check=True)
        frames.append(f)
    return frames


def _box(value, min_size: float) -> list[float] | None:
    if value is None:
        return None
    box = [float(v) for v in value]
    # Some vision models (Qwen-VL, Gemini) answer on their native 0..1000 grid instead of fractions.
    if box and 2.0 < max(box) <= 1000.0:
        box = [v / 1000 for v in box]
    box = [min(1.0, max(0.0, v)) for v in box]
    if len(box) != 4 or box[2] - box[0] < min_size or box[3] - box[1] < min_size:
        raise ValueError(f"implausible box {box}")
    return box


def _parse(answer: str) -> tuple[list[float] | None, list[float] | None, str]:
    start = answer.find("{")
    if start < 0:
        raise ValueError(f"no JSON in model answer: {answer[:200]!r}")
    data, _ = json.JSONDecoder().raw_decode(answer, start)  # ignores any text after the object
    box = _box(data.get("box"), 0.2)
    try:
        camera = _box(data.get("camera"), 0.02)
    except ValueError:
        camera = None  # a bad camera box only costs the mask, not the crop
    return box, camera, data.get("layout", "")


def _ask_model(frames: list[Path], llm: LLM) -> tuple[list[float] | None, list[float] | None, str]:
    prompt = PROMPT.format(n=len(frames), files=", ".join(f.name for f in frames))
    return _parse(llm.ask(prompt, frames))


def _snap(profile: np.ndarray, guess: int, window: int, nearest: bool = False) -> int:
    """An edge in profile[guess-window : guess+window], or guess if none stands out.

    By default the strongest edge; with `nearest`, the clear edge closest to the guess, so a small
    box (a camera overlay) doesn't jump onto a stronger neighbouring edge such as the slide border.
    """
    lo, hi = max(1, guess - window), min(len(profile) - 1, guess + window)
    if hi <= lo:
        return guess
    segment = profile[lo:hi]
    floor = max(8.0, 4 * float(np.median(segment)))
    if nearest:
        clear = [lo + k for k in range(len(segment)) if segment[k] >= floor]
        return min(clear, key=lambda i: abs(i - guess)) if clear else guess
    best = int(np.argmax(segment))
    return lo + best if segment[best] >= floor else guess


def _refine(frames: list[Path], box: list[float], nearest: bool = False) -> tuple[int, int, int, int]:
    gray = np.stack([np.asarray(Image.open(f).convert("L"), dtype=np.float32) for f in frames])
    _, h, w = gray.shape
    left, top, right, bottom = (round(box[0] * w), round(box[1] * h), round(box[2] * w), round(box[3] * h))
    # Edge strength between neighbouring rows/columns, averaged over the frames and along the
    # box's span, so a full-length border beats text or UI lines inside the slide.
    rows = np.abs(np.diff(gray[:, :, left:right], axis=1)).mean(axis=(0, 2))
    cols = np.abs(np.diff(gray[:, top:bottom, :], axis=2)).mean(axis=(0, 1))
    # diff index i is the boundary between pixel i and i+1, i.e. content starting at i+1.
    rows = np.concatenate([[0], rows])
    cols = np.concatenate([[0], cols])
    # Search near each guessed side, but not so far that a small box snaps onto a neighbour's edge.
    win_y = round(min(SNAP_WINDOW * h, SNAP_BOX_FRACTION * (bottom - top)))
    win_x = round(min(SNAP_WINDOW * w, SNAP_BOX_FRACTION * (right - left)))
    top = _snap(rows, top, win_y, nearest) + INSET
    bottom = _snap(rows, bottom, win_y, nearest) - INSET
    left = _snap(cols, left, win_x, nearest) + INSET
    right = _snap(cols, right, win_x, nearest) - INSET
    left, top = max(0, left), max(0, top)
    right, bottom = min(w, right), min(h, bottom)
    width, height = (right - left) // 2 * 2, (bottom - top) // 2 * 2
    return width, height, left, top


MASK_MARGIN = 0.01  # widen the camera mask by this fraction of the frame on each side
MAX_MASK_AREA = 0.25  # a "camera" covering more of the slide area than this is not an overlay


def _mask(frames: list[Path], camera: list[float], area: tuple[int, int, int, int]) -> list[float] | None:
    """The camera box snapped to its edges, as [left, top, right, bottom] fractions of `area` (w, h, x, y)."""
    cw, ch, cx, cy = _refine(frames, camera, nearest=True)
    full_w, full_h = Image.open(frames[0]).size
    mx, my = MASK_MARGIN * full_w, MASK_MARGIN * full_h
    aw, ah, ax, ay = area
    mask = [(cx - mx - ax) / aw, (cy - my - ay) / ah, (cx + cw + mx - ax) / aw, (cy + ch + my - ay) / ah]
    mask = [min(1.0, max(0.0, v)) for v in mask]
    size = (mask[2] - mask[0]) * (mask[3] - mask[1])
    return mask if 0 < size <= MAX_MASK_AREA else None


def _preview(frame: Path, crop: str | None, mask: list[float] | None, dest: Path) -> None:
    im = Image.open(frame).convert("RGB")
    draw = ImageDraw.Draw(im)
    w, h, x, y = map(int, crop.split(":")) if crop else (*im.size, 0, 0)
    if crop:
        draw.rectangle([x, y, x + w - 1, y + h - 1], outline=(255, 0, 0), width=4)
    if mask:
        draw.rectangle([x + mask[0] * w, y + mask[1] * h, x + mask[2] * w, y + mask[3] * h],
                       outline=(0, 120, 255), width=4)
    im.save(dest, quality=85)


def auto_crop(video: Path, work_dir: Path, llm: LLM) -> dict | None:
    """Find the presentation area and any speaker camera overlaid on it.

    Returns {"crop": "w:h:x:y" or None for the full frame, "mask": [left, top, right, bottom] as
    fractions of the slide area or None, "layout", "model_box", "model_camera"}. The mask is the
    overlaid camera, which slide detection ignores. Writes `preview.jpg` (crop in red, mask in
    blue) into `work_dir`. If the LLM fails or answers
    nonsense, logs why and returns None, so the caller can fall back without caching a result.
    """
    log(f"Finding the slide area with {llm.name}")
    frames = _sample(video, work_dir)
    try:
        try:
            box, camera, layout = _ask_model(frames, llm)
        except (LLMError, ValueError) as e:
            log(f"  Automatic crop failed ({e}); using the full frame. Pass --crop to set it by hand.")
            return None
        log(f"  Layout: {layout}")
        full_w, full_h = Image.open(frames[0]).size
        crop, area = None, (full_w, full_h, 0, 0)
        if box is not None:
            w, h, x, y = _refine(frames, box)
            if w * h <= 0.95 * full_w * full_h:
                crop, area = f"{w}:{h}:{x}:{y}", (w, h, x, y)
        mask = _mask(frames, camera, area) if camera else None
        _preview(frames[len(frames) // 2], crop, mask, work_dir / "preview.jpg")
    finally:
        for f in frames:
            f.unlink()
    log(f"  Crop: {crop or 'none (full frame)'}; camera mask: {'yes' if mask else 'none'}; "
        f"check {work_dir / 'preview.jpg'}")
    return {"crop": crop, "mask": mask, "layout": layout, "model_box": box, "model_camera": camera}
