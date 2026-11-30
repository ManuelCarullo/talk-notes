"""Find the part of the video frame that shows the presentation.

A vision model looks at a few frames spread over the talk and returns a rough box as fractions
of the frame. Models are imprecise with coordinates, so each side is then snapped to the
strongest straight edge nearby, measured across all sampled frames.
"""

import base64
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from talk_notes import report
from talk_notes.util import ffmpeg_exe, log

N_FRAMES = 8
SNAP_WINDOW = 0.04  # search this fraction of the frame size on each side of the model's line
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
  slide content to avoid it.

Answer with only this JSON, no other text:
{{"box": [left, top, right, bottom] or null, "layout": "<one sentence describing the layout>"}}
where left/right are fractions of the frame width and top/bottom fractions of the frame height,
each between 0 and 1.
"""


def _duration(video: Path) -> float:
    out = subprocess.run([ffmpeg_exe(), "-i", str(video)], stderr=subprocess.PIPE, text=True).stderr
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out).groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


def _sample(video: Path, dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    duration = _duration(video)
    frames = []
    for i in range(N_FRAMES):
        t = duration * (i + 1) / (N_FRAMES + 1)
        f = dest / f"frame_{i + 1}.jpg"
        subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(video),
                        "-frames:v", "1", "-q:v", "2", str(f)], check=True)
        frames.append(f)
    return frames


def _parse(answer: str) -> tuple[list[float] | None, str]:
    start = answer.find("{")
    if start < 0:
        raise ValueError(f"no JSON in model answer: {answer[:200]!r}")
    data, _ = json.JSONDecoder().raw_decode(answer, start)  # ignores any text after the object
    box = data.get("box")
    if box is not None:
        box = [min(1.0, max(0.0, float(v))) for v in box]
        if len(box) != 4 or box[2] - box[0] < 0.2 or box[3] - box[1] < 0.2:
            raise ValueError(f"implausible box {box}")
    return box, data.get("layout", "")


def _ask_model(frames: list[Path], backend: str, model: str | None, ollama_url: str) -> tuple[list[float] | None, str]:
    files = ", ".join(f.name for f in frames)
    prompt = PROMPT.format(n=len(frames), files=files)
    if backend == "claude":
        answer = report.run_claude(prompt + "\nThe frames are in the current directory; read each one.",
                                   frames[0].parent, model)
    else:
        images = [base64.b64encode(f.read_bytes()).decode() for f in frames]
        answer = report.ollama_chat(ollama_url, model, prompt, images, num_ctx=16384)
    return _parse(answer)


def _snap(profile: np.ndarray, guess: int, window: int) -> int:
    """Index of the strongest edge in profile[guess-window : guess+window], or guess if none stands out."""
    lo, hi = max(1, guess - window), min(len(profile) - 1, guess + window)
    if hi <= lo:
        return guess
    segment = profile[lo:hi]
    best = int(np.argmax(segment))
    if segment[best] < 8 or segment[best] < 4 * np.median(segment):
        return guess
    return lo + best


def _refine(frames: list[Path], box: list[float]) -> tuple[int, int, int, int]:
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
    top = _snap(rows, top, round(SNAP_WINDOW * h)) + INSET
    bottom = _snap(rows, bottom, round(SNAP_WINDOW * h)) - INSET
    left = _snap(cols, left, round(SNAP_WINDOW * w)) + INSET
    right = _snap(cols, right, round(SNAP_WINDOW * w)) - INSET
    left, top = max(0, left), max(0, top)
    right, bottom = min(w, right), min(h, bottom)
    width, height = (right - left) // 2 * 2, (bottom - top) // 2 * 2
    return width, height, left, top


def _preview(frame: Path, crop: str | None, dest: Path) -> None:
    im = Image.open(frame).convert("RGB")
    if crop:
        w, h, x, y = map(int, crop.split(":"))
        ImageDraw.Draw(im).rectangle([x, y, x + w - 1, y + h - 1], outline=(255, 0, 0), width=4)
    im.save(dest, quality=85)


def auto_crop(video: Path, outdir: Path, backend: str, model: str | None, ollama_url: str) -> str | None:
    """Return an ffmpeg crop `w:h:x:y` for the presentation area, or None to use the full frame."""
    work = outdir / "crop"
    log(f"Finding the slide area with {backend}")
    frames = _sample(video, work)
    box, layout = _ask_model(frames, backend, model, ollama_url)
    log(f"  Layout: {layout}")
    if box is None:
        crop = None
    else:
        w, h, x, y = _refine(frames, box)
        full_w, full_h = Image.open(frames[0]).size
        crop = None if w * h > 0.95 * full_w * full_h else f"{w}:{h}:{x}:{y}"
    _preview(frames[len(frames) // 2], crop, work / "preview.jpg")
    for f in frames:
        f.unlink()
    log(f"  Crop: {crop or 'none (full frame)'}; check {work / 'preview.jpg'}")
    (work / "crop.json").write_text(json.dumps({"crop": crop, "layout": layout, "model_box": box}, indent=2))
    return crop
