import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageDraw

from talk_notes.util import ffmpeg_exe, hms, log


def _sample_frames(video: Path, tmp: Path, interval: float, crop: str | None) -> list[Path]:
    filters = [f"fps=1/{interval}"]
    if crop:
        filters.append(f"crop={crop}")
    filters.append("scale=320:-2")
    cmd = [ffmpeg_exe(), "-v", "error", "-i", str(video), "-vf", ",".join(filters), str(tmp / "%06d.png")]
    subprocess.run(cmd, check=True)
    return sorted(tmp.glob("*.png"))


def _extract_frame(video: Path, t: float, dest: Path, crop: str | None) -> None:
    cmd = [ffmpeg_exe(), "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1", "-q:v", "2"]
    if crop:
        cmd += ["-vf", f"crop={crop}"]
    cmd.append(str(dest))
    subprocess.run(cmd, check=True)


def _masked(img: Image.Image, mask: list[float] | None) -> Image.Image:
    if not mask:
        return img
    img = img.convert("RGB")
    w, h = img.size
    ImageDraw.Draw(img).rectangle([mask[0] * w, mask[1] * h, mask[2] * w, mask[3] * h], fill=(0, 0, 0))
    return img


# Stretches of continuous change (live coding, scrolling, video) get a slide at least this often.
MAX_GAP_SECONDS = 20.0

Frame = np.ndarray  # perceptual hash bits


def _dist(a: Frame, b: Frame) -> int:
    return int(np.count_nonzero(a != b))


def _window_dist(hashes: list[Frame], before: int, after: int, m: int) -> int:
    """Smallest distance between the m frames ending before `before` and the m frames starting at `after`.

    Using the smallest of all pairs makes a single odd frame (a flash, a camera cut) not count.
    """
    if before <= 0 or after >= len(hashes):
        return 0
    return min(_dist(a, b) for a in hashes[max(0, before - m):before] for b in hashes[after:after + m])


def _boundaries(hashes: list[Frame], threshold: int, m: int, max_gap: int) -> list[int]:
    """Indices of the frames where a new slide starts.

    A frame starts a slide when the frames after it differ from the frames before it (its change
    score) by more than `threshold`, and the score is the highest within `m` frames, so slides
    last at least `m` frames. Gradual change gets a boundary on a fixed grid every `max_gap`
    frames, when the drift over that span exceeds its largest single jump by more than
    `threshold`. Scores, peaks and the grid don't depend on `threshold`, so a higher threshold can
    only remove boundaries: it never gives more slides.
    """
    n = len(hashes)
    score = [0] + [_window_dist(hashes, i, i, m) for i in range(1, n)]
    found = {0}
    for i in range(1, n):
        if score[i] > threshold \
                and all(score[i] > score[j] for j in range(max(1, i - m), i)) \
                and all(score[i] >= score[j] for j in range(i + 1, min(n, i + m + 1))):
            found.add(i)
    for i in range(max_gap, n, max_gap):
        drift = _window_dist(hashes, i - max_gap + 1, i - m + 1, m)
        if drift - max(score[i - max_gap + 1:i + 1]) > threshold:
            found.add(i)
    return sorted(found)


def detect_slides(
    video: Path,
    slides_dir: Path,
    interval: float = 2.0,
    threshold: int = 12,
    min_duration: float = 4.0,
    crop: str | None = None,
    mask: list[float] | None = None,
    *,
    sample_frames: Callable[[Path, Path, float, str | None], list[Path]] = _sample_frames,
    extract_frame: Callable[[Path, float, Path, str | None], None] = _extract_frame,
) -> list[dict]:
    """Split the video into stretches showing the same picture and save one image per stretch.

    A frame every `interval` seconds is hashed; see `_boundaries` for where slides start. `mask`
    ([left, top, right, bottom] fractions of the cropped frame, e.g. a speaker camera overlay) is
    blacked out before hashing, so changes inside it don't start slides; saved images keep it. Each
    slide's image is its last frame, so slides with incremental builds are captured fully built.
    `sample_frames` and `extract_frame` are the ffmpeg calls; tests replace them.
    """
    log(f"Detecting slides (every {interval}s, threshold {threshold})")
    with tempfile.TemporaryDirectory() as tmpdir:
        frames = sample_frames(video, Path(tmpdir), interval, crop)
        hashes = [imagehash.phash(_masked(Image.open(f), mask), hash_size=16).hash.flatten() for f in frames]

    m = max(1, round(min_duration / interval))
    max_gap = max(m + 1, round(MAX_GAP_SECONDS / interval))
    starts = _boundaries(hashes, threshold, m, max_gap) if hashes else []

    slides_dir.mkdir(parents=True, exist_ok=True)
    for old in slides_dir.glob("slide_*.jpg"):
        old.unlink()
    slides = []
    for n, (first, nxt) in enumerate(zip(starts, [*starts[1:], len(hashes)]), 1):
        last = nxt - 1
        name = f"slide_{n:03d}.jpg"
        extract_frame(video, last * interval, slides_dir / name, crop)
        slides.append({"index": n, "start": first * interval, "end": nxt * interval, "image": str(slides_dir / name)})
    log(f"  {len(slides)} slides from {len(frames)} sampled frames ({hms(len(frames) * interval)})")
    return slides
