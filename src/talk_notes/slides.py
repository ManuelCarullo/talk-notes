import subprocess
import tempfile
from pathlib import Path

import imagehash
from PIL import Image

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


def detect_slides(
    video: Path,
    slides_dir: Path,
    interval: float = 2.0,
    threshold: int = 12,
    min_duration: float = 4.0,
    crop: str | None = None,
) -> list[dict]:
    """Split the video into stretches showing the same picture and save one frame per stretch.

    A frame every `interval` seconds is hashed; a new slide starts when the hash differs from the
    current slide's first frame by more than `threshold` bits. The saved frame is the last one of
    the stretch, so slides with incremental builds are captured fully built.
    """
    log(f"Detecting slides (every {interval}s, threshold {threshold})")
    with tempfile.TemporaryDirectory() as tmpdir:
        frames = _sample_frames(video, Path(tmpdir), interval, crop)
        hashes = [imagehash.phash(Image.open(f), hash_size=16) for f in frames]

    stretches: list[list[int]] = []  # [first_index, last_index]
    ref = None
    for i, h in enumerate(hashes):
        if ref is None or h - ref > threshold:
            stretches.append([i, i])
            ref = h
        else:
            stretches[-1][1] = i

    # Drop short stretches (transitions, animations, camera cuts) by folding them into a neighbour.
    min_frames = max(1, round(min_duration / interval))
    kept: list[list[int]] = []
    for s in stretches:
        if s[1] - s[0] + 1 >= min_frames or not kept:
            kept.append(s)
        else:
            kept[-1][1] = s[1]
    # Merge neighbours that ended up looking the same.
    merged: list[list[int]] = []
    for s in kept:
        if merged and hashes[s[1]] - hashes[merged[-1][1]] <= threshold:
            merged[-1][1] = s[1]
        else:
            merged.append(s)

    slides_dir.mkdir(parents=True, exist_ok=True)
    for old in slides_dir.glob("slide_*.jpg"):
        old.unlink()
    slides = []
    for n, (first, last) in enumerate(merged, 1):
        start = first * interval
        end = (last + 1) * interval
        name = f"slide_{n:03d}.jpg"
        _extract_frame(video, last * interval, slides_dir / name, crop)
        slides.append({"index": n, "start": start, "end": end, "image": str(slides_dir / name)})
    if slides:
        slides[0]["start"] = 0.0
    log(f"  {len(slides)} slides from {len(frames)} sampled frames ({hms(len(frames) * interval)})")
    return slides
