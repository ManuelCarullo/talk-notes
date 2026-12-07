import re
import shutil
import subprocess
import sys
from pathlib import Path


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def ffmpeg_exe() -> str:
    """System ffmpeg if installed, otherwise the static build bundled with imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def slugify(text: str, max_len: int = 60) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].rstrip("-") or "talk"


def media_duration(path: Path) -> float:
    """Duration of a video or audio file in seconds, read with ffmpeg."""
    out = subprocess.run([ffmpeg_exe(), "-i", str(path)], stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
                         check=False).stderr
    match = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out)
    if not match:
        raise ValueError(f"cannot read the duration of {path}; is it a video file?")
    h, m, sec = match.groups()
    return int(h) * 3600 + int(m) * 60 + float(sec)
