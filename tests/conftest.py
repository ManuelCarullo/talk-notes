import subprocess
from pathlib import Path

import pytest

from talk_notes.util import ffmpeg_exe


@pytest.fixture(autouse=True)
def no_user_config(tmp_path, monkeypatch):
    """Keep the developer's own talk-notes config out of every test."""
    monkeypatch.setenv("TALK_NOTES_CONFIG", str(tmp_path / "no-config.toml"))


# 640x360 dark frame with a light "slide" box at x=120..599, y=20..289 (480x270).
SLIDE_BOX = {"x": 120, "y": 20, "w": 480, "h": 270}
# Optional speaker camera overlaid on the slide, bottom right, flickering between colours.
CAMERA_BOX = {"x": 490, "y": 200, "w": 96, "h": 76}


def make_video(path: Path, seconds: int = 9, second_slide_at: float | None = None, camera: bool = False) -> Path:
    """A synthetic talk: a slide box on a dark background, optionally changing content once."""
    b = SLIDE_BOX
    filters = f"drawbox=x={b['x']}:y={b['y']}:w={b['w']}:h={b['h']}:color=0xf0f0f0:t=fill"
    if second_slide_at is not None:
        filters += (f",drawbox=x={b['x'] + 40}:y={b['y'] + 40}:w={b['w'] // 2}:h={b['h'] // 2}"
                    f":color=0x103060:t=fill:enable='gte(t,{second_slide_at})'")
    if camera:
        c = CAMERA_BOX
        for k in range(seconds):  # a new "speaker pose" every second
            colour = ("0x804020", "0x206080", "0x60a040")[k % 3]
            filters += (f",drawbox=x={c['x']}:y={c['y']}:w={c['w']}:h={c['h']}:color={colour}:t=fill"
                        f":enable='between(t,{k},{k + 1})'")
    subprocess.run([
        ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=0x202020:s=640x360:d={seconds}:r=5",
        "-vf", filters, "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@pytest.fixture(scope="session")
def video(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("video") / "talk.mp4")


@pytest.fixture(scope="session")
def two_slide_video(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("video2") / "My Talk.mp4", seconds=12, second_slide_at=6)


@pytest.fixture(scope="session")
def camera_video(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("video3") / "camera.mp4", seconds=12, camera=True)
