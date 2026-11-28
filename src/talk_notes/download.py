import json
from pathlib import Path

import yt_dlp

from talk_notes.util import ffmpeg_exe, log


def is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def _opts(**extra) -> dict:
    # yt-dlp needs a JS runtime for YouTube; it only enables deno by default.
    return {"js_runtimes": {"deno": {}, "node": {}}, "quiet": True, "no_warnings": True, "noprogress": True, "ffmpeg_location": ffmpeg_exe(), **extra}


def fetch_info(url: str) -> dict:
    with yt_dlp.YoutubeDL(_opts()) as ydl:
        info = ydl.extract_info(url, download=False)
    return {
        "id": info.get("id"),
        "title": info.get("title"),
        "channel": info.get("channel") or info.get("uploader"),
        "upload_date": info.get("upload_date"),
        "duration": info.get("duration"),
        "url": info.get("webpage_url") or url,
        "description": info.get("description"),
    }


def _download(url: str, fmt: str, stem: Path) -> Path:
    with yt_dlp.YoutubeDL(_opts(format=fmt, outtmpl=f"{stem}.%(ext)s")) as ydl:
        info = ydl.extract_info(url, download=True)
    return Path(info["requested_downloads"][0]["filepath"])


def download_video(url: str, workdir: Path, max_height: int) -> Path:
    existing = sorted(workdir.glob("video.*"))
    if existing:
        return existing[0]
    log(f"Downloading video (<= {max_height}p, no audio)")
    # Video-only stream: slides are all we need from it, so no merge step is required.
    return _download(url, f"bv*[height<={max_height}][vcodec^=avc1]/bv*[height<={max_height}]/b", workdir / "video")


def download_audio(url: str, workdir: Path) -> Path:
    existing = sorted(workdir.glob("audio.*"))
    if existing:
        return existing[0]
    log("Downloading audio")
    return _download(url, "ba[ext=m4a]/ba/b", workdir / "audio")


def youtube_transcript(url: str, workdir: Path, language: str | None) -> list[dict]:
    """Uploaded captions if present, otherwise YouTube's auto-generated ones."""
    lang = language or "en"
    opts = _opts(
        skip_download=True,
        writesubtitles=True,
        writeautomaticsub=True,
        subtitleslangs=[lang, f"{lang}-orig", f"{lang}.*"],
        subtitlesformat="json3",
        outtmpl=str(workdir / "subs"),
    )
    log(f"Fetching YouTube captions ({lang})")
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    files = sorted(workdir.glob("subs.*.json3"))
    if not files:
        raise SystemExit(f"No YouTube captions found for language '{lang}'. Use --transcript whisper.")
    events = json.loads(files[0].read_text())["events"]
    segments = []
    for ev in events:
        text = "".join(s.get("utf8", "") for s in ev.get("segs", [])).replace("\n", " ").strip()
        if not text:
            continue
        start = ev["tStartMs"] / 1000
        segments.append({"start": start, "end": start + ev.get("dDurationMs", 0) / 1000, "text": text})
    return segments
