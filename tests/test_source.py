import json
from pathlib import Path
from typing import ClassVar

import pytest
import yt_dlp

from talk_notes.source import (
    LocalFileSource,
    SourceError,
    UrlSource,
    open_source,
    parse_json3,
)

INFO = {"id": "abc123", "title": "A Talk", "webpage_url": "https://www.youtube.com/watch?v=abc123",
        "extractor_key": "Youtube", "channel": "Conf", "upload_date": "20261001", "duration": 600,
        "description": "About things"}
JSON3 = {"events": [
    {"tStartMs": 0, "dDurationMs": 1500, "segs": [{"utf8": "hello "}, {"utf8": "world"}]},
    {"tStartMs": 1500, "dDurationMs": 500, "segs": [{"utf8": "\n"}]},
    {"tStartMs": 2000, "segs": [{"utf8": "again"}]},
]}


class FakeYDL:
    """Stands in for yt_dlp.YoutubeDL: records options, 'downloads' by writing small files."""

    instances: ClassVar[list["FakeYDL"]] = []

    def __init__(self, opts, info=INFO, captions=True, fail=False):
        self.opts, self.info, self.captions, self.fail = opts, info, captions, fail
        FakeYDL.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download):
        if self.fail:
            raise yt_dlp.utils.DownloadError("HTTP Error 404")
        if not download:
            return self.info
        path = Path(self.opts["outtmpl"].replace("%(ext)s", "mp4"))
        path.write_bytes(b"media")
        return {"requested_downloads": [{"filepath": str(path)}]}

    def download(self, urls):
        if self.captions:
            Path(self.opts["outtmpl"] + ".en.json3").write_text(json.dumps(JSON3))


def factory(**kwargs):
    FakeYDL.instances = []
    return lambda opts: FakeYDL(opts, **kwargs)


def test_url_source_reads_metadata():
    src = UrlSource("https://youtu.be/abc123", factory())
    assert src.meta.title == "A Talk" and src.meta.id == "abc123" and src.meta.duration == 600
    assert src.meta.url == "https://www.youtube.com/watch?v=abc123"  # normalised by yt-dlp


def test_url_source_passes_the_pot_server_only_when_set(monkeypatch):
    monkeypatch.delenv("TALK_NOTES_POT_URL", raising=False)
    UrlSource("https://youtu.be/abc123", factory())
    assert "extractor_args" not in FakeYDL.instances[-1].opts
    monkeypatch.setenv("TALK_NOTES_POT_URL", "http://bgutil:4416")
    UrlSource("https://youtu.be/abc123", factory())
    args = FakeYDL.instances[-1].opts["extractor_args"]
    assert args == {"youtubepot-bgutilhttp": {"base_url": ["http://bgutil:4416"]},
                    "youtube": {"player_client": ["default", "mweb"]}}


def test_url_source_downloads_once_into_media_dir(tmp_path):
    src = UrlSource("https://youtu.be/abc123", factory())
    video = src.video(tmp_path / "media", 720)
    assert video == tmp_path / "media" / "video.mp4" and video.exists()
    assert "height<=720" in FakeYDL.instances[-1].opts["format"]
    n = len(FakeYDL.instances)
    assert src.video(tmp_path / "media", 720) == video
    assert len(FakeYDL.instances) == n  # reused, not downloaded again
    assert src.audio(tmp_path / "media").name == "audio.mp4"


def test_url_source_captions():
    src = UrlSource("https://youtu.be/abc123", factory())
    segments = src.captions("en")
    assert segments == [{"start": 0.0, "end": 1.5, "text": "hello world"}, {"start": 2.0, "end": 2.0, "text": "again"}]
    opts = FakeYDL.instances[-1].opts
    assert opts["skip_download"] and opts["subtitleslangs"][0] == "en"


def test_url_source_without_captions_raises():
    src = UrlSource("https://youtu.be/abc123", factory(captions=False))
    with pytest.raises(SourceError, match="no captions found for language 'de'"):
        src.captions("de")


def test_url_source_download_failure_raises():
    with pytest.raises(SourceError, match="yt-dlp failed.*404"):
        UrlSource("https://example.com/missing", factory(fail=True))


def test_links_only_for_youtube_watch_urls():
    assert UrlSource("https://youtu.be/abc123", factory()).link(75.9) == "https://www.youtube.com/watch?v=abc123&t=75s"
    vimeo = dict(INFO, webpage_url="https://vimeo.com/1", extractor_key="Vimeo")
    assert UrlSource("https://vimeo.com/1", factory(info=vimeo)).link(10) is None


def test_local_file_source(video, tmp_path):
    src = LocalFileSource(video)
    assert src.meta.title == "talk" and src.meta.id is None
    assert src.meta.duration == pytest.approx(9, abs=0.5)
    assert src.video(tmp_path, 1080) == video and src.audio(tmp_path) == video
    assert src.link(5) is None
    with pytest.raises(SourceError, match="use --transcript whisper"):
        src.captions("en")


def test_local_file_that_is_not_a_video_raises(tmp_path):
    text = tmp_path / "notes.txt"
    text.write_text("hi")
    with pytest.raises(SourceError, match="is it a video file"):
        LocalFileSource(text)


def test_open_source_picks_the_adapter(video, monkeypatch):
    assert isinstance(open_source(str(video)), LocalFileSource)
    monkeypatch.setattr("talk_notes.source.yt_dlp.YoutubeDL", lambda opts: FakeYDL(opts))
    assert isinstance(open_source("https://vimeo.com/1"), UrlSource)
    with pytest.raises(SourceError, match="not a file or URL"):
        open_source("no-such-file.mp4")


def test_parse_json3_skips_empty_events():
    assert [s["text"] for s in parse_json3(json.dumps(JSON3))] == ["hello world", "again"]
