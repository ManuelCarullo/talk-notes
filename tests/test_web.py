import io
import sys
import zipfile

import pytest
from starlette.testclient import TestClient

from talk_notes.web.app import Settings, create_app
from talk_notes.web.jobs import talk_notes_command

# Stands in for `talk-notes`: writes a talk folder like the real one, or fails like it.
FAKE_TALK_NOTES = r"""
import json, sys
from pathlib import Path
from PIL import Image
args = sys.argv[1:]
out, name = Path(args[args.index("--out") + 1]), args[args.index("--name") + 1]
print("Output:", out / name, flush=True)
if "fail" in args[0]:
    print("Error: download failed", flush=True)
    sys.exit(1)
root = out / name
(root / "slides").mkdir(parents=True)
Image.new("RGB", (32, 18), "white").save(root / "slides" / "slide_001.jpg")
(root / "meta.json").write_text(json.dumps({"title": "A Great Talk"}))
(root / "talk.md").write_text("# A Great Talk\n\n![Slide 1](slides/slide_001.jpg)\n\nHello <script>x</script>\n")
(root / "media").mkdir()
(root / "media" / "video.mp4").write_text("video")
if "--report" in args:
    (root / "report.md").write_text("# Report\n\n[bad](javascript:alert(1))\n")
print("Done", flush=True)
"""


@pytest.fixture
def web(tmp_path):
    script = tmp_path / "fake_talk_notes.py"
    script.write_text(FAKE_TALK_NOTES)
    calls = []
    app = None

    def command(job):
        cmd = talk_notes_command(app.state.library, job, "anthropic")
        calls.append(cmd)
        return [sys.executable, str(script), *cmd[3:]]

    app = create_app(Settings(tmp_path / "data", max_upload_mb=1), command=command, start_worker=False)
    with TestClient(app) as client:
        client.calls = calls
        client.library = app.state.library
        client.run_next = lambda: app.state.worker.run_job(app.state.library.next_queued())
        yield client


def submit(client, **form):
    return client.post("/talks", data={"transcript": "whisper", **form}, follow_redirects=False)


def test_url_talk_runs_and_shows_transcript_slides_and_report(web):
    r = submit(web, url="https://www.youtube.com/watch?v=abc", report="true", transcript="captions")
    assert r.status_code == 303
    job_id = r.headers["location"].rsplit("/", 1)[1]
    page = web.get(f"/talks/{job_id}").text
    assert "Waiting" in page and 'http-equiv="refresh"' in page

    web.run_next()
    (cmd,) = web.calls
    assert cmd[3:] == ["https://www.youtube.com/watch?v=abc", "--out", str(web.library.data / "talks"), "--name", job_id,
                       "--transcript", "captions", "--llm", "anthropic", "--report"]
    job = web.library.get(job_id)
    assert job.status == "done" and job.title == "A Great Talk"

    page = web.get(f"/talks/{job_id}").text
    assert 'http-equiv="refresh"' not in page
    assert f'<base href="/talks/{job_id}/files/">' in page
    assert "<h1>Report</h1>" in page and 'href="javascript' not in page  # report first, unsafe link not a link
    page = web.get(f"/talks/{job_id}?doc=talk.md").text
    assert '<img src="slides/slide_001.jpg"' in page and "<script>x" not in page
    assert 'src="slides/slide_001.jpg"' in web.get(f"/talks/{job_id}?doc=slides").text
    assert web.get(f"/talks/{job_id}/files/slides/slide_001.jpg").headers["content-type"] == "image/jpeg"
    assert web.get(f"/talks/{job_id}/files/../../talk-notes-web.sqlite").status_code == 404

    zf = zipfile.ZipFile(io.BytesIO(web.get(f"/talks/{job_id}/download").content))
    assert sorted(zf.namelist()) == [f"{job_id}/meta.json", f"{job_id}/report.md", f"{job_id}/slides/slide_001.jpg",
                                     f"{job_id}/talk.md"]
    assert "A Great Talk" in web.get("/").text


def test_upload_uses_whisper_and_skips_report_when_unticked(web):
    r = web.post("/talks", data={"transcript": "captions"}, files={"video": ("../My Talk?.mp4", b"data", "video/mp4")},
                 follow_redirects=False)
    job_id = r.headers["location"].rsplit("/", 1)[1]
    upload = web.library.upload_dir(job_id) / "My Talk_.mp4"
    assert upload.read_bytes() == b"data"

    web.run_next()
    (cmd,) = web.calls
    assert cmd[3] == str(upload)
    assert cmd[-5:] == ["--transcript", "whisper", "--llm", "anthropic", "--no-report"]  # captions need a URL
    assert web.library.get(job_id).status == "done"
    assert not upload.parent.exists()


def test_failed_talk_shows_error_and_can_be_retried_and_deleted(web):
    r = submit(web, url="https://example.com/fail")
    job_id = r.headers["location"].rsplit("/", 1)[1]
    web.run_next()
    job = web.library.get(job_id)
    assert job.status == "failed" and job.error == "Error: download failed"
    page = web.get(f"/talks/{job_id}").text
    assert "Processing failed: Error: download failed" in page and "Try again" in page

    web.post(f"/talks/{job_id}/retry")
    assert web.library.get(job_id).status == "queued"
    web.post(f"/talks/{job_id}/delete")
    assert web.library.get(job_id) is None
    assert not web.library.log_path(job_id).exists()
    assert web.get(f"/talks/{job_id}").status_code == 404


@pytest.mark.parametrize("form, files, message", [
    ({}, None, "Paste a link or choose a video file"),
    ({"url": "file:///etc/passwd"}, None, "must start with http"),
    ({"url": "https://example.com/v", "language": "english"}, None, "Language must be a code"),
    ({}, {"video": ("big.mp4", b"x" * (1024 * 1024 + 1), "video/mp4")}, "larger than 1 MB"),
])
def test_invalid_submissions_are_refused_with_a_message(web, form, files, message):
    r = web.post("/talks", data=form, files=files)
    assert message in r.text
    assert web.library.list() == []
    assert list((web.library.data / "uploads").iterdir()) == []


def test_running_talk_cannot_be_deleted_and_restart_requeues_it(web):
    job_id = submit(web, url="https://example.com/v").headers["location"].rsplit("/", 1)[1]
    web.library.start(job_id)
    assert web.post(f"/talks/{job_id}/delete").status_code == 409
    web.library.requeue_interrupted()
    assert web.library.get(job_id).status == "queued"


def test_queue_runs_jobs_in_order(web):
    first, second = (submit(web, url=f"https://example.com/{n}").headers["location"].rsplit("/", 1)[1] for n in "ab")
    assert web.library.queue_position(web.library.get(second)) == 1
    assert "behind 1 other talk." in web.get(f"/talks/{second}").text
    web.run_next()
    assert web.library.get(first).status == "done" and web.library.get(second).status == "queued"


def test_without_llm_no_report_option_and_no_auto_crop(tmp_path):
    app = create_app(Settings(tmp_path / "data", llm=None), start_worker=False)
    with TestClient(app) as client:
        assert 'name="report"' not in client.get("/").text
        client.post("/talks", data={"url": "https://example.com/v", "report": "true"})
        library = app.state.library
        (job,) = library.list()
        assert job.options["report"] is False
        cmd = talk_notes_command(library, job, None)
        assert cmd[-3:] == ["--crop", "none", "--no-report"]


def test_serve_is_dispatched_from_the_cli(monkeypatch):
    from talk_notes import cli
    from talk_notes.web import app as web_app

    seen = []
    monkeypatch.setattr(web_app, "serve", lambda argv: seen.append(argv))
    cli.main(["serve", "--port", "9000"])
    assert seen == [["--port", "9000"]]
