import io
import json
import sys
import zipfile

import pytest
from starlette.testclient import TestClient

from talk_notes.web.app import Settings, create_app
from talk_notes.web.jobs import talk_notes_command, video_key
from talk_notes.web.models import Catalog, ModelInfo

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
                       "--transcript", "captions", "--llm", "anthropic", "--crop-llm", "anthropic", "--report"]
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
                                     f"{job_id}/talk-notes.log", f"{job_id}/talk.md"]
    assert "Done" in zf.read(f"{job_id}/talk-notes.log").decode()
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
    assert cmd[-7:] == ["--transcript", "whisper", "--llm", "anthropic", "--crop-llm", "anthropic",
                        "--no-report"]  # captions need a URL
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


def test_every_talk_keeps_its_log_also_after_a_retry(web):
    done = submit(web, url="https://example.com/ok").headers["location"].rsplit("/", 1)[1]
    failed = submit(web, url="https://example.com/fail").headers["location"].rsplit("/", 1)[1]
    assert "?doc=log" not in web.get(f"/talks/{done}").text  # no log before it runs
    web.run_next()
    web.run_next()

    page = web.get(f"/talks/{done}").text
    assert f'href="/talks/{done}?doc=log"' in page and '<pre class="log' not in page  # a tab, the transcript shown
    page = web.get(f"/talks/{done}?doc=log").text
    assert '<pre class="log full">' in page and "Done" in page
    assert web.get(f"/talks/{done}/log").text.endswith("Done\n")

    # A failed talk opens on its whole log, without the shortened one in Details.
    page = web.get(f"/talks/{failed}").text
    assert '<pre class="log full">' in page and "<summary>Details</summary>" not in page

    # Progress redrawn with \r shows its last state; trying again keeps the earlier run's log.
    web.library.log_path(failed).write_text("Transcribing\n\r  00:01 / 00:10\r  00:10 / 00:10\nError: download failed\n")
    web.post(f"/talks/{failed}/retry")
    web.run_next()
    log = web.get(f"/talks/{failed}/log").text
    assert log.startswith("Transcribing\n  00:10 / 00:10\nError: download failed\n\n--- Run again ")
    assert log.endswith("Error: download failed\n") and log.count("Output:") == 1
    assert web.library.get(failed).error == "Error: download failed"
    assert web.get("/talks/000000000000/log").status_code == 404


def test_library_downloads_as_one_zip_of_the_finished_talks(web):
    assert "/library.zip" not in web.get("/").text  # nothing finished yet
    first = submit(web, url="https://www.youtube.com/watch?v=abc", report="true").headers["location"].rsplit("/", 1)[1]
    second = submit(web, url="https://www.youtube.com/watch?v=def").headers["location"].rsplit("/", 1)[1]
    failed = submit(web, url="https://example.com/fail").headers["location"].rsplit("/", 1)[1]
    for _ in range(3):
        web.run_next()
    assert 'href="/library.zip"' in web.get("/").text

    r = web.get("/library.zip")
    assert r.headers["content-type"] == "application/zip"
    assert r.headers["content-disposition"].startswith('attachment; filename="talk-notes-')
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    names = set(zf.namelist())
    a, b = f"talk-notes/a-great-talk-{first}", f"talk-notes/a-great-talk-{second}"
    assert {f"{a}/report.md", f"{a}/talk.md", f"{a}/slides/slide_001.jpg", f"{a}/talk-notes.log",
            f"{b}/talk.md", "talk-notes/index.md"} <= names
    assert not any(failed in n or "/media/" in n for n in names)
    index = zf.read("talk-notes/index.md").decode()
    assert f"- [A Great Talk](a-great-talk-{first}/report.md): https://www.youtube.com/watch?v=abc" in index
    assert f"- [A Great Talk](a-great-talk-{second}/talk.md)" in index


def test_failed_talk_can_be_retried_with_other_settings(web):
    job_id = submit(web, url="https://example.com/fail", transcript="captions", language="de").headers[
        "location"].rsplit("/", 1)[1]
    web.run_next()
    page = web.get(f"/talks/{job_id}").text
    assert "Try again with other settings" in page
    assert 'name="transcript" value="captions" checked' in page and 'name="language" value="de"' in page
    assert 'name="report" value="true" checked' not in page  # as submitted

    r = web.post(f"/talks/{job_id}/retry", data={"settings": "true", "transcript": "whisper", "report": "true",
                                                  "language": ""}, follow_redirects=False)
    assert r.headers["location"] == f"/talks/{job_id}"
    job = web.library.get(job_id)
    assert job.status == "queued"
    assert job.options == {"transcript": "whisper", "report": True, "language": None, "llm": "anthropic",
                           "crop_llm": "anthropic", "report_images": True}


def test_plain_retry_keeps_the_settings_and_bad_settings_are_refused(web):
    job_id = submit(web, url="https://example.com/fail", language="de").headers["location"].rsplit("/", 1)[1]
    web.run_next()
    before = web.library.get(job_id).options

    r = web.post(f"/talks/{job_id}/retry", data={"settings": "true", "language": "german"})
    assert "Language must be a code" in r.text and "<details class=\"retry\" open>" in r.text
    assert web.library.get(job_id).status == "failed"

    web.post(f"/talks/{job_id}/retry")
    job = web.library.get(job_id)
    assert job.status == "queued" and job.options == before


def test_upload_retry_offers_no_captions(web):
    r = web.post("/talks", data={"transcript": "whisper"}, files={"video": ("fail.mp4", b"data", "video/mp4")},
                 follow_redirects=False)
    job_id = r.headers["location"].rsplit("/", 1)[1]
    web.run_next()
    page = web.get(f"/talks/{job_id}").text
    assert "Try again with other settings" in page and 'value="captions"' not in page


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


def test_form_shows_all_options_with_report_and_english_by_default(web):
    page = web.get("/").text
    assert "<details>" not in page
    assert 'name="report" value="true" checked' in page
    assert 'name="language" value="en"' in page


@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=abc123",
    "https://youtube.com/watch?v=abc123&t=42s&list=PL1",
    "https://m.youtube.com/watch?feature=share&v=abc123",
    "https://youtu.be/abc123?si=xyz",
    "https://www.youtube.com/live/abc123?si=xyz",
    "https://www.youtube.com/shorts/abc123",
    " https://www.youtube.com/embed/abc123 ",
])
def test_video_key_matches_youtube_links_by_video_id(url):
    assert video_key(url) == "youtube:abc123"


def test_video_key_keeps_other_links_whole():
    assert video_key("https://vimeo.com/1?a=1") != video_key("https://vimeo.com/1?a=2")
    assert video_key("https://www.youtube.com/watch?v=abc") != video_key("https://www.youtube.com/watch?v=abd")


def test_same_video_with_other_parameters_opens_the_existing_talk(web):
    first = submit(web, url="https://www.youtube.com/watch?v=abc123&t=10s").headers["location"]
    again = submit(web, url="https://youtu.be/abc123?si=share")
    assert again.headers["location"] == f"{first}?existing=1"
    assert len(web.library.list()) == 1
    assert "already in the library" in web.get(again.headers["location"]).text
    assert "already in the library" not in web.get(first).text
    submit(web, url="https://www.youtube.com/watch?v=other")
    assert len(web.library.list()) == 2


def test_pages_show_the_talk_notes_version(web):
    from importlib.metadata import version
    assert f"v{version('talk-notes')}" in web.get("/").text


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


MODELS = ["anthropic:claude-sonnet-5-5", "openai:google/gemini-3.5-flash-lite", "openai:meta/llama:free"]


@pytest.fixture
def web_models(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    settings = Settings(tmp_path / "data", llm=MODELS[0], models=MODELS)
    app = create_app(settings, start_worker=False)
    with TestClient(app) as client:
        client.library = app.state.library
        yield client


def test_model_dropdowns_offer_the_configured_models_by_provider(web_models):
    page = web_models.get("/").text
    assert page.count('<select name="llm"') == 1 and page.count('<select name="crop_llm"') == 1
    assert '<optgroup label="Claude API">' in page and '<optgroup label="OpenRouter">' in page
    assert '<option value="anthropic:claude-sonnet-5-5" selected>claude-sonnet-5-5 · $2.00 / $10.00</option>' in page
    assert '<option value="openai:meta/llama:free">meta/llama:free</option>' in page


def test_chosen_models_reach_the_command_and_the_talk_page(web_models):
    r = submit(web_models, url="https://example.com/t", report="true", llm=MODELS[1], crop_llm=MODELS[2])
    job_id = r.headers["location"].rsplit("/", 1)[1]
    job = web_models.library.get(job_id)
    cmd = talk_notes_command(web_models.library, job, MODELS[0])
    assert cmd[-9:] == ["--llm", "openai", "--llm-model", "google/gemini-3.5-flash-lite",
                        "--crop-llm", "openai", "--crop-llm-model", "meta/llama:free", "--report"]
    assert "report by google/gemini-3.5-flash-lite (OpenRouter)" in web_models.get(f"/talks/{job_id}").text


def test_retry_can_switch_the_report_model(web_models):
    job_id = submit(web_models, url="https://example.com/t", report="true", llm=MODELS[1]).headers[
        "location"].rsplit("/", 1)[1]
    web_models.library.finish(job_id, "Error: report failed")
    page = web_models.get(f"/talks/{job_id}").text
    assert page.count(f'<option value="{MODELS[1]}" selected>') == 1  # the report model; crop keeps its own
    web_models.post(f"/talks/{job_id}/retry", data={"settings": "true", "report": "true", "llm": MODELS[0]})
    assert web_models.library.get(job_id).options["llm"] == MODELS[0]
    web_models.library.finish(job_id, "Error: again")
    r = web_models.post(f"/talks/{job_id}/retry", data={"settings": "true", "llm": "openai:gpt-6-astra"},
                        follow_redirects=False)
    assert "error=" in r.headers["location"] and web_models.library.get(job_id).status == "failed"


def test_unoffered_model_is_refused(web_models):
    r = submit(web_models, url="https://example.com/t", llm="openai:gpt-6-astra")
    assert r.status_code == 303 and "error=" in r.headers["location"]
    assert web_models.library.list() == []


def test_single_model_shows_no_dropdown(web):
    assert "<select" not in web.get("/").text


OPENROUTER = {"anthropic/claude-sonnet-5-5": ModelInfo((2.0, 10.0), True),
              "google/gemini-3.5-flash-lite": ModelInfo((0.3, 2.5), True),
              "openai/gpt-6-luna": ModelInfo((0.1, 0.5), False), "some/other-model": ModelInfo((1.0, 1.0), True)}
LEMONADE = {"Qwen3-VL-30B": ModelInfo(None, True), "Qwen3-8B": ModelInfo(None, False), "mystery": ModelInfo()}


def lists(**by_name):
    """A `fetch` for Catalog: the model lists by provider name, recording what was fetched."""
    def fetch(provider):
        fetch.seen.append(provider.name)
        return by_name.get(provider.name)
    fetch.seen = []
    return fetch


@pytest.fixture
def keys(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL", "CLAUDE_CODE_OAUTH_TOKEN",
                 "TALK_NOTES_OPENAI_PROVIDERS", "LEMONADE_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_no_keys_no_suggestions(keys):
    assert Catalog(fetch=lists(openai=OPENROUTER)).suggestions() == []


def test_openrouter_suggestions_are_those_it_lists_as_reading_images_with_live_prices(keys):
    keys.setenv("OPENAI_API_KEY", "k")
    keys.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    catalog = Catalog(fetch=lists(openai=OPENROUTER), background=False)
    assert catalog.suggestions() == ["openai:anthropic/claude-sonnet-5-5", "openai:google/gemini-3.5-flash-lite"]
    assert catalog.label("openai:google/gemini-3.5-flash-lite") == "google/gemini-3.5-flash-lite · $0.30 / $2.50"
    assert catalog.label("openai:some/other-model") == "some/other-model · $1.00 / $1.00"
    assert catalog.label("openai:unknown/model") == "unknown/model"
    assert catalog.label("openai:openai/gpt-6-luna") == "openai/gpt-6-luna · $0.10 / $0.50 · text only"


def test_openrouter_unreachable_gives_no_openrouter_suggestions(keys):
    keys.setenv("OPENAI_API_KEY", "k")
    keys.setenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    assert Catalog(fetch=lists(), background=False).suggestions() == []


def test_claude_api_and_openai_suggestions_use_written_down_prices(keys):
    keys.setenv("ANTHROPIC_API_KEY", "k")
    keys.setenv("OPENAI_API_KEY", "k")
    fetch = lists()
    catalog = Catalog(fetch=fetch, background=False)
    assert fetch.seen == []  # OpenAI's own list is not read: its suggestions are written down
    suggestions = catalog.suggestions()
    assert suggestions[0] == "anthropic:claude-sonnet-5-5" and "openai:gpt-6-luna" in suggestions
    assert catalog.label("openai:gpt-6-luna") == "gpt-6-luna · $0.10 / $0.50"
    assert catalog.label("anthropic:claude-haiku-5-5") == "claude-haiku-5-5 · $0.10 / $0.50"


def test_claude_subscription_models_come_first_when_the_cli_and_token_are_there(keys):
    from talk_notes.web import models

    keys.setenv("ANTHROPIC_API_KEY", "k")
    keys.setenv("CLAUDE_CODE_OAUTH_TOKEN", "t")
    keys.setattr(models.shutil, "which", lambda name: None)
    assert not any(c.startswith("claude:") for c in Catalog(fetch=lists()).suggestions())  # no CLI
    keys.setattr(models.shutil, "which", lambda name: f"/usr/bin/{name}")
    catalog = Catalog(fetch=lists(), background=False)
    suggestions = catalog.suggestions()
    assert suggestions[:3] == ["claude:sonnet", "claude:opus", "claude:haiku"]
    assert suggestions[3] == "anthropic:claude-sonnet-5-5"
    assert catalog.label("claude:sonnet") == "sonnet · subscription"
    assert catalog.groups(["claude:sonnet"])[0][0] == "Claude subscription (Claude Code)"


def test_named_providers_offer_every_listed_model_side_by_side(keys):
    keys.setenv("TALK_NOTES_OPENAI_PROVIDERS", "lemonade=http://localhost:13305/v1, openrouter=https://openrouter.ai/api/v1")
    keys.setenv("OPENROUTER_API_KEY", "k")
    keys.setenv("OPENAI_BASE_URL", "http://vllm.local:8000/v1")
    catalog = Catalog(fetch=lists(lemonade=LEMONADE, openrouter=OPENROUTER, openai={"llava": ModelInfo()}),
                      background=False)
    assert catalog.suggestions() == ["openai:llava", "lemonade:mystery", "lemonade:Qwen3-8B", "lemonade:Qwen3-VL-30B",
                                     "openrouter:anthropic/claude-sonnet-5-5",
                                     "openrouter:google/gemini-3.5-flash-lite"]
    groups = dict(catalog.groups(catalog.suggestions()))
    assert list(groups) == ["vllm.local", "lemonade", "openrouter"]
    assert ("lemonade:Qwen3-8B", "Qwen3-8B · text only") in groups["lemonade"]
    assert ("lemonade:Qwen3-VL-30B", "Qwen3-VL-30B") in groups["lemonade"]
    assert catalog.vision("lemonade:Qwen3-8B") is False and catalog.vision("lemonade:mystery") is None
    assert catalog.describe("lemonade:Qwen3-8B") == "Qwen3-8B (lemonade)"


def test_a_provider_that_was_down_shows_up_once_it_answers(keys):
    from talk_notes.web import models

    keys.setenv("TALK_NOTES_OPENAI_PROVIDERS", "lemonade=http://localhost:13305/v1")
    answers = [None, LEMONADE]
    catalog = Catalog(fetch=lambda provider: answers.pop(0), background=False)
    assert catalog.suggestions() == []
    keys.setattr(models, "RETRY_SECONDS", 0)
    catalog._refresh(catalog._fetchable())
    assert "lemonade:Qwen3-VL-30B" in catalog.suggestions()


@pytest.mark.parametrize("entry, info", [
    ({"id": "a", "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
      "pricing": {"prompt": "0.000001", "completion": "0.000002"}}, ModelInfo((1.0, 2.0), True)),
    ({"id": "a", "architecture": {"input_modalities": ["text"], "output_modalities": ["image"]}}, None),
    ({"id": "a", "labels": ["chat", "tool-calling", "vision"]}, ModelInfo(None, True)),
    ({"id": "a", "labels": ["chat", "tool-calling"]}, ModelInfo(None, False)),
    ({"id": "a", "labels": ["image", "edit"]}, None),
    ({"id": "a", "labels": ["embeddings"]}, None),
    ({"id": "a", "info": {"meta": {"capabilities": {"vision": False}}}}, ModelInfo(None, False)),
    ({"id": "a", "info": None}, ModelInfo()),
    ({"id": "a", "object": "model"}, ModelInfo()),
])
def test_model_lists_say_what_reads_images_in_each_servers_way(entry, info):
    from talk_notes.web.models import _model_info

    assert _model_info(entry) == info


def test_fetch_models_sends_the_key_and_skips_models_that_dont_chat(keys):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from talk_notes.llm import Provider
    from talk_notes.web.models import fetch_models

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            raw = json.dumps({"data": [{"id": "chat", "labels": ["chat"]}, {"id": "sdxl", "labels": ["image"]}]})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(raw.encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    keys.setenv("LEMONADE_API_KEY", "secret")
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1"
        assert fetch_models(Provider("lemonade", url, "LEMONADE_API_KEY")) == {"chat": ModelInfo(None, False)}
        assert seen == [("/v1/models", "Bearer secret")]
    finally:
        server.shutdown()
    assert fetch_models(Provider("x", "http://127.0.0.1:9/v1", "X_API_KEY"), timeout=2) is None


@pytest.fixture
def web_local(tmp_path, keys):
    """A server with a cloud model and a local provider that has a vision and a text-only model."""
    keys.setenv("TALK_NOTES_OPENAI_PROVIDERS", "lemonade=http://localhost:13305/v1")
    keys.setenv("ANTHROPIC_API_KEY", "k")
    catalog = Catalog(fetch=lists(lemonade={"vl": ModelInfo(None, True), "text": ModelInfo(None, False)}),
                      background=False)
    app = create_app(Settings(tmp_path / "data", "anthropic", models=catalog.suggestions, catalog=catalog),
                     start_worker=False)
    with TestClient(app) as client:
        client.library = app.state.library
        yield client


def test_text_only_models_write_reports_but_dont_find_the_slide_area(web_local):
    page = web_local.get("/").text
    report_select, crop_select = page.split('<select name="crop_llm"')
    assert 'value="lemonade:text"' in report_select and 'value="lemonade:text"' not in crop_select
    assert 'value="lemonade:vl"' in crop_select and "text · text only" in report_select

    r = submit(web_local, url="https://example.com/t", report="true", llm="lemonade:text", crop_llm="lemonade:text")
    assert "error=" in r.headers["location"]
    r = submit(web_local, url="https://example.com/t", report="true", llm="lemonade:text", crop_llm="lemonade:vl")
    job = web_local.library.get(r.headers["location"].rsplit("/", 1)[1])
    cmd = talk_notes_command(web_local.library, job, "anthropic")
    assert cmd[-10:] == ["--llm", "lemonade", "--llm-model", "text", "--crop-llm", "lemonade", "--crop-llm-model",
                         "vl", "--no-report-images", "--report"]


def test_without_a_model_that_reads_images_there_is_no_auto_crop(tmp_path, keys):
    keys.setenv("TALK_NOTES_OPENAI_PROVIDERS", "lemonade=http://localhost:13305/v1")
    catalog = Catalog(fetch=lists(lemonade={"text": ModelInfo(None, False)}), background=False)
    app = create_app(Settings(tmp_path / "data", "lemonade", models=catalog.suggestions, catalog=catalog),
                     start_worker=False)
    with TestClient(app) as client:
        assert '<select name="crop_llm"' not in client.get("/").text
        client.post("/talks", data={"url": "https://example.com/v", "report": "true"})
        (job,) = app.state.library.list()
        cmd = talk_notes_command(app.state.library, job, "lemonade:text")
        assert cmd[-8:] == ["--llm", "lemonade", "--llm-model", "text", "--crop", "none", "--no-report-images",
                            "--report"]


def test_talks_are_served_as_markdown_for_agents(web):
    job_id = submit(web, url="https://www.youtube.com/watch?v=abc", report="true").headers["location"].rsplit("/", 1)[1]
    assert web.get(f"/talks/{job_id}.md").status_code == 404  # not processed yet
    assert "No talks yet." in web.get("/llms.txt").text
    web.run_next()
    root = web.library.talk_dir(job_id)
    (root / "meta.json").write_text(json.dumps({"title": 'A "Great" Talk', "channel": "Conf", "upload_date": "20261123",
                                                "duration": 1224, "description": "Fallback.\nMore."}))
    (root / "report.md").write_text("# A Great Talk\n\n## Summary\nIt argues **one** thing. "
                                    "[[0:57](https://youtu.be/abc?t=57)] Then more.\n\n![s](slides/slide_001.jpg)\n")

    r = web.get(f"/talks/{job_id}.md")
    assert r.headers["content-type"].startswith("text/markdown")
    head, body = r.text.split("---\n")[1:3]
    assert 'title: "A Great Talk"' in head  # the job's title, set when it finished
    for line in ['channel: "Conf"', 'uploaded: "2026-11-23"', 'duration: "00:20:24"',
                 'source: "https://www.youtube.com/watch?v=abc"', 'summary: "It argues one thing."',
                 'content: "report"', f'report: "/talks/{job_id}/files/report.md"',
                 f'transcript: "/talks/{job_id}/files/talk.md"', "slides: 1", f'page: "/talks/{job_id}"']:
        assert line in head
    assert f"![s](/talks/{job_id}/files/slides/slide_001.jpg)" in body and "(https://youtu.be/abc?t=57)" in body

    index = web.get("/llms.txt").text
    assert index.startswith("# Talk notes\n\n> ")
    assert "How to use this library as an agent" in index and "Frontmatter fields:" in index
    assert index.index("Frontmatter fields:") < index.index("## Talks")
    assert f"- [A Great Talk](/talks/{job_id}.md): Conf · 2026-11-23: It argues one thing." in index
    assert 'href="/llms.txt"' in web.get("/").text
    assert f'href="/talks/{job_id}.md"' in web.get(f"/talks/{job_id}").text

    (root / "report.md").unlink()  # no report: the transcript, and the description for the summary
    r = web.get(f"/talks/{job_id}.md").text
    assert 'content: "transcript"' in r and 'summary: "Fallback."' in r and "report:" not in r
    assert f"![Slide 1](/talks/{job_id}/files/slides/slide_001.jpg)" in r


def test_failed_talks_are_not_offered_as_markdown(web):
    job_id = submit(web, url="https://example.com/fail").headers["location"].rsplit("/", 1)[1]
    web.run_next()
    assert web.get(f"/talks/{job_id}.md").status_code == 404
    assert job_id not in web.get("/llms.txt").text
    assert web.get("/talks/nothexatall.md").status_code == 404
