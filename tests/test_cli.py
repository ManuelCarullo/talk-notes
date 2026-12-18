import json

import pytest

from talk_notes import cli, transcribe
from talk_notes.llm import ADAPTERS, FakeLLM

SEGMENTS = [{"start": 1.0, "end": 3.0, "text": "First slide speech."},
            {"start": 7.0, "end": 9.0, "text": "Second slide speech."}]


@pytest.fixture
def fake_backends(monkeypatch):
    """Replace Whisper with canned segments and the claude backend with a scripted fake."""
    llm = FakeLLM(lambda prompt, files: json.dumps({"box": [0.18, 0.04, 0.95, 0.82],
                                                    "camera": [0.76, 0.54, 0.92, 0.78], "layout": "box"})
                  if "frames sampled" in prompt else "# Report\n\n**Talk type:** test")
    monkeypatch.setitem(ADAPTERS, "claude", lambda *args: llm)
    monkeypatch.setattr(transcribe, "resolve_device", lambda device: "cpu")
    monkeypatch.setattr(transcribe, "whisper_transcript", lambda audio, *a: SEGMENTS)
    return llm


def test_local_video_end_to_end(two_slide_video, tmp_path, fake_backends):
    cli.main([str(two_slide_video), "-o", str(tmp_path)])

    outdir = tmp_path / "my-talk"
    assert sorted(p.name for p in outdir.iterdir()) == [
        "crop", "meta.json", "report.md", "slides", "slides.json", "talk-notes.json", "talk.md", "transcript.json"]
    slides = json.loads((outdir / "slides.json").read_text())
    assert len(slides) == 2
    talk = (outdir / "talk.md").read_text()
    assert talk.startswith("# My Talk")
    assert "## Slide 1 (00:00:00)" in talk and "## Slide 2 (00:00:06)" in talk  # local files: no links
    assert talk.index("First slide speech.") < talk.index("## Slide 2") < talk.index("Second slide speech.")
    manifest = json.loads((outdir / "talk-notes.json").read_text())
    assert manifest["steps"]["crop"]["value"]["crop"].startswith("47")
    assert sorted(manifest["steps"]) == ["crop", "report", "slides", "transcript"]
    assert [p.name for p in (outdir / "crop").iterdir()] == ["preview.jpg"]
    assert manifest["steps"]["slides"]["params"]["mask"] == manifest["steps"]["crop"]["value"]["mask"]
    assert (outdir / "report.md").read_text().startswith("# Report")
    prompts = [c[0] for c in fake_backends.calls]
    assert len(prompts) == 2 and "frames sampled" in prompts[0]



def test_crop_and_report_can_use_different_backends(two_slide_video, tmp_path, fake_backends, monkeypatch):
    made = []
    monkeypatch.setitem(ADAPTERS, "codex", lambda model, *rest: made.append(model) or fake_backends)
    report_only = FakeLLM(lambda prompt, files: "# Report from claude")
    monkeypatch.setitem(ADAPTERS, "claude", lambda *args: report_only)

    cli.main([str(two_slide_video), "-o", str(tmp_path), "--crop-llm", "codex", "--crop-llm-model", "small"])

    assert made == ["small"]
    assert ["frames sampled" in c[0] for c in fake_backends.calls] == [True]
    assert len(report_only.calls) == 1 and "frames sampled" not in report_only.calls[0][0]
    assert (tmp_path / "my-talk" / "report.md").read_text().startswith("# Report from claude")


class Spy:
    """Counts Whisper runs and slide detections while delegating to the real/fake implementations."""

    def __init__(self, monkeypatch):
        from talk_notes import cli as cli_module

        self.transcripts = self.detections = 0
        real_detect = cli_module.detect_slides

        def whisper(*a):
            self.transcripts += 1
            return SEGMENTS

        def detect(*a, **k):
            self.detections += 1
            return real_detect(*a, **k)

        monkeypatch.setattr(transcribe, "whisper_transcript", whisper)
        monkeypatch.setattr(cli_module, "detect_slides", detect)


def _run(video, out, *extra):
    cli.main([str(video), "-o", str(out), *extra])


def test_unchanged_second_run_redoes_nothing(two_slide_video, tmp_path, fake_backends, monkeypatch):
    spy = Spy(monkeypatch)
    _run(two_slide_video, tmp_path)
    _run(two_slide_video, tmp_path)
    assert (spy.transcripts, spy.detections, len(fake_backends.calls)) == (1, 1, 2)  # crop + report, once each


def test_changed_threshold_redoes_only_slides(two_slide_video, tmp_path, fake_backends, monkeypatch):
    spy = Spy(monkeypatch)
    _run(two_slide_video, tmp_path, "--no-report")
    _run(two_slide_video, tmp_path, "--no-report", "--slide-threshold", "20")
    assert (spy.transcripts, spy.detections, len(fake_backends.calls)) == (1, 2, 1)


def test_changed_crop_redoes_crop_and_slides(two_slide_video, tmp_path, fake_backends, monkeypatch):
    spy = Spy(monkeypatch)
    _run(two_slide_video, tmp_path, "--no-report")
    _run(two_slide_video, tmp_path, "--no-report", "--crop", "none")
    assert (spy.transcripts, spy.detections) == (1, 2)
    manifest = json.loads((tmp_path / "my-talk" / "talk-notes.json").read_text())
    assert manifest["steps"]["crop"]["params"] == {"crop": "none"}
    assert manifest["steps"]["slides"]["params"]["crop"] is None


def test_no_report_images_sends_only_the_transcript_and_redoes_only_the_report(two_slide_video, tmp_path,
                                                                             fake_backends, monkeypatch):
    spy = Spy(monkeypatch)
    _run(two_slide_video, tmp_path)
    _run(two_slide_video, tmp_path, "--no-report-images")
    assert (spy.transcripts, spy.detections) == (1, 1)
    files = fake_backends.calls[-1][1]
    assert [f.name for f in files] == ["talk.md"]
    manifest = json.loads((tmp_path / "my-talk" / "talk-notes.json").read_text())
    assert manifest["steps"]["report"]["params"]["images"] is False


def test_named_provider_is_a_backend_that_needs_a_model(monkeypatch, capsys):
    monkeypatch.setenv("TALK_NOTES_OPENAI_PROVIDERS", "lemonade=http://localhost:13305/v1")
    args = cli.parse_args(["talk.mp4", "--llm", "lemonade", "--llm-model", "Qwen3-VL"])
    assert args.llm == "lemonade"
    with pytest.raises(SystemExit):
        cli.parse_args(["talk.mp4", "--llm", "lemonade"])
    assert "--llm lemonade needs --llm-model" in capsys.readouterr().err
    monkeypatch.setenv("TALK_NOTES_OPENAI_PROVIDERS", "claude=http://x/v1")
    with pytest.raises(SystemExit):
        cli.parse_args(["talk.mp4"])
    assert "already taken" in capsys.readouterr().err


def test_redo_report_rewrites_only_the_report(two_slide_video, tmp_path, fake_backends, monkeypatch):
    spy = Spy(monkeypatch)
    _run(two_slide_video, tmp_path)
    _run(two_slide_video, tmp_path, "--redo", "report")
    assert (spy.transcripts, spy.detections) == (1, 1)
    report_calls = [prompt for prompt, _ in fake_backends.calls if "frames sampled" not in prompt]
    assert len(report_calls) == 2 and len(fake_backends.calls) == 3  # crop once, report twice


def test_failed_auto_crop_is_retried_next_run(two_slide_video, tmp_path, monkeypatch):
    from talk_notes.llm import LLMError

    answers = iter([LLMError("claude not found"), json.dumps({"box": None, "layout": "full"})])

    def ask(prompt, files):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setitem(ADAPTERS, "claude", lambda *args: FakeLLM(ask))
    monkeypatch.setattr(transcribe, "resolve_device", lambda device: "cpu")
    monkeypatch.setattr(transcribe, "whisper_transcript", lambda *a: SEGMENTS)
    _run(two_slide_video, tmp_path, "--no-report")
    manifest = json.loads((tmp_path / "my-talk" / "talk-notes.json").read_text())
    assert "crop" not in manifest["steps"]
    _run(two_slide_video, tmp_path, "--no-report")
    manifest = json.loads((tmp_path / "my-talk" / "talk-notes.json").read_text())
    assert manifest["steps"]["crop"]["value"]["layout"] == "full"


@pytest.mark.parametrize(("args", "message"), [
    (["no-such-file.mp4"], "Error: not a file or URL"),
    (["{video}", "--redo", "slide"], None),
    (["{video}", "--transcript", "captions"], "Error: local files have no captions"),
])
def test_source_errors_exit_cleanly(two_slide_video, tmp_path, fake_backends, args, message):
    argv = [a.replace("{video}", str(two_slide_video)) for a in args] + ["-o", str(tmp_path)]
    with pytest.raises(SystemExit, match=message) as exc:
        cli.main(argv)
    if message is None:
        assert exc.value.code == 2  # argparse usage error
