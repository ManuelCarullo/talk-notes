import json

import pytest

from talk_notes import cli, transcribe
from talk_notes.llm import ADAPTERS, FakeLLM

SEGMENTS = [{"start": 1.0, "end": 3.0, "text": "First slide speech."},
            {"start": 7.0, "end": 9.0, "text": "Second slide speech."}]


@pytest.fixture
def fake_backends(monkeypatch):
    """Replace Whisper with canned segments and the claude backend with a scripted fake."""
    llm = FakeLLM(lambda prompt, files: json.dumps({"box": [0.18, 0.04, 0.95, 0.82], "layout": "box"})
                  if "frames sampled" in prompt else "# Report\n\n**Talk type:** test")
    monkeypatch.setitem(ADAPTERS, "claude", lambda model, url: llm)
    monkeypatch.setattr(transcribe, "resolve_device", lambda device: "cpu")
    monkeypatch.setattr(transcribe, "whisper_transcript", lambda audio, *a: SEGMENTS)
    return llm


def test_local_video_end_to_end(two_slide_video, tmp_path, fake_backends):
    cli.main([str(two_slide_video), "-o", str(tmp_path)])

    outdir = tmp_path / "my-talk"
    assert sorted(p.name for p in outdir.iterdir()) == [
        "crop", "meta.json", "report.md", "slides", "slides.json", "talk.md", "transcript.json"]
    slides = json.loads((outdir / "slides.json").read_text())
    assert len(slides) == 2
    talk = (outdir / "talk.md").read_text()
    assert talk.startswith("# My Talk")
    assert "## Slide 1 (00:00:00)" in talk and "## Slide 2 (00:00:06)" in talk  # local files: no links
    assert talk.index("First slide speech.") < talk.index("## Slide 2") < talk.index("Second slide speech.")
    assert json.loads((outdir / "crop" / "crop.json").read_text())["crop"].startswith("47")
    assert (outdir / "report.md").read_text().startswith("# Report")
    prompts = [c[0] for c in fake_backends.calls]
    assert len(prompts) == 2 and "frames sampled" in prompts[0]


def test_second_run_reuses_transcript_slides_and_crop(two_slide_video, tmp_path, fake_backends, monkeypatch):
    cli.main([str(two_slide_video), "-o", str(tmp_path), "--no-report"])
    monkeypatch.setattr(transcribe, "whisper_transcript", lambda *a: pytest.fail("transcribed again"))
    cli.main([str(two_slide_video), "-o", str(tmp_path), "--no-report"])
    assert len(fake_backends.calls) == 1  # crop asked once


@pytest.mark.parametrize(("args", "message"), [
    (["no-such-file.mp4"], "Error: not a file or URL"),
    (["{video}", "--transcript", "captions"], "Error: local files have no captions"),
])
def test_source_errors_exit_cleanly(two_slide_video, tmp_path, fake_backends, args, message):
    argv = [a.replace("{video}", str(two_slide_video)) for a in args] + ["-o", str(tmp_path)]
    with pytest.raises(SystemExit, match=message):
        cli.main(argv)
