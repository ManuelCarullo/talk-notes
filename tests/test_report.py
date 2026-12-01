import pytest

from talk_notes.llm import FakeLLM, LLMError
from talk_notes.report import write_report


@pytest.fixture
def talk_dir(tmp_path):
    (tmp_path / "slides").mkdir()
    (tmp_path / "talk.md").write_text("# Talk\n")
    slides = []
    for i in (1, 2):
        (tmp_path / "slides" / f"slide_00{i}.jpg").write_bytes(b"jpg")
        slides.append({"index": i, "start": 0.0, "end": 1.0, "image": f"slides/slide_00{i}.jpg"})
    return tmp_path, slides


def test_sends_talk_and_slides_and_writes_the_answer(talk_dir):
    outdir, slides = talk_dir
    llm = FakeLLM(["# Report"])

    path = write_report(outdir, slides, llm, None)

    assert path.read_text() == "# Report\n"
    prompt, files = llm.calls[0]
    assert files == [outdir / "talk.md", outdir / "slides/slide_001.jpg", outdir / "slides/slide_002.jpg"]
    assert "**Talk type:**" in prompt  # bundled prompt
    assert "{{ISSUES_URL}}" not in prompt and "/issues" in prompt
    assert prompt.rstrip().endswith("no preamble or closing remarks.")


def test_custom_prompt_replaces_the_instructions(talk_dir, tmp_path_factory):
    outdir, slides = talk_dir
    custom = tmp_path_factory.mktemp("p") / "prompt.md"
    custom.write_text("Write a haiku. Bugs go to {{ISSUES_URL}}")
    llm = FakeLLM(["haiku"])

    write_report(outdir, slides, llm, custom)

    prompt = llm.calls[0][0]
    assert prompt.startswith("Write a haiku. Bugs go to http")
    assert "**Talk type:**" not in prompt and "talk.md is the talk's transcript" in prompt


def test_llm_errors_propagate_and_write_nothing(talk_dir):
    outdir, slides = talk_dir
    with pytest.raises(LLMError):
        write_report(outdir, slides, FakeLLM([LLMError("down")]), None)
    assert not (outdir / "report.md").exists()
