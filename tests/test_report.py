import pytest

from talk_notes.llm import FakeLLM, LLMError
from talk_notes.report import generate_report, load_prompt


@pytest.fixture
def talk(tmp_path):
    (tmp_path / "slides").mkdir()
    talk_md = tmp_path / "talk.md"
    talk_md.write_text("# Talk\n")
    images = []
    for i in (1, 2):
        images.append(tmp_path / "slides" / f"slide_00{i}.jpg")
        images[-1].write_bytes(b"jpg")
    return talk_md, images


def test_sends_talk_and_slides_and_returns_the_answer(talk):
    talk_md, images = talk
    llm = FakeLLM(["# Report"])

    assert generate_report(talk_md, images, llm, load_prompt(None)) == "# Report\n"

    prompt, files = llm.calls[0]
    assert files == [talk_md, *images]
    assert "**Talk type:**" in prompt  # bundled prompt
    assert "{{ISSUES_URL}}" not in prompt and "/issues" in prompt
    assert prompt.rstrip().endswith("no preamble or closing remarks.")


def test_text_only_report_sends_only_the_transcript_and_says_so(talk):
    talk_md, images = talk
    llm = FakeLLM(["# Report"])
    generate_report(talk_md, images, llm, "Write.", text_only=True)
    prompt, files = llm.calls[0]
    assert files == [talk_md]
    assert "are not\nprovided: work from the transcript alone" in prompt


def test_custom_prompt_replaces_the_instructions(tmp_path):
    custom = tmp_path / "prompt.md"
    custom.write_text("Write a haiku. Bugs go to {{ISSUES_URL}}")
    prompt = load_prompt(custom)
    assert prompt.startswith("Write a haiku. Bugs go to http") and "**Talk type:**" not in prompt


def test_llm_errors_propagate(talk):
    talk_md, images = talk
    with pytest.raises(LLMError):
        generate_report(talk_md, images, FakeLLM([LLMError("down")]), load_prompt(None))
