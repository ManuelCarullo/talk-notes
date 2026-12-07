from pathlib import Path

import pytest

from talk_notes import cli
from talk_notes.config import config_path


@pytest.fixture
def config(tmp_path, monkeypatch):
    """Write the given TOML to a config file that the CLI picks up."""
    path = tmp_path / "config.toml"
    monkeypatch.setenv("TALK_NOTES_CONFIG", str(path))
    return lambda text: path.write_text(text)


def test_config_sets_defaults(config, monkeypatch):
    monkeypatch.setenv("HOME", "/home/someone")
    monkeypatch.setenv("USERPROFILE", "/home/someone")  # expanduser reads this one on Windows
    config('out = "~/talks"\nllm = "codex"\nwhisper-model = "medium"\nslide_threshold = 16\n'
           'min-slide-duration = 8\nreport = false\nkeep-media = true\n')
    args = cli.parse_args(["talk.mp4"])
    assert args.out == Path("/home/someone/talks")
    assert args.llm == "codex" and args.whisper_model == "medium"
    assert args.slide_threshold == 16 and args.min_slide_duration == 8.0
    assert args.report is False and args.keep_media is True


def test_command_line_overrides_config(config):
    config('llm = "codex"\nreport = false\nslide-threshold = 16\n')
    args = cli.parse_args(["talk.mp4", "--llm", "ollama", "--report", "--slide-threshold", "10"])
    assert args.llm == "ollama" and args.report is True and args.slide_threshold == 10


def test_missing_config_keeps_built_in_defaults():
    args = cli.parse_args(["talk.mp4"])
    assert args.out == Path("out") and args.llm == "claude" and args.report is True


@pytest.mark.parametrize(("text", "message"), [
    ('lm = "codex"', "unknown option 'lm'"),
    ('redo = "all"', "unknown option 'redo'"),
    ('llm = "gpt"', "'gpt' is not one of"),
    ("slide-threshold = 2.5", "slide-threshold"),
    ('slide-threshold = "many"', "slide-threshold"),
    ("keep-media = 1", "expected true or false"),
    ("language = 1", "expected a string"),
    ("llm = [1]", "expected a string or number"),
    ("llm = ", "cannot read"),
])
def test_invalid_config_exits_with_a_message(config, capsys, text, message):
    config(text)
    with pytest.raises(SystemExit) as exc:
        cli.parse_args(["talk.mp4"])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_help_names_the_config_file(config, tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.parse_args(["--help"])
    assert "config.toml" in capsys.readouterr().out.replace("\n", "")


def test_config_path_follows_xdg_config_home(monkeypatch, tmp_path):
    monkeypatch.delenv("TALK_NOTES_CONFIG")
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert config_path() == tmp_path / "talk-notes" / "config.toml"


def test_openai_backend_needs_a_model():
    with pytest.raises(SystemExit):
        cli.parse_args(["talk.mp4", "--llm", "openai"])
    args = cli.parse_args(["talk.mp4", "--llm", "openai", "--llm-model", "m", "--openai-url", "http://x/v1"])
    assert args.openai_url == "http://x/v1"


@pytest.mark.parametrize(("argv", "expected"), [
    ([], ("claude", None)),
    (["--llm-model", "big"], ("claude", "big")),
    (["--llm-model", "big", "--crop-llm", "claude"], ("claude", "big")),
    (["--llm-model", "big", "--crop-llm", "codex"], ("codex", None)),
    (["--llm-model", "big", "--crop-llm-model", "small"], ("claude", "small")),
])
def test_crop_llm_falls_back_to_the_report_llm(argv, expected):
    assert cli.crop_llm_settings(cli.parse_args(["talk.mp4", *argv])) == expected


def test_openai_crop_backend_needs_a_model():
    with pytest.raises(SystemExit):
        cli.parse_args(["talk.mp4", "--crop-llm", "openai"])
    cli.parse_args(["talk.mp4", "--llm", "openai", "--llm-model", "m", "--crop-llm", "openai"])
