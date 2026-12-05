import ctranslate2
import pytest

from talk_notes import cli, transcribe


@pytest.fixture
def gpu(monkeypatch):
    """Pretend to have `count` GPUs, with or without the CUDA libraries."""
    def setup(count=1, libs=True):
        monkeypatch.setattr(transcribe, "_preload_cuda_libs", lambda: None)
        monkeypatch.setattr(transcribe, "_cuda_libs_load", lambda: libs)
        monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: count)
    transcribe.resolve_device.cache_clear()
    yield setup
    transcribe.resolve_device.cache_clear()


def test_auto_uses_cuda_with_gpu_and_libraries(gpu):
    gpu(count=1)
    assert transcribe.resolve_device("auto") == "cuda"


def test_auto_uses_cpu_without_gpu(gpu):
    gpu(count=0, libs=False)
    assert transcribe.resolve_device("auto") == "cpu"


def test_auto_falls_back_to_cpu_and_says_how_to_install(gpu, capsys):
    gpu(count=1, libs=False)
    assert transcribe.resolve_device("auto") == "cpu"
    err = capsys.readouterr().err
    assert "not the CUDA libraries" in err and 'uvx "talk-notes[gpu]"' in err


def test_cuda_without_libraries_exits_with_install_hint(gpu, two_slide_video, tmp_path):
    gpu(count=1, libs=False)
    with pytest.raises(SystemExit) as exc:
        cli.main([str(two_slide_video), "-o", str(tmp_path), "--device", "cuda", "--no-report", "--crop", "none"])
    assert "needs the CUDA libraries" in str(exc.value) and "talk-notes[gpu]" in str(exc.value)


def test_cpu_needs_no_cuda_check(gpu):
    gpu(count=1, libs=False)
    assert transcribe.resolve_device("cpu") == "cpu"
