import ctypes
import functools
import sys
from pathlib import Path

from talk_notes.util import hms, log

DEFAULTS = {
    # device: (model, compute_type)
    "cuda": ("large-v3-turbo", "float16"),
    "cpu": ("small", "int8"),
}

GPU_INSTALL_HINT = ('run talk-notes with the `gpu` extra: `uvx "talk-notes[gpu]"`, `uv tool install "talk-notes[gpu]"`, '
                    '`pip install "talk-notes[gpu]"`, or `uv sync --extra gpu` in a clone')


class TranscribeError(Exception):
    """Speech recognition can't run as asked, e.g. --device cuda without the CUDA libraries."""


def _preload_cuda_libs() -> None:
    """Load cuBLAS/cuDNN from the `gpu` extra's pip wheels so LD_LIBRARY_PATH needs no setup."""
    try:
        import nvidia
    except ImportError:
        return
    libs = [p for base in nvidia.__path__ for p in Path(base).glob("*/lib/lib*.so*") if "cublas" in p.name or "cudnn" in p.name]
    # Libraries depend on each other; retry until no more can be loaded.
    pending = sorted(libs)
    while pending:
        failed = []
        for lib in pending:
            try:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                failed.append(lib)
        if len(failed) == len(pending):
            break
        pending = failed


def _cuda_libs_load() -> bool:
    """Whether the CUDA libraries faster-whisper needs (cuBLAS, cuDNN) load. Only checked on Linux."""
    if not sys.platform.startswith("linux"):
        return True
    try:
        for name in ("libcublas.so.12", "libcudnn.so.9"):
            ctypes.CDLL(name)  # finds a library preloaded from the wheels, or one on the system's library path
    except OSError:
        return False
    return True


@functools.cache
def resolve_device(device: str) -> str:
    """"cpu" or "cuda". "auto" picks CUDA when a GPU and its libraries are there; raises TranscribeError if
    "cuda" can't work."""
    if device == "cpu":
        return "cpu"
    _preload_cuda_libs()
    if device == "cuda":
        if not _cuda_libs_load():
            raise TranscribeError(f"--device cuda needs the CUDA libraries, which are not installed; {GPU_INSTALL_HINT}")
        return "cuda"
    import ctranslate2

    if ctranslate2.get_cuda_device_count() == 0:
        return "cpu"
    if not _cuda_libs_load():
        log(f"Found an NVIDIA GPU but not the CUDA libraries, so transcribing on CPU. To use the GPU, {GPU_INSTALL_HINT}.")
        return "cpu"
    return "cuda"


def whisper_settings(device: str, model: str | None, compute_type: str | None) -> tuple[str, str, str]:
    """(device, model, compute_type) with "auto" and missing values resolved to the defaults."""
    device = resolve_device(device)
    default_model, default_ct = DEFAULTS[device]
    return device, model or default_model, compute_type or default_ct


def whisper_transcript(audio: Path, device: str, model: str | None, compute_type: str | None, language: str | None) -> list[dict]:
    from faster_whisper import WhisperModel

    default_model, default_ct = DEFAULTS[device]
    model = model or default_model
    compute_type = compute_type or default_ct
    log(f"Transcribing with faster-whisper {model} on {device} ({compute_type})")
    whisper = WhisperModel(model, device=device, compute_type=compute_type)
    segments, info = whisper.transcribe(str(audio), language=language, vad_filter=True, beam_size=5)
    out = []
    for seg in segments:
        out.append({"start": seg.start, "end": seg.end, "text": seg.text.strip()})
        print(f"\r  {hms(seg.end)} / {hms(info.duration)}", end="", flush=True, file=sys.stderr)
    log("")
    return out
