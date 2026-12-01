"""The talk's transcript, from local speech recognition or the source's own captions."""

from pathlib import Path

from talk_notes.source import Segment, Source

METHODS = ("whisper", "captions")


def transcript_params(method: str, language: str | None, device: str = "auto", whisper_model: str | None = None,
                      compute_type: str | None = None) -> dict:
    """What decides the transcript's content: changing any of it redoes the transcript."""
    if method == "captions":
        return {"method": method, "language": language}
    if method != "whisper":
        raise ValueError(f"unknown transcript method {method!r}")
    from talk_notes import transcribe  # heavy import, only when needed

    device, model, compute_type = transcribe.whisper_settings(device, whisper_model, compute_type)
    # The device changes speed, not content, so it is not a parameter.
    return {"method": method, "language": language, "whisper_model": model, "compute_type": compute_type}


def get_transcript(source: Source, params: dict, media_dir: Path, device: str = "auto") -> list[Segment]:
    """The transcript described by `params` (from `transcript_params`)."""
    if params["method"] == "captions":
        return source.captions(params["language"])
    from talk_notes import transcribe

    audio = source.audio(media_dir)
    return transcribe.whisper_transcript(audio, transcribe.resolve_device(device), params["whisper_model"],
                                         params["compute_type"], params["language"])
