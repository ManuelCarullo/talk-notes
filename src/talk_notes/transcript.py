"""The talk's transcript, from local speech recognition or the source's own captions."""

from talk_notes.source import Segment, Source

METHODS = ("whisper", "captions")


def get_transcript(source: Source, method: str, media_dir, language: str | None = None, device: str = "auto",
                   whisper_model: str | None = None, compute_type: str | None = None) -> list[Segment]:
    if method == "captions":
        return source.captions(language)
    if method != "whisper":
        raise ValueError(f"unknown transcript method {method!r}")
    from talk_notes.transcribe import resolve_device, whisper_transcript  # heavy import, only when needed

    audio = source.audio(media_dir)
    return whisper_transcript(audio, resolve_device(device), whisper_model, compute_type, language)
