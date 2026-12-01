from collections.abc import Callable

from talk_notes.source import Meta
from talk_notes.util import hms


def assign_segments(slides: list[dict], segments: list[dict]) -> list[list[dict]]:
    """Group transcript segments under the slide on screen at each segment's midpoint."""
    groups: list[list[dict]] = [[] for _ in slides]
    i = 0
    for seg in segments:
        mid = (seg["start"] + seg["end"]) / 2
        while i + 1 < len(slides) and mid >= slides[i + 1]["start"]:
            i += 1
        groups[i].append(seg)
    return groups


def render_markdown(meta: Meta, slides: list[dict], segments: list[dict],
                    link: Callable[[float], str | None] = lambda t: None) -> str:
    """talk.md: metadata, then each slide image with the speech while it was on screen.

    `link(seconds)` gives the URL that opens the talk at that time, or None for a plain timestamp.
    """
    def stamp(t: float) -> str:
        url = link(t)
        return f"[{hms(t)}]({url})" if url else hms(t)

    lines = [f"# {meta.title}", ""]
    for value, label in ((meta.channel, "Channel"), (meta.upload_date, "Uploaded"), (meta.url, "Source")):
        if value:
            lines.append(f"- {label}: {value}")
    if meta.duration:
        lines.append(f"- Duration: {hms(meta.duration)}")
    lines.append("")
    if meta.description:
        lines += ["## Video description", "", meta.description.strip(), ""]

    if not slides:
        slides = [{"index": 0, "start": 0.0, "end": float("inf"), "image": None}]
    for slide, segs in zip(slides, assign_segments(slides, segments)):
        lines.append(f"## Slide {slide['index']} ({stamp(slide['start'])})")
        lines.append("")
        if slide.get("image"):
            lines += [f"![Slide {slide['index']}]({slide['image']})", ""]
        text = " ".join(s["text"] for s in segs).strip()
        lines += [text or "_(no speech)_", ""]
    return "\n".join(lines)
