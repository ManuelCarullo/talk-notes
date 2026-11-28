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


def _link(meta: dict, t: float) -> str:
    url = meta.get("url")
    if url and "youtube.com/watch" in url:
        return f"[{hms(t)}]({url}&t={int(t)}s)"
    return hms(t)


def render_markdown(meta: dict, slides: list[dict], segments: list[dict], with_descriptions: bool = False) -> str:
    lines = [f"# {meta.get('title') or 'Talk'}", ""]
    for key, label in (("channel", "Channel"), ("upload_date", "Uploaded"), ("url", "Source")):
        if meta.get(key):
            lines.append(f"- {label}: {meta[key]}")
    if meta.get("duration"):
        lines.append(f"- Duration: {hms(meta['duration'])}")
    lines.append("")
    if meta.get("description"):
        lines += ["## Video description", "", meta["description"].strip(), ""]

    if not slides:
        slides = [{"index": 0, "start": 0.0, "end": float("inf"), "image": None}]
    for slide, segs in zip(slides, assign_segments(slides, segments)):
        lines.append(f"## Slide {slide['index']} ({_link(meta, slide['start'])})")
        lines.append("")
        if with_descriptions and slide.get("description"):
            lines += ["Slide content:", "", slide["description"].strip(), ""]
        elif slide.get("image"):
            lines += [f"![Slide {slide['index']}]({slide['image']})", ""]
        text = " ".join(s["text"] for s in segs).strip()
        lines += [f"Speaker: {text}" if with_descriptions else text or "_(no speech)_", ""]
    return "\n".join(lines)
