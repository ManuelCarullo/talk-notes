import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

from talk_notes import report
from talk_notes.crop import auto_crop
from talk_notes.llm import ADAPTERS, DEFAULT_OLLAMA_URL, LLMError, make_llm
from talk_notes.render import render_markdown
from talk_notes.source import SourceError, open_source
from talk_notes.transcript import METHODS, get_transcript
from talk_notes.slides import detect_slides
from talk_notes.util import log, slugify


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Show defaults only where there is one worth showing."""

    def _get_help_string(self, action: argparse.Action) -> str:
        if action.default in (None, False) or action.default is argparse.SUPPRESS:
            return action.help or ""
        return super()._get_help_string(action)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="talk-notes",
        description="Turn a talk (YouTube/yt-dlp URL or local video) into slides + aligned transcript + report.",
        formatter_class=_HelpFormatter,
    )
    p.add_argument("source", help="video URL (anything yt-dlp supports) or local video file")
    p.add_argument("-o", "--out", type=Path, default=Path("out"), help="parent output directory")
    p.add_argument("--name", help="output folder name (default: from the title)")
    p.add_argument("--force", action="store_true", help="redo every step instead of reusing earlier outputs")
    p.add_argument("--keep-media", action="store_true", help="keep downloaded video/audio after processing")

    t = p.add_argument_group("transcript")
    t.add_argument("--transcript", choices=METHODS, default="whisper",
                   help="local speech recognition, or the captions the video site already has (fast, lower "
                        "quality; URLs only)")
    t.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    t.add_argument("--whisper-model", help="faster-whisper model (default: large-v3-turbo on cuda, small on cpu)")
    t.add_argument("--compute-type", help="CTranslate2 compute type (default: float16 on cuda, int8 on cpu)")
    t.add_argument("--language", help="spoken language code, e.g. en (default: auto-detect)")

    s = p.add_argument_group("slides")
    s.add_argument("--no-slides", action="store_true", help="skip slide extraction")
    s.add_argument("--max-height", type=int, default=1080, help="max video resolution to download")
    s.add_argument("--slide-interval", type=float, default=2.0, help="seconds between sampled frames")
    s.add_argument("--slide-threshold", type=int, default=12,
                   help="perceptual-hash bit difference that counts as a new slide (lower = more slides)")
    s.add_argument("--min-slide-duration", type=float, default=4.0, help="ignore pictures shown for less than this")
    s.add_argument("--crop", default="auto",
                   help="slide area as ffmpeg crop w:h:x:y, 'auto' to have a vision model find it, or 'none' "
                        "for the full frame; used for change detection and the saved images, to cut away a "
                        "speaker camera or conference banner")

    m = p.add_argument_group("LLM (used by --crop auto and the report)")
    m.add_argument("--llm", choices=sorted(ADAPTERS), default="claude",
                   help="claude runs the Claude Code CLI; ollama is fully local")
    m.add_argument("--llm-model", help="model name for the LLM backend (default: the backend's own default)")
    m.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama server used by --llm ollama")

    r = p.add_argument_group("report")
    r.add_argument("--report", action=argparse.BooleanOptionalAction, default=True,
                   help="write report.md with the LLM")
    r.add_argument("--prompt", type=Path, help="Markdown file replacing the report-writing instructions "
                                              "(default: the bundled prompts/report.md)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        run(args)
    except SourceError as e:
        raise SystemExit(f"Error: {e}") from None
    except LLMError as e:
        raise SystemExit(f"Report failed: {e}") from None


def run(args: argparse.Namespace) -> None:
    llm = make_llm(args.llm, args.llm_model, args.ollama_url)
    source = open_source(args.source)
    meta = source.meta

    name = args.name or slugify(meta.title) + (f"-{meta.id}" if meta.id else "")
    outdir = (args.out / name).resolve()
    media = outdir / "media"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "meta.json").write_text(json.dumps(asdict(meta), indent=2))
    log(f"Output: {outdir}")

    # Transcript
    transcript_file = outdir / "transcript.json"
    if transcript_file.exists() and not args.force:
        segments = json.loads(transcript_file.read_text())
    else:
        segments = get_transcript(source, args.transcript, media, args.language, args.device,
                                  args.whisper_model, args.compute_type)
        transcript_file.write_text(json.dumps(segments, indent=2))

    # Slides
    slides_file = outdir / "slides.json"
    if args.no_slides:
        slides = []
    elif slides_file.exists() and not args.force:
        slides = json.loads(slides_file.read_text())
    else:
        video = source.video(media, args.max_height)
        crop = None if args.crop == "none" else args.crop
        if crop == "auto":
            crop_file = outdir / "crop" / "crop.json"
            if crop_file.exists() and not args.force:
                crop = json.loads(crop_file.read_text())["crop"]
            else:
                crop = auto_crop(video, outdir, llm)
        slides = detect_slides(video, outdir / "slides", args.slide_interval, args.slide_threshold,
                               args.min_slide_duration, crop)
        slides_file.write_text(json.dumps(slides, indent=2))

    (outdir / "talk.md").write_text(render_markdown(meta, slides, segments, source.link))
    if not args.keep_media:
        shutil.rmtree(media, ignore_errors=True)

    # Report
    if args.report:
        report.write_report(outdir, slides, llm, args.prompt)

    log(f"Done: {outdir / 'talk.md'}" + (f", {outdir / 'report.md'}" if args.report else ""))
