import argparse
import json
import shutil
from pathlib import Path

from talk_notes import download, report
from talk_notes.render import render_markdown
from talk_notes.slides import detect_slides
from talk_notes.util import log, slugify


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="talk-notes",
        description="Turn a talk (YouTube/yt-dlp URL or local video) into slides + aligned transcript + report.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("source", help="video URL (anything yt-dlp supports) or local video file")
    p.add_argument("-o", "--out", type=Path, default=Path("out"), help="parent output directory")
    p.add_argument("--name", help="output folder name (default: from the title)")
    p.add_argument("--force", action="store_true", help="redo every step instead of reusing earlier outputs")
    p.add_argument("--keep-media", action="store_true", help="keep downloaded video/audio after processing")

    t = p.add_argument_group("transcript")
    t.add_argument("--transcript", choices=["whisper", "youtube"], default="whisper",
                   help="speech recognition locally, or the captions YouTube already has (fast, lower quality)")
    t.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    t.add_argument("--model", help="faster-whisper model (default: large-v3-turbo on cuda, small on cpu)")
    t.add_argument("--compute-type", help="CTranslate2 compute type (default: float16 on cuda, int8 on cpu)")
    t.add_argument("--language", help="spoken language code, e.g. en (default: auto-detect)")

    s = p.add_argument_group("slides")
    s.add_argument("--no-slides", action="store_true", help="skip slide extraction")
    s.add_argument("--max-height", type=int, default=1080, help="max video resolution to download")
    s.add_argument("--slide-interval", type=float, default=2.0, help="seconds between sampled frames")
    s.add_argument("--slide-threshold", type=int, default=12,
                   help="perceptual-hash bit difference that counts as a new slide (lower = more slides)")
    s.add_argument("--min-slide-duration", type=float, default=4.0, help="ignore pictures shown for less than this")
    s.add_argument("--crop", help="ffmpeg crop w:h:x:y of the slide area, used for change detection and the saved "
                                  "images, e.g. to cut away a speaker camera or conference banner")

    r = p.add_argument_group("report")
    r.add_argument("--report", choices=["none", "claude", "ollama"], default="none")
    r.add_argument("--claude-model", help="model for `claude -p`")
    r.add_argument("--ollama-url", default="http://localhost:11434")
    r.add_argument("--ollama-vision-model", default="qwen2.5vl:7b", help="describes each slide")
    r.add_argument("--ollama-model", default="qwen2.5vl:7b", help="writes the report")
    r.add_argument("--ollama-ctx", type=int, default=32768, help="context window for the report request")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    url = args.source if download.is_url(args.source) else None
    if url:
        meta = download.fetch_info(url)
    else:
        path = Path(args.source).expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"Not a URL or file: {args.source}")
        meta = {"title": path.stem, "url": None}
    if args.transcript == "youtube" and not url:
        raise SystemExit("--transcript youtube needs a URL")

    name = args.name or slugify(meta["title"] or "talk") + (f"-{meta['id']}" if meta.get("id") else "")
    outdir = (args.out / name).resolve()
    media = outdir / "media"
    media.mkdir(parents=True, exist_ok=True)
    (outdir / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"Output: {outdir}")

    # Transcript
    transcript_file = outdir / "transcript.json"
    if transcript_file.exists() and not args.force:
        segments = json.loads(transcript_file.read_text())
    else:
        if args.transcript == "youtube":
            segments = download.youtube_transcript(url, media, args.language)
        else:
            from talk_notes.transcribe import resolve_device, whisper_transcript

            device = resolve_device(args.device)
            audio = download.download_audio(url, media) if url else path
            segments = whisper_transcript(audio, device, args.model, args.compute_type, args.language)
        transcript_file.write_text(json.dumps(segments, indent=2))

    # Slides
    slides_file = outdir / "slides.json"
    if args.no_slides:
        slides = []
    elif slides_file.exists() and not args.force:
        slides = json.loads(slides_file.read_text())
    else:
        video = download.download_video(url, media, args.max_height) if url else path
        slides = detect_slides(video, outdir / "slides", args.slide_interval, args.slide_threshold,
                               args.min_slide_duration, args.crop)
        slides_file.write_text(json.dumps(slides, indent=2))

    (outdir / "talk.md").write_text(render_markdown(meta, slides, segments))
    if not args.keep_media:
        shutil.rmtree(media, ignore_errors=True)

    # Report
    if args.report == "claude":
        report.claude_report(outdir, args.claude_model)
    elif args.report == "ollama":
        if slides:
            log("Describing slides with Ollama")
            report.describe_slides(outdir, slides, args.ollama_url, args.ollama_vision_model)
        text_doc = render_markdown(meta, slides, segments, with_descriptions=True)
        report.ollama_report(outdir, text_doc, args.ollama_url, args.ollama_model, args.ollama_ctx)

    log(f"Done: {outdir / 'talk.md'}" + (f", {outdir / 'report.md'}" if args.report != "none" else ""))
