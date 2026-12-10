import argparse
import hashlib
import sys
from pathlib import Path

from talk_notes import report
from talk_notes.config import ConfigError, apply_config, config_path
from talk_notes.crop import auto_crop
from talk_notes.llm import (
    DEFAULT_OLLAMA_URL,
    LLMError,
    backends,
    is_openai_compatible,
    make_llm,
)
from talk_notes.render import render_markdown
from talk_notes.slides import detect_slides
from talk_notes.source import SourceError, open_source
from talk_notes.talk_folder import STEPS, TalkFolder
from talk_notes.transcribe import TranscribeError
from talk_notes.transcript import METHODS, get_transcript, transcript_params
from talk_notes.util import log


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Show defaults only where there is one worth showing."""

    def _get_help_string(self, action: argparse.Action) -> str:
        if action.default in (None, False, set()) or action.default is argparse.SUPPRESS:
            return action.help or ""
        return super()._get_help_string(action)


def _steps(value: str) -> set[str]:
    steps = {s.strip() for s in value.split(",") if s.strip()}
    if steps == {"all"}:
        return set(STEPS)
    unknown = steps - set(STEPS)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown step(s): {', '.join(sorted(unknown))}")
    return steps


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    config = config_path()
    p = argparse.ArgumentParser(
        prog="talk-notes",
        description="Turn a talk (YouTube/yt-dlp URL or local video) into slides + aligned transcript + report.",
        epilog=f"Defaults can be changed in {config} (TOML, option names without dashes as keys).",
        formatter_class=_HelpFormatter,
    )
    p.add_argument("source", help="video URL (anything yt-dlp supports) or local video file")
    p.add_argument("-o", "--out", type=Path, default=Path("out"), help="parent output directory")
    p.add_argument("--name", help="output folder name (default: from the title)")
    p.add_argument("--redo", type=_steps, default=set(), metavar="STEPS",
                   help="redo these steps even if their results are still valid: comma-separated from "
                        f"{', '.join(STEPS)}, or 'all'. Steps whose options changed are redone automatically")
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
    s.add_argument("--min-slide-duration", type=float, default=4.0,
                   help="shortest slide in seconds; raise it for live coding to get fewer, fuller slides")
    s.add_argument("--crop", default="auto",
                   help="slide area as ffmpeg crop w:h:x:y, 'auto' to have a vision model find it, or 'none' "
                        "for the full frame; used for change detection and the saved images, to cut away a "
                        "speaker camera or conference banner")

    try:
        llm_backends = backends()
    except LLMError as e:
        p.error(str(e))
    m = p.add_argument_group("LLM (used by --crop auto and the report)")
    m.add_argument("--llm", choices=llm_backends, default="claude",
                   help="claude runs the Claude Code CLI, codex the Codex CLI, anthropic the Claude API (ANTHROPIC_API_KEY), "
                        "openai any OpenAI-compatible API (OPENAI_API_KEY, --openai-url); ollama is fully local. "
                        "More OpenAI-compatible APIs: list them in TALK_NOTES_OPENAI_PROVIDERS as name=url,... "
                        "and use the name, with the key in <NAME>_API_KEY")
    m.add_argument("--llm-model", help="model name for the LLM backend (default: the backend's own default)")
    m.add_argument("--crop-llm", choices=llm_backends,
                   help="a different backend for --crop auto only, e.g. a cheaper vision model (default: --llm)")
    m.add_argument("--crop-llm-model", help="model for --crop auto (default: --llm-model if --crop-llm is the "
                                            "same backend as --llm, else that backend's own default)")
    m.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama server used by --llm ollama")
    m.add_argument("--openai-url", help="base URL of the API used by --llm openai, e.g. https://openrouter.ai/api/v1 "
                                        "(default: OPENAI_BASE_URL, else https://api.openai.com/v1)")

    r = p.add_argument_group("report")
    r.add_argument("--report", action=argparse.BooleanOptionalAction, default=True,
                   help="write report.md with the LLM")
    r.add_argument("--report-images", action=argparse.BooleanOptionalAction, default=True,
                   help="send the slide images to the report model along with talk.md; turn off for models "
                        "that read only text")
    r.add_argument("--prompt", type=Path, help="Markdown file replacing the report-writing instructions "
                                              "(default: the bundled prompts/report.md)")
    try:
        apply_config(p, config)
    except ConfigError as e:
        p.error(str(e))
    args = p.parse_args(argv)
    if is_openai_compatible(args.llm) and not args.llm_model:
        p.error(f"--llm {args.llm} needs --llm-model (providers name their models differently)")
    if args.crop_llm and is_openai_compatible(args.crop_llm) and not crop_llm_settings(args)[1]:
        p.error(f"--crop-llm {args.crop_llm} needs --crop-llm-model (providers name their models differently)")
    return args


def crop_llm_settings(args: argparse.Namespace) -> tuple[str, str | None]:
    """The backend and model for --crop auto: --crop-llm and --crop-llm-model, falling back to the
    report's --llm, and to its --llm-model only when the backend is the same."""
    backend = args.crop_llm or args.llm
    if args.crop_llm_model:
        return backend, args.crop_llm_model
    return backend, args.llm_model if backend == args.llm else None


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["serve"] and not Path("serve").exists():
        try:
            from talk_notes.web.app import serve
        except ImportError as e:
            raise SystemExit(f"talk-notes serve needs the web extra ({e.name} is missing): "
                             "install talk-notes[web,anthropic]") from None
        serve(argv[1:])
        return
    args = parse_args(argv)
    try:
        run(args)
    except (SourceError, TranscribeError) as e:
        raise SystemExit(f"Error: {e}") from None
    except LLMError as e:
        raise SystemExit(f"Report failed: {e}") from None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run(args: argparse.Namespace) -> None:
    llm = make_llm(args.llm, args.llm_model, args.ollama_url, args.openai_url)
    crop_backend, crop_model = crop_llm_settings(args)
    crop_llm = llm if (crop_backend, crop_model) == (args.llm, args.llm_model) else \
        make_llm(crop_backend, crop_model, args.ollama_url, args.openai_url)
    source = open_source(args.source)
    folder = TalkFolder.for_talk(args.out, source.meta, args.name, args.redo)
    log(f"Output: {folder.root}")

    params = transcript_params(args.transcript, args.language, args.device, args.whisper_model, args.compute_type)
    segments = folder.cached("transcript", params,
                             lambda: get_transcript(source, params, folder.media_dir, args.device))

    slides = []
    if not args.no_slides:
        if args.crop == "auto":
            result = folder.cached("crop", {"crop": "auto", "llm": crop_llm.name},
                                   lambda: auto_crop(source.video(folder.media_dir, args.max_height),
                                                     folder.crop_dir, crop_llm))
            crop = result["crop"] if result else None
            mask = result.get("mask") if result else None
        else:
            crop, mask = (None if args.crop == "none" else args.crop), None
            folder.cached("crop", {"crop": args.crop}, lambda: {"crop": crop})

        def find_slides() -> list[dict]:
            found = detect_slides(source.video(folder.media_dir, args.max_height), folder.slides_dir,
                                  args.slide_interval, args.slide_threshold, args.min_slide_duration, crop, mask)
            return [{**s, "image": folder.relative(s["image"])} for s in found]

        params = {"interval": args.slide_interval, "threshold": args.slide_threshold,
                  "min_duration": args.min_slide_duration, "max_height": args.max_height, "crop": crop,
                  "mask": mask}
        # Slides from before talk-notes.json without a recorded crop were made from the full frame.
        legacy = {**params, "mask": None} if folder.was_adopted("crop") else {**params, "crop": None, "mask": None}
        slides = folder.cached("slides", params, find_slides, legacy_params=legacy)

    folder.talk_md.write_text(render_markdown(source.meta, slides, segments, source.link), encoding="utf-8")
    folder.finish(args.keep_media)

    if args.report:
        prompt = report.load_prompt(args.prompt)
        images = [folder.root / s["image"] for s in slides] if args.report_images else []
        params = {"talk_md": _sha256(folder.talk_md.read_bytes()),
                  "slides": _sha256(b"".join(i.read_bytes() for i in images)),
                  "prompt": _sha256(prompt.encode()), "llm": llm.name}
        if not args.report_images:  # only then, so reports made before the option stay valid
            params["images"] = False
        folder.cached("report", params, lambda: report.generate_report(folder.talk_md, images, llm, prompt,
                                                                             text_only=not args.report_images))

    log(f"Done: {folder.talk_md}" + (f", {folder.report_md}" if args.report else ""))
