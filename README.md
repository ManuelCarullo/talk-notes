# talk-notes

Turns a recorded tech talk into a knowledge-base entry:

- `slides/`: one image per slide, detected from the video.
- `talk.md`: the transcript grouped under each slide, with timestamp links back to the video.
- `report.md` (optional): a structured reference document written by an LLM from `talk.md` and the slide images.

Everything up to `talk.md` runs locally (yt-dlp, faster-whisper, ffmpeg). The report step uses either Claude Code (`claude -p`) or a local Ollama model.

## Setup

Requires [uv](https://docs.astral.sh/uv/). ffmpeg is used from `PATH` if installed, otherwise a bundled static build is used. YouTube downloads need a JS runtime (Node or Deno) on `PATH`.

```sh
uv sync               # CPU only
uv sync --extra gpu   # NVIDIA GPU: adds the CUDA 12 cuBLAS/cuDNN wheels (needs an NVIDIA driver)
```

## Usage

```sh
uv run talk-notes "https://www.youtube.com/watch?v=VIDEO_ID"                  # slides + talk.md
uv run talk-notes "https://www.youtube.com/watch?v=VIDEO_ID" --report claude  # + report.md via Claude Code
uv run talk-notes ~/Videos/talk.mp4 --device cuda --report ollama             # local file, all local
```

Output goes to `out/<title>-<id>/`. Steps whose output already exists are reused, so re-running with a different `--report` only redoes the report. Pass `--force` to redo everything.

### Transcription

| Option | Default | Notes |
|---|---|---|
| `--device auto\|cpu\|cuda` | `auto` | `auto` uses CUDA when a GPU is visible |
| `--model` | `large-v3` on CUDA, `small` on CPU | Any faster-whisper model, e.g. `medium`, `large-v3-turbo`, `distil-large-v3` |
| `--language` | auto-detect | Setting it (`en`) avoids misdetection |
| `--transcript youtube` | off | Uses YouTube's own captions: seconds instead of minutes, but auto-captions have no punctuation |

As a reference point, an 18-minute talk took about 4.5 minutes end to end with `small` on a 4-core CPU.

### Slides

A frame is sampled every `--slide-interval` seconds and perceptually hashed. A new slide starts when the picture changes by more than `--slide-threshold` bits. The last frame of each stretch is saved, so incremental builds are captured complete.

- Too many near-duplicates (live coding, video clips): raise `--slide-threshold` or `--min-slide-duration`.
- Missed slides: lower `--slide-threshold`.
- Conference layouts (slides in a box, speaker camera, rotating banner) split every banner change into a new slide. Pass `--crop w:h:x:y` (ffmpeg crop syntax, in source pixels) for the slide area. It is used for detection and for the saved images. Find the box by opening a frame from a first run, e.g. `--crop 1472:828:430:15` for AI Engineer 2026 recordings.
- Use `--keep-media` while tuning, delete `slides.json`, and re-run: the transcript is reused and only slides are redone.
- If the speaker published the deck (Speaker Deck, a conference site), those slides will be sharper than video frames.

### Report

- `--report claude` runs `claude -p` read-only in the output folder. It reads `talk.md` and every slide image, and the report it returns is saved as `report.md`. Use `--claude-model` to pick a model.
- `--report ollama` is fully local and runs in two passes. First a vision model (`--ollama-vision-model`, default `qwen2.5vl:7b`) transcribes each slide; the results are cached in `slides.json`. Then `--ollama-model` writes the report from the text. A 7B vision model needs roughly 8 GB of RAM/VRAM, and it is slow on CPU.

The prompt lives in `src/talk_notes/report.py` (`REPORT_PROMPT`).

## Using the output

Copy the talk folder (or just `report.md` plus `slides/`) into a repo's docs and point Claude Code at it, e.g. from `CLAUDE.md`: `See docs/talks/<name>/report.md for ...`. `talk.md` remains the source of truth for exact quotes.
