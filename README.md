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
| `--model` | `large-v3-turbo` on CUDA, `small` on CPU | Any faster-whisper model, e.g. `medium`, `distil-large-v3` |
| `--language` | auto-detect | Setting it (`en`) avoids misdetection |
| `--transcript youtube` | off | Uses YouTube's own captions: seconds instead of minutes, but auto-captions have no punctuation |

As a reference point, an 18-minute talk took about 4.5 minutes end to end with `small` on a 4-core CPU.

#### Model comparison

Benchmarked on a 5-minute clip of a clear English talk, on a 4-core CPU with int8:

| Model | Transcribe time | Peak RAM | Result |
|---|---|---|---|
| `small` (CPU default) | 81 s | 1.9 GB | Good; drops some filler words |
| `medium` | 184 s | 3.7 GB | No better than `small` |
| `distil-large-v3` | 94 s | 2.9 GB | Mishears names ("Claude" as "clod") |
| `large-v3-turbo` (CUDA default) | 111 s | 2.7 GB | Marginally the best on names and jargon |
| `large-v3` | 573 s | 6.9 GB | Slowest, and made up about 70 words of text |
| NVIDIA Parakeet v3 (not supported here) | 35 s | 2.5 GB | Fastest, but dropped phrases |

`small`, `medium`, `distil-large-v3` and `large-v3-turbo` agreed on 98-99% of words. Use `--model large-v3-turbo` on CPU for accents, poor audio or non-English talks. The report step fixes most misheard terms using the slides.

### Slides

A frame is sampled every `--slide-interval` seconds and perceptually hashed. A new slide starts when the picture changes by more than `--slide-threshold` bits. The last frame of each stretch is saved, so incremental builds are captured complete.

- Too many near-duplicates (live coding, video clips): raise `--slide-threshold` or `--min-slide-duration`.
- Missed slides: lower `--slide-threshold`.
- Conference layouts (slides in a box, speaker camera, rotating banner) split every banner change into a new slide. `--crop auto`, the default, fixes this. The crop is used for detection and for the saved images.
  - `--crop auto` samples 8 frames and asks a vision model for the slide area. `--crop-backend` picks Claude Code (default) or Ollama (`--ollama-vision-model`). The model's rough box is then snapped to the real edges in the frames.
  - The model answers "no crop" when the slides fill the frame, including when a small speaker camera sits on top of them.
  - The result is cached in `crop/crop.json`. `crop/preview.jpg` shows the chosen box in red, so check it.
  - It was tested on four talks: two boxed conference layouts landed within 4 px of a hand-measured crop, and two full-frame talks correctly got no crop.
  - If the model call fails (no `claude` CLI, Ollama down), the full frame is used. `--crop none` skips the step.
  - To set the box by hand, pass `--crop w:h:x:y` (ffmpeg crop syntax, in source pixels), e.g. `--crop 1472:828:430:15` for AI Engineer 2026 recordings.
- To redo the slides only, delete `slides.json` (and `crop/` for a fresh auto crop) and re-run; the transcript is reused. Add `--keep-media` while experimenting so the video isn't downloaded again.
- If the speaker published the deck (Speaker Deck, a conference site), those slides will be sharper than video frames.

### Report

`report.md` starts with the talk's type (problem-solving story, argument, tutorial, catalogue, product demo or mixed) and how well the talk fits it, then follows that type's outline. Every point is labelled **Problem**, **Cause**, **Evidence**, **Solution**, **Recommendation**, **Opinion** or **Caveat**. Each problem sits next to its fix, and anything the model added is marked *(inferred)*. The report ends with the slides' code verbatim, a **For coding agents** section of When / Do / Why rules, and references. Talks that fit no type say so and link to this repo's issues.

- `--report claude` runs `claude -p` read-only in the output folder. It reads `talk.md` and every slide image, and the report it returns is saved as `report.md`. Use `--claude-model` to pick a model.
- `--report ollama` is fully local and runs in two passes. First a vision model (`--ollama-vision-model`, default `qwen2.5vl:7b`) transcribes each slide; the results are cached in `slides.json`. Then `--ollama-model` writes the report from the text. A 7B vision model needs roughly 8 GB of RAM/VRAM, and it is slow on CPU. Small local models follow the report format less reliably than Claude.
- `--prompt my-prompt.md` replaces the writing instructions (default: [`src/talk_notes/prompts/report.md`](src/talk_notes/prompts/report.md)). The tool still adds which files to read, so a custom prompt works with both backends. `{{ISSUES_URL}}` in a prompt is replaced with the `Issues` URL from `pyproject.toml`.

To rewrite an existing report with a new prompt, re-run the same command: the transcript and slides are reused.

## Using the output

Copy the talk folder (or just `report.md` plus `slides/`) into a repo's docs and point Claude Code at it, e.g. from `CLAUDE.md`: `See docs/talks/<name>/report.md for ...`. `talk.md` remains the source of truth for exact quotes.

## License

MIT, see [LICENSE](LICENSE). The license covers talk-notes itself, not what it produces: transcripts, slide images and reports are derived from the talks and remain subject to their copyright and the hosting site's terms. Only process talks you have the right to use, and do not publish the output unless you are allowed to.

