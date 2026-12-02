# talk-notes

Turns a recorded tech talk into a knowledge-base entry:

- `slides/`: one image per slide, detected from the video.
- `talk.md`: the transcript grouped under each slide, with timestamp links back to the video.
- `report.md` (optional): a structured reference document written by an LLM from `talk.md` and the slide images.

Download, transcription and slide detection run locally (yt-dlp, faster-whisper, ffmpeg). Finding the slide area and writing the report use an LLM: the Claude Code CLI (default) or a local Ollama model (`--llm ollama`), so the whole pipeline can run offline.

## Setup

Requires [uv](https://docs.astral.sh/uv/). ffmpeg is used from `PATH` if installed, otherwise a bundled static build is used. YouTube downloads need a JS runtime (Node or Deno) on `PATH`.

```sh
uv sync               # CPU only
uv sync --extra gpu   # NVIDIA GPU: adds the CUDA 12 cuBLAS/cuDNN wheels (needs an NVIDIA driver)
```

## Usage

```sh
uv run talk-notes "https://www.youtube.com/watch?v=VIDEO_ID"                    # slides, talk.md, report.md via Claude Code
uv run talk-notes ~/Videos/talk.mp4 --device cuda --llm ollama                  # local file, fully local
uv run talk-notes "https://www.youtube.com/watch?v=VIDEO_ID" --no-report --crop none  # no LLM at all
```

The source is a local video file or any URL yt-dlp supports. Timestamps in `talk.md` link into the video for YouTube; other sources get plain timestamps. Output goes to `out/<title>-<id>/`. Each step (transcript, crop, slides, report) is reused on the next run while the options that affect it are unchanged; `talk-notes.json` in the output folder records them. Changing an option redoes that step and the steps that depend on its result, e.g. a new `--slide-threshold` redoes the slides and the report but not the transcript. `--redo slides,report` (or `--redo all`) forces steps to run again.

### Transcription

| Option | Default | Notes |
|---|---|---|
| `--device auto\|cpu\|cuda` | `auto` | `auto` uses CUDA when a GPU is visible |
| `--whisper-model` | `large-v3-turbo` on CUDA, `small` on CPU | Any faster-whisper model, e.g. `medium`, `distil-large-v3` |
| `--language` | auto-detect | Setting it (`en`) avoids misdetection |
| `--transcript captions` | off | Uses the video site's own captions (URLs only): seconds instead of minutes, but auto-captions have no punctuation |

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

`small`, `medium`, `distil-large-v3` and `large-v3-turbo` agreed on 98-99% of words. Use `--whisper-model large-v3-turbo` on CPU for accents, poor audio or non-English talks. The report step fixes most misheard terms using the slides.

### Slides

A frame is sampled every `--slide-interval` seconds and perceptually hashed. A new slide starts where the frames after a point differ from the frames before it by more than `--slide-threshold` bits; a single odd frame (a flash, a camera cut) doesn't count. Slides last at least `--min-slide-duration` seconds. While the screen keeps changing (live coding, scrolling, an embedded video), a slide is taken at least every 20 seconds. Each slide's image is its last frame, so incremental builds are captured complete.

- Too many near-duplicates: raise `--min-slide-duration` (e.g. 8 or 12 for live coding, where every command is a large change), or `--slide-threshold` for small changes such as a cursor or an animated logo.
- Missed slides: lower `--slide-threshold`. A higher threshold never gives more slides.
- Conference layouts (slides in a box, speaker camera, rotating banner) split every banner change into a new slide. `--crop auto`, the default, fixes this. The crop is used for detection and for the saved images.
  - `--crop auto` samples 8 frames and asks a vision model for the slide area. It uses the `--llm` backend. The model's rough box is then snapped to the real edges in the frames.
  - The model answers "no crop" when the slides fill the frame, including when a small speaker camera sits on top of them. Such an overlaid camera is masked instead: slide detection ignores changes inside it (the speaker moving), while the saved slide images keep it.
  - The result is recorded in `talk-notes.json`. `crop/preview.jpg` shows the crop in red and the camera mask in blue, so check it. `--redo crop` asks again.
  - It was tested on four talks: two boxed conference layouts landed within 4 px of a hand-measured crop, and two full-frame talks correctly got no crop.
  - If the LLM call fails (no `claude` CLI, Ollama down), the full frame is used. `--crop none` skips the step.
  - To set the box by hand, pass `--crop w:h:x:y` (ffmpeg crop syntax, in source pixels), e.g. `--crop 1472:828:430:15` for AI Engineer 2026 recordings.
- Changing any slide option redoes only the slides (and the report). Add `--keep-media` while experimenting so the video isn't downloaded again.
- If the speaker published the deck (Speaker Deck, a conference site), those slides will be sharper than video frames.

### Report

`report.md` starts with the talk's type (problem-solving story, argument, tutorial, catalogue, product demo or mixed) and how well the talk fits it, then follows that type's outline. Every point is labelled **Problem**, **Cause**, **Evidence**, **Solution**, **Recommendation**, **Opinion** or **Caveat**. Each problem sits next to its fix, and anything the model added is marked *(inferred)*. The report ends with the slides' code verbatim, a **For coding agents** section of When / Do / Why rules, and references. Talks that fit no type say so and link to this repo's issues.

`--no-report` skips the report. `--prompt my-prompt.md` replaces the writing instructions (default: [`src/talk_notes/prompts/report.md`](src/talk_notes/prompts/report.md)). The tool still adds which files to read, so a custom prompt works with both backends. `{{ISSUES_URL}}` in a prompt is replaced with the `Issues` URL from `pyproject.toml`.

The report is rewritten automatically when `talk.md`, the slide images, the prompt or the LLM change; `--redo report` forces it.

### LLM backends

`--llm` picks the backend for `--crop auto` and the report; `--llm-model` overrides its default model.

- `claude` (default) runs the Claude Code CLI (`claude -p`) read-only in the output folder. It reads `talk.md` and every slide image itself.
- `ollama` talks to a local Ollama server (`--ollama-url`, default `http://localhost:11434`; model default `qwen3-vl:8b-instruct`). Images are sent at most 1024 px wide. With more than 8 images (the report), it first describes each slide image on its own, cached in `.llm-cache/` in the output folder, then writes the report from text.

> [!WARNING]
> The `ollama` backend is generally only recommended with a GPU that can run bigger, better models than an 8 GB card can. With small models the automatic crop can be wrong and the report can contain made-up claims, quotes and links. Otherwise use `claude`, and check any local report against `talk.md`.

What small models did in testing:

- `qwen3-vl:8b-instruct` on an RTX 3060 Ti (8 GB), 19-minute talk: the crop was within 64 px (the bottom edge snapped to a banner below the slides) and the report took about 20 minutes. It used headings instead of labelled list items. It got stuck repeating itself in some runs.
- `qwen3-vl:8b` (thinks by default) on the same card and talk, writing only the report with a 49k context: 33 minutes, with an invented statistic, altered quotes and no timestamp links.
- `qwen2.5vl:7b` on the same card: the crop failed (it answered in pixels instead of fractions) and the report run got stuck on one slide.
- `qwen2.5vl:3b` on a 4-core CPU: a 3-minute clip took 36 minutes, the crop outlined almost the whole frame, and the report was a slide-by-slide summary without the report format.

Start the server with `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve`. The smaller KV cache leaves more of the model on the GPU: on the RTX 3060 Ti, slide descriptions got about 25% faster and report writing about 35% faster, with the same output.

Check `crop/preview.jpg`; if the crop is wrong, pass `--crop` by hand. An answer that hits the length limit fails the run; run it again to retry.

## Using the output

Copy the talk folder (or just `report.md` plus `slides/`) into a repo's docs and point Claude Code at it, e.g. from `CLAUDE.md`: `See docs/talks/<name>/report.md for ...`. `talk.md` remains the source of truth for exact quotes.

## License

MIT, see [LICENSE](LICENSE). The license covers talk-notes itself, not what it produces: transcripts, slide images and reports are derived from the talks and remain subject to their copyright and the hosting site's terms. Only process talks you have the right to use, and do not publish the output unless you are allowed to.

