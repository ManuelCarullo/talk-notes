# talk-notes

[![PyPI](https://img.shields.io/pypi/v/talk-notes)](https://pypi.org/project/talk-notes/)
[![Python](https://img.shields.io/pypi/pyversions/talk-notes)](https://pypi.org/project/talk-notes/)
[![CI](https://github.com/ManuelCarullo/talk-notes/actions/workflows/ci.yml/badge.svg)](https://github.com/ManuelCarullo/talk-notes/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/pypi/l/talk-notes)](https://github.com/ManuelCarullo/talk-notes/blob/main/LICENSE)

Turns a recorded tech talk into a knowledge-base entry:

- `slides/`: one image per slide, detected from the video.
- `talk.md`: the transcript grouped under each slide, with timestamp links back to the video.
- `report.md` (optional): a structured reference document written by an LLM from `talk.md` and the slides.

Download, transcription and slide detection run locally (yt-dlp, faster-whisper, ffmpeg). The slide crop and the report use an LLM: the Claude Code CLI (default), the Codex CLI or a local Ollama model, so the whole pipeline can run offline.

## Install

```sh
uv tool install talk-notes            # CPU only
uv tool install "talk-notes[gpu]"     # NVIDIA GPU (CUDA 12)
```

Or run it without installing: `uvx talk-notes ...`, or `uvx "talk-notes[gpu]" ...` for the GPU. `pip install talk-notes` works too. The GPU libraries are about 1.5 GB, downloaded once. GPU transcription is supported on Linux only; on macOS and Windows talk-notes runs on the CPU. YouTube downloads also need Node or Deno on `PATH`. ffmpeg is taken from `PATH`, or a bundled build is used.

## Usage

```sh
talk-notes "https://www.youtube.com/watch?v=VIDEO_ID"                         # report via Claude Code
talk-notes ~/Videos/talk.mp4 --device cuda --llm ollama                       # fully local
talk-notes "https://www.youtube.com/watch?v=VIDEO_ID" --no-report --crop none  # no LLM
```

The source is a local video or any URL yt-dlp supports. Output goes to `out/<title>-<id>/` in the current directory. Run `talk-notes --help` for all options.

Reruns reuse each step (transcript, crop, slides, report) until an option that affects it changes; changing `--slide-threshold`, for example, redoes the slides and the report but not the transcript. `--redo slides,report` or `--redo all` forces steps to run again.

### Configuration

To change the defaults, create `~/.config/talk-notes/config.toml` (under `$XDG_CONFIG_HOME` if set; `%APPDATA%\talk-notes\config.toml` on Windows, or the file named by `TALK_NOTES_CONFIG`). Keys are option names without the dashes; flags on the command line still win:

```toml
out = "~/talks"
llm = "codex"
whisper-model = "large-v3-turbo"
```

### Transcription

| Option | Default | Notes |
|---|---|---|
| `--device auto\|cpu\|cuda` | `auto` | `auto` uses CUDA when a GPU is visible |
| `--whisper-model` | `large-v3-turbo` on CUDA, `small` on CPU | Any faster-whisper model |
| `--language` | auto-detect | Setting it (e.g. `en`) avoids misdetection |
| `--transcript captions` | `whisper` | Uses the site's captions (URLs only): much faster, but auto-captions lack punctuation |

An 18-minute talk takes about 4.5 minutes end to end with `small` on a 4-core CPU. For accents, poor audio or non-English talks, use `--whisper-model large-v3-turbo` on CPU too.

### Slides

A frame is sampled every `--slide-interval` seconds and perceptually hashed; a new slide starts where the picture changes by more than `--slide-threshold` bits. Each slide is saved as its last frame, so incremental builds appear complete.

- Too many near-duplicates: raise `--min-slide-duration` (8–12 for live coding) or `--slide-threshold`.
- Missed slides: lower `--slide-threshold`.
- Add `--keep-media` while tuning, so the video isn't downloaded again.

`--crop auto` (default) asks the LLM for the slide area, so a speaker camera or conference banner doesn't trigger new slides. A camera overlaid on full-frame slides is masked during detection but kept in the images. Check `crop/preview.jpg` (crop in red, mask in blue). If it is wrong, pass the box by hand as `--crop w:h:x:y` (ffmpeg syntax, source pixels) or use `--crop none`. If the LLM call fails, the full frame is used.

### Report

`report.md` classifies the talk (problem-solving story, argument, tutorial, catalogue, product demo or mixed) and follows that type's outline. Each point is labelled **Problem**, **Cause**, **Evidence**, **Solution**, **Recommendation**, **Opinion** or **Caveat**, and anything the model added is marked *(inferred)*. It ends with the slides' code verbatim, **For coding agents** rules (When / Do / Why) and references.

`--prompt my-prompt.md` replaces the default instructions ([`talk_notes/prompts/report.md`](https://github.com/ManuelCarullo/talk-notes/blob/main/talk_notes/prompts/report.md)); `{{ISSUES_URL}}` in it expands to this repo's issues page. `--no-report` skips the report.

### LLM backends

`--llm` picks the backend for `--crop auto` and the report; `--llm-model` overrides its model.

- `claude` (default): runs the Claude Code CLI (`claude -p`) read-only in the output folder.
- `codex`: runs the Codex CLI (`codex exec`) in a read-only sandbox in the output folder, using your Codex login and default model.
- `ollama`: uses a local Ollama server (`--ollama-url`, default `http://localhost:11434`; model `qwen3-vl:8b-instruct`). Start it with `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve` to fit more of the model on the GPU.

> [!WARNING]
> Small local models can get the crop wrong and put made-up claims, quotes and links in the report. Use `ollama` only with a GPU that can run models larger than 8 GB, and check its reports against `talk.md`.

## Using the output

Copy the talk folder (or `report.md` and `slides/`) into a repo's docs and reference it from `CLAUDE.md` or `AGENTS.md`, e.g. `See docs/talks/<name>/report.md for ...`. For exact quotes, `talk.md` is the source of truth.

## Development

```sh
git clone https://github.com/ManuelCarullo/talk-notes && cd talk-notes
uv sync                       # add --extra gpu for CUDA
uv run talk-notes ...
uv run pytest && uv run ruff check talk_notes tests
```

## License

MIT, see [LICENSE](https://github.com/ManuelCarullo/talk-notes/blob/main/LICENSE). The license covers talk-notes, not its output: transcripts, slides and reports derive from the talks and remain subject to their copyright and the hosting site's terms. Process only talks you have the right to use, and publish the output only if you are allowed to.
