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

With a model that reads only text, add `--no-report-images`: the report is then written from `talk.md` alone, without the slide images (and so without what only the slides show). `--crop auto` always needs a model that reads images; give it one with `--crop-llm`, or use `--crop none`.

If a talk's slides don't fit the model's context window, or leave too little of it for the answer (a local model limited to 32k tokens, say), the report is retried with the slides at 512 px, and then from the transcript alone; the log says which.

`--prompt my-prompt.md` replaces the default instructions ([`talk_notes/prompts/report.md`](https://github.com/ManuelCarullo/talk-notes/blob/main/talk_notes/prompts/report.md)); `{{ISSUES_URL}}` in it expands to this repo's issues page. `--no-report` skips the report.

### LLM backends

`--llm` picks the backend for `--crop auto` and the report; `--llm-model` overrides its model. `--crop-llm` and `--crop-llm-model` give `--crop auto` its own backend and model, for example a cheap vision model for the crop and a stronger one for the report:

```sh
talk-notes talk.mp4 --llm anthropic --crop-llm openai --crop-llm-model gpt-6-luna
```

Without them the crop uses `--llm`, and `--llm-model` too if the backend is the same. The transcript never uses the LLM: it comes from Whisper, or with `--transcript captions` from the site's captions.

- `claude` (default): runs the Claude Code CLI (`claude -p`) read-only in the output folder.
- `codex`: runs the Codex CLI (`codex exec`) in a read-only sandbox in the output folder, using your Codex login and default model.
- `anthropic`: calls the Claude API with an API key from `ANTHROPIC_API_KEY` (install `talk-notes[anthropic]`; model `claude-sonnet-5-5` at medium effort, slides sent at 1024 px; `--llm-model claude-opus-5-5` for Opus, at about twice the cost; the log shows each request's tokens and cost). Pay-per-use instead of a personal Claude login, so it suits a shared server.
- `openai`: calls any OpenAI-compatible Chat Completions API, so one backend covers OpenAI, OpenRouter, Gemini, Mistral and local servers such as vLLM. The model should read images (see `--no-report-images` below for one that doesn't); set it with `--llm-model` (there is no default). The base URL comes from `--openai-url`, else `OPENAI_BASE_URL`, else OpenAI's, and the key from `OPENAI_API_KEY`. Slides go at 1024 px, and the log shows each request's tokens (and its cost where the server reports it, as OpenRouter does). For example:

  ```sh
  OPENAI_API_KEY=sk-... talk-notes talk.mp4 --llm openai --llm-model gpt-6-luna
  OPENAI_API_KEY=sk-or-... talk-notes talk.mp4 --llm openai --openai-url https://openrouter.ai/api/v1 --llm-model google/gemini-3.5-flash-lite
  OPENAI_API_KEY=<Gemini key> talk-notes talk.mp4 --llm openai --openai-url https://generativelanguage.googleapis.com/v1beta/openai --llm-model gemini-3.5-flash-lite
  ```
- More OpenAI-compatible providers, side by side: list them in `TALK_NOTES_OPENAI_PROVIDERS` as comma-separated `name=base URL`, and each name becomes a backend of its own, with its key in `<NAME>_API_KEY` (sent only if set; `my-server` reads `MY_SERVER_API_KEY`). Names are lowercase letters, digits, `-` and `_`, and can't be a built-in backend's. For example a local [Lemonade](https://lemonade-server.ai) server, an [Open WebUI](https://openwebui.com) (its API is at `/api`, with a key from Settings > Account) and OpenRouter:

  ```sh
  export TALK_NOTES_OPENAI_PROVIDERS="lemonade=http://localhost:13305/v1,webui=https://webui.example/api,openrouter=https://openrouter.ai/api/v1"
  export WEBUI_API_KEY=sk-... OPENROUTER_API_KEY=sk-or-...
  talk-notes talk.mp4 --llm openrouter --llm-model google/gemini-3.5-flash-lite --crop-llm lemonade --crop-llm-model Qwen3-VL-8B-Instruct-GGUF
  ```
- `ollama`: uses a local Ollama server (`--ollama-url`, default `http://localhost:11434`; model `qwen3-vl:8b-instruct`). Start it with `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve` to fit more of the model on the GPU.

> [!WARNING]
> Small local models can get the crop wrong and put made-up claims, quotes and links in the report. Use `ollama` only with a GPU that can run models larger than 8 GB, and check its reports against `talk.md`.

## Web app

`talk-notes serve` runs a small web app for people who would rather not use a terminal: paste a link or upload a video, choose a transcript (Whisper, or the site's captions for links) and whether to write a report, then come back to read the report and transcript, browse the slides, read the log of how the talk was processed (kept after it finished or failed, also across tries), or download everything as a zip. **Download library** on the start page gets every finished talk in one zip: a folder each with its report, transcript, slides and log, and an `index.md` listing them (without the videos). A failed talk can be tried again as it was, or with other settings ("Try again with other settings" on its page); steps whose settings didn't change aren't redone. Talks are processed one at a time, each by the `talk-notes` command, and every talk is in one shared library.

```sh
uv tool install "talk-notes[web,anthropic]"
ANTHROPIC_API_KEY=... talk-notes serve --data ~/talk-notes-data   # http://127.0.0.1:8000
```

- `--data` (or `TALK_NOTES_DATA`) holds the talks, logs, pending uploads and a SQLite database.
- `--llm` (or `TALK_NOTES_WEB_LLM`, default `anthropic`) is the backend for the crop and reports; `none` turns both off and hides the report option.
- The form offers the models in dropdowns, one for the report and one for the crop, grouped by provider with their price per million input and output tokens where known. By default these are suggested models for the keys and providers set:
  - Claude Code models (`sonnet`, `opus`, `haiku`) with `CLAUDE_CODE_OAUTH_TOKEN`, a one-year token for your Claude subscription from `claude setup-token` (listed first, since they cost nothing extra; the container image includes Claude Code, and the token is for your own use, so don't use it on a server others submit talks to).
  - Claude API models with `ANTHROPIC_API_KEY`.
  - For each OpenAI-compatible provider (`openai` when `OPENAI_API_KEY` or `OPENAI_BASE_URL` is set, and every one in `TALK_NOTES_OPENAI_PROVIDERS`), by what its server is: on OpenAI, a few suggestions with list prices from `talk_notes/web/models.py`; on OpenRouter (with a key), a few suggestions with OpenRouter's prices, if it lists them as reading images; on Gemini, none (name them in `--models`); on any other server, such as Lemonade, Open WebUI, vLLM or LiteLLM, every chat model its `/models` lists, without a price.
- Model lists are read when the app starts and again every 10 minutes (every minute after a failure) when a page is shown, so models of a server that was asleep or down appear once it is back: reload the page.
- Where a server's model list says whether a model reads images (OpenRouter, Lemonade and Open WebUI do), a model that reads only text is marked *text only*: it writes reports from the transcript alone (`--no-report-images`) and isn't offered for the crop. If no offered model reads images, talks get no auto crop.
- `--models` (or `TALK_NOTES_WEB_MODELS`) replaces the suggestions with your own list, comma-separated as `backend:model`, where the backend can also be a provider's name. The first one is the default and replaces `--llm`. `openai` models go to `OPENAI_BASE_URL` with `OPENAI_API_KEY`, for example OpenRouter:

  ```sh
  TALK_NOTES_WEB_MODELS=anthropic:claude-sonnet-5-5,anthropic:claude-haiku-5-5,openai:google/gemini-3.5-flash-lite \
  OPENAI_BASE_URL=https://openrouter.ai/api/v1 OPENAI_API_KEY=sk-or-... ANTHROPIC_API_KEY=... talk-notes serve
  ```
- `--max-upload-mb` (or `TALK_NOTES_MAX_UPLOAD_MB`, default 4096) limits uploads. A reverse proxy in front needs a matching body size limit.
- Options for every talk, such as `whisper-model`, come from the usual `config.toml`.
- There is no login: run it on a trusted network, or behind a proxy that authenticates.
- For agents, the library is also plain markdown. `/llms.txt` lists every finished talk (in the [llms.txt](https://llmstxt.org) format) with its channel, date and a one-line summary, and links to `/talks/<id>.md`: YAML frontmatter (title, channel, upload date, duration, source, summary, and the URLs of the report and the full transcript), then the report, or the transcript if there is no report. See [Talks as a knowledge base for agents](#talks-as-a-knowledge-base-for-agents).

The container image `ghcr.io/manuelcarullo/talk-notes` runs the web app on port 8000 with its data, the Whisper model cache and an optional `config.toml` in the volume `/data`:

```sh
docker run -p 8000:8000 -v talk-notes:/data -e ANTHROPIC_API_KEY=... ghcr.io/manuelcarullo/talk-notes
```

### YouTube asks to sign in

YouTube answers some IPs, servers' above all, with "Sign in to confirm you're not a bot". A PO token often gets past that without an account: install the `pot` extra (`talk-notes[pot]`, already in the container image), which adds the [bgutil-ytdlp-pot-provider](https://github.com/Brainicism/bgutil-ytdlp-pot-provider) plugin for yt-dlp, run its token server, and point `TALK_NOTES_POT_URL` at it. With the variable set, yt-dlp also tries YouTube's `mweb` client, which uses the token, after its default clients, which don't; `mweb` may offer only a 360p video. Without the variable the plugin looks for the server at `http://127.0.0.1:4416`, and yt-dlp works as before if nothing answers there. With Docker Compose:

```yaml
services:
  talk-notes:
    image: ghcr.io/manuelcarullo/talk-notes
    ports: ["8000:8000"]
    volumes: ["talk-notes:/data"]
    environment:
      - TALK_NOTES_POT_URL=http://bgutil:4416
  bgutil:
    image: brainicism/bgutil-ytdlp-pot-provider
    init: true
volumes:
  talk-notes:
```

If YouTube still asks, the remaining fix is cookies from a signed-in browser (yt-dlp's `--cookies`), which talk-notes doesn't pass yet.

### Talks as a knowledge base for agents

`/llms.txt` starts with instructions for agents: how to find a talk, what the frontmatter fields mean, when to read the transcript, and to cite the talk's URL. So an agent needs only the address. Add this to a project's `AGENTS.md` or `CLAUDE.md` (or your global one), with your server's address:

```markdown
## Talk notes

Notes on recorded talks (reports and transcripts) are at http://talks.example.lan/llms.txt.
When a question touches what a talk said, start there, follow its instructions, and cite the talks you use.
```

The agent must be able to reach the server: a coding agent running on a machine in the same network (such as Claude Code, which fetches from its own machine) can; a hosted chat assistant or a cloud agent can't reach a server that is only on your LAN.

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
