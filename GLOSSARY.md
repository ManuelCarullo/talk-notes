# Glossary

Terms used in talk-notes' code, docs and reviews.

**Talk**: one recorded presentation, given as a video URL or a local video file.

**Source**: where a talk comes from: a URL that yt-dlp can download, or a local file. Provides the talk's metadata, audio, video and (for URLs) captions.

**Talk folder**: the output folder of one talk, `out/<title>-<id>/`. Holds `meta.json`, `transcript.json`, `slides.json`, `slides/`, `crop/preview.jpg`, `talk.md`, `report.md` and the manifest.

**Manifest**: `talk-notes.json` in a talk folder. Records each step's parameters (and the crop result), so a step is reused until its parameters change.

**Step**: one cached stage of the pipeline: transcript, crop, slides or report.

**Transcript**: the talk's speech as timed segments, from Whisper or the source's captions.

**Slide**: one stretch of the video showing the same picture, saved as one image with its start and end time. Includes screen shares and demos, not only slide decks.

**Crop**: the region of the video frame that shows the slides, as ffmpeg `w:h:x:y`. Found automatically by the LLM (`--crop auto`), given by hand, or none (full frame).

**Mask**: the part of the slide area that slide detection ignores, normally a speaker camera overlaid on the slides. Found together with the crop.

**Report**: `report.md`, written by the LLM from `talk.md` and the slide images, following `prompts/report.md`.

**Talk type**: the report's classification of a talk (problem-solving story, argument, tutorial, catalogue, product demo, mixed), which picks the report's outline.

**Label**: the tag that starts each point in a report: Problem, Cause, Evidence, Solution, Recommendation, Opinion or Caveat.

**LLM backend**: a way to ask an LLM a question about text and image files (`--llm`): Claude Code, Codex, the Claude API, any OpenAI-compatible API or Ollama.

**Provider**: an OpenAI-compatible API the `openai` backend or a named backend from `TALK_NOTES_OPENAI_PROVIDERS` calls: a base URL and the environment variable with its key. OpenRouter, a local Lemonade server or an Open WebUI are providers.

**Text-only model**: a model that can't read images. It writes the report from `talk.md` alone (`--no-report-images`) and can't find the crop.

**Job**: one talk submitted through the web app: its source, options and status (queued, running, done, failed). Its talk folder is `talks/<job id>/` in the data folder.

**Library**: the web app's data folder and the talks in it, shared by everyone who uses the app.

**Adapter**: the module in `llm/` that implements one LLM backend behind `ask(prompt, files)`. `FakeLLM` is the adapter for tests.
