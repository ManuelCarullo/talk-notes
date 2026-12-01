# AGENTS.md

CLI that turns a talk video into `slides/`, `talk.md` (transcript aligned to slides) and an optional LLM `report.md`. See `README.md` for usage.

- Python 3.12 via uv; run with `uv run talk-notes ...`. Tests: `uv run pytest` (no network or LLM needed). Also verify changes with a real run on a short talk; `--no-slides`, `--transcript captions` or `--no-report` keep it fast.
- Layout: `cli.py` orchestrates and caches steps by output file; `source.py` (a talk's metadata, media, captions and links: `UrlSource` via yt-dlp or `LocalFileSource`, raising `SourceError`), `transcript.py` (Whisper or captions), `transcribe.py` (faster-whisper, CUDA lib preload), `slides.py` (frame sampling + phash), `crop.py` (`--crop auto`: vision model box snapped to image edges), `render.py` (`talk.md`), `report.py` (writes `report.md`), `llm/` (LLM backends: see below), `prompts/report.md` (default report instructions; change it by regenerating the reports of a few talks of different types and comparing).
- `av` is pinned below 16 because faster-whisper 1.2 passes an argument newer PyAV removed. Re-check this when bumping faster-whisper.
- `out/` holds generated talks and is gitignored.
- GPU path (`--extra gpu`, `--device cuda`) needs an NVIDIA host; it can't be tested on CPU-only machines.
- LLM backends live in `llm/`, one module per adapter, behind `ask(prompt, files) -> str` and `LLMError`. Callers pass absolute paths; the adapter decides how to deliver them. To add one (e.g. Codex): write `llm/<name>.py` with a class that has `name` and `ask`, raise `LLMError` for every failure, add one entry to `ADAPTERS` in `llm/__init__.py`, and add tests next to the existing ones in `tests/test_llm.py` (stub CLI on `PATH` or stub HTTP server). Crop and report tests use `FakeLLM`; source tests replace yt-dlp through `UrlSource`'s `ydl_factory`; `tests/test_cli.py` runs the whole pipeline on a generated video.
- Domain terms are defined in `GLOSSARY.md`; use them in code, docs and reviews.
