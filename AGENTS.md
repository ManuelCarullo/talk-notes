# AGENTS.md

CLI that turns a talk video into `slides/`, `talk.md` (transcript aligned to slides) and an optional LLM `report.md`. See `README.md` for usage.

- Python 3.12 via uv; run with `uv run talk-notes ...`. No test suite: verify changes with a real run on a short talk, using `--no-slides` or `--transcript youtube` to keep it fast.
- Layout: `cli.py` orchestrates and caches steps by output file; `download.py` (yt-dlp), `transcribe.py` (faster-whisper, CUDA lib preload), `slides.py` (frame sampling + phash), `crop.py` (`--crop auto`: vision model box snapped to image edges), `render.py` (`talk.md`), `report.py` (Claude Code / Ollama calls), `prompts/report.md` (default report instructions; change it by regenerating the reports of a few talks of different types and comparing).
- `av` is pinned below 16 because faster-whisper 1.2 passes an argument newer PyAV removed. Re-check this when bumping faster-whisper.
- `out/` holds generated talks and is gitignored.
- GPU path (`--extra gpu`, `--device cuda`) needs an NVIDIA host; it can't be tested on CPU-only machines.
