# The talk-notes web app (`talk-notes serve`), CPU only. Data, including the Whisper model
# cache, lives in the /data volume.
FROM python:3.12-slim-trixie

COPY --from=astral/uv:0.11 /uv /usr/local/bin/uv
# yt-dlp needs a JavaScript runtime for YouTube downloads.
COPY --from=denoland/deno:bin-2.9.8 /deno /usr/local/bin/deno

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    PATH=/app/.venv/bin:$PATH \
    HF_HOME=/data/cache/huggingface \
    TALK_NOTES_DATA=/data \
    TALK_NOTES_CONFIG=/data/config.toml

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --extra web --extra anthropic
COPY README.md LICENSE ./
COPY talk_notes ./talk_notes
RUN uv sync --locked --no-dev --no-editable --extra web --extra anthropic

RUN useradd --uid 1000 --create-home talknotes && mkdir /data && chown talknotes /data
USER talknotes
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["talk-notes", "serve", "--host", "0.0.0.0", "--port", "8000"]
