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
RUN uv sync --locked --no-dev --no-install-project --extra web --extra anthropic --extra pot
COPY README.md LICENSE ./
COPY talk_notes ./talk_notes
RUN uv sync --locked --no-dev --no-editable --extra web --extra anthropic --extra pot

# curl for the Claude Code installer below.
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

RUN useradd --uid 1000 --create-home talknotes && mkdir /data && chown talknotes /data
USER talknotes

# Claude Code for the `claude` backend: signs in with a Claude subscription through
# CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`). Updates come with new images only.
ARG CLAUDE_CODE_VERSION=stable
ENV PATH=/home/talknotes/.local/bin:$PATH
RUN curl -fsSL https://claude.ai/install.sh | bash -s "$CLAUDE_CODE_VERSION" && claude --version
# Only after the install: DISABLE_UPDATES also blocks the installer's own `claude install` step.
ENV DISABLE_UPDATES=1 DISABLE_AUTOUPDATER=1
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["talk-notes", "serve", "--host", "0.0.0.0", "--port", "8000"]
