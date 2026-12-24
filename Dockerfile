# syntax=docker/dockerfile:1
# Two images from one file; dependencies come from uv.lock, so every build installs the same
# versions.
#   API server (the default target): docker build -t vietquant .
#     docker run -p 8800:8800 -e VIETQUANT_SERVER_TOKENS=name:trader:<sha256> vietquant
#     The server refuses a non-loopback bind without tokens, so the container exits without them.
#   Telegram bot: docker build --target bot -t vietquant-bot .   (see docker-compose.bot.yml)
# Two distributions come from one source tree (docs/deployment.md#distributions).  The API server
# image runs the quant core (`vietquant`) alone: its routes import nothing from the agents stack.
# The bot image adds `vietquant-agents` (no third-party dependencies, about 3 MB), because the
# bot's /ask, /recipes, /recipe and /study commands run `vietquant ask|recipes|hft study --card`.

ARG PYTHON=3.11

# -- build: a virtual environment in /opt/venv with the locked dependencies ------------------
FROM ghcr.io/astral-sh/uv:0.11.3@sha256:90bbb3c16635e9627f49eec6539f956d70746c409209041800a0280b93152823 AS uv

FROM python:${PYTHON}-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
# compiled bytecode: imports start fast on a read-only root filesystem
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
COPY pyproject.toml uv.lock ./
# uv.lock covers the workspace member vietquant-agents, so its project file must be there
COPY packages/vietquant-agents/pyproject.toml ./packages/vietquant-agents/pyproject.toml

FROM build AS build-bot
# dependencies first, in their own layer: a code change does not reinstall them
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-install-workspace --extra live --extra agents
COPY README.md LICENSE NOTICE ./
COPY src ./src
COPY packages ./packages
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-editable --extra live --extra agents

FROM build AS build-server
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-install-project --extra live --extra data
COPY README.md LICENSE NOTICE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-editable --extra live --extra data

# -- runtime: no build tools, an unprivileged user, data in /data ----------------------------
FROM python:${PYTHON}-slim AS runtime
RUN groupadd --system --gid 10001 vietquant \
    && useradd --system --uid 10001 --gid vietquant --home-dir /data --no-create-home vietquant \
    && mkdir -p /data && chown vietquant:vietquant /data
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0
WORKDIR /data

# The bot reads its config from /config/bot.json (mount a directory there) and keeps its state,
# recordings and research jobs under the config's state_dir (put it in /data). It opens no port.
FROM runtime AS bot
# glibc keeps one malloc arena per thread; the bot's few threads otherwise grow the resident set.
# It also raises the size from which a block is mapped on its own once such a block is freed; the
# 64 KB buffers of the gzip recordings, made anew every few seconds, then leave holes in the heap.
ENV MALLOC_ARENA_MAX=2 \
    MALLOC_MMAP_THRESHOLD_=65536
COPY --from=build-bot /opt/venv /opt/venv
# example configs (their own mode, whatever the build machine's umask was)
RUN mkdir -p /app/examples/live /app/examples/bot
COPY --chmod=0644 examples/live/*.json /app/examples/live/
COPY --chmod=0644 examples/bot/telegram.json /app/examples/bot/
USER vietquant
VOLUME ["/data"]
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD ["vietquant", "bot", "health", "/config/bot.json"]
STOPSIGNAL SIGTERM
ENTRYPOINT ["vietquant", "bot", "telegram"]
CMD ["/config/bot.json"]

FROM runtime AS server
RUN mkdir -p /data/workspace /data/experiments /data/lake \
    && chown -R vietquant:vietquant /data
COPY --from=build-server /opt/venv /opt/venv
USER vietquant
VOLUME ["/data"]
EXPOSE 8800
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8800/health', timeout=3).status == 200 else 1)"]
ENTRYPOINT ["vietquant", "serve"]
CMD ["--host", "0.0.0.0", "--port", "8800", "--workspace", "/data/workspace", "--experiments-dir", "/data/experiments"]
