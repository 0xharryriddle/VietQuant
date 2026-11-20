# syntax=docker/dockerfile:1
# VietQuant API server image.  Build: docker build -t vietquant .
# Run:   docker run -p 8800:8800 -e VIETQUANT_SERVER_TOKENS=name:trader:<sha256> vietquant
# The server refuses a non-loopback bind without tokens, so the container exits without them.

FROM python:3.11-slim AS build
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
WORKDIR /src
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
RUN python -m venv /opt/venv && /opt/venv/bin/pip install ".[live,data]"

FROM python:3.11-slim AS runtime
RUN groupadd --system --gid 10001 vietquant \
    && useradd --system --uid 10001 --gid vietquant --home-dir /data --no-create-home vietquant \
    && mkdir -p /data/workspace /data/experiments /data/lake \
    && chown -R vietquant:vietquant /data
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0
WORKDIR /data
VOLUME ["/data"]
USER vietquant
EXPOSE 8800
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8800/health', timeout=3).status == 200 else 1)"]
ENTRYPOINT ["vietquant", "serve"]
CMD ["--host", "0.0.0.0", "--port", "8800", "--workspace", "/data/workspace", "--experiments-dir", "/data/experiments"]
