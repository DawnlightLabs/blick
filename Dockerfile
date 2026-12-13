# Remote Blick MCP server (streamable-http). Reads public http(s) H.264 video URLs.
#   docker build -t blick-mcp .
#   docker run --rm -p 8000:8000 blick-mcp      # MCP endpoint: http://localhost:8000/mcp
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf PORT=8000

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[mcp]" && useradd --create-home --uid 10001 blick
# Bake the 2.35 MB model into the image so containers start without a Hub download.
RUN python -c "from blick.model import download_model as d; d(); d(filename='blick_nano_v1.0.1_config.json')"

USER blick
EXPOSE 8000
CMD ["sh", "-c", "exec blick-mcp --transport streamable-http --host 0.0.0.0 --port ${PORT:-8000}"]
