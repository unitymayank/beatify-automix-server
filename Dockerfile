# Beatify automix analysis server — stdlib HTTP + numpy + onnxruntime.
# No FastAPI/uvicorn: one Python process, threaded, analysis serialised
# by a semaphore in app.py (single-worker equivalent; each concurrent
# inference would multiply activation RAM and OOM 512 MB free tiers).
#
# Works on: Oracle Always Free (arm64 VM, build on the VM), Render free,
# Fly.io, HF Spaces (Docker Space creation now needs a paid plan).
# Build:  docker build -t automix-server .
#         docker build --build-arg SKIP_MODEL=1 -t automix-server .  # classical-only
# Run:    docker run -p 7860:7860 automix-server
# Port:   app binds 0.0.0.0:$PORT (default 7860). Render/Fly inject PORT
#         at runtime, which overrides the ENV default below; HF needs 7860.
FROM python:3.12-slim

# ffmpeg decodes uploaded audio; curl fetches the model at build time.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root user, UID 1000 (required by HF Spaces, good practice everywhere).
RUN useradd -m -u 1000 appuser
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# All runtime modules — analysis.py imports song_structure and
# automix_analysis; omitting either breaks the image at import time.
COPY --chown=appuser:appuser app.py analysis.py song_structure.py \
     automix_analysis.py fetch_model.sh ./

# Beat This! final0 baked into the image at build, SHA-256-verified by
# fetch_model.sh, never committed to git and never downloaded at
# container start (ephemeral hosts lose it on spin-down).
# MODEL_VARIANT=q8 (default, 23 MB int8) fits Render free 512 MB/0.1 CPU;
# fp32 (83 MB) is for Oracle/phone: --build-arg MODEL_VARIANT=fp32.
# SKIP_MODEL=1 builds a classical-only image.
ARG SKIP_MODEL=0
ARG MODEL_VARIANT=q8
ENV MODEL_VARIANT=$MODEL_VARIANT
RUN if [ "$SKIP_MODEL" != "1" ]; then MODEL_VARIANT=$MODEL_VARIANT sh fetch_model.sh; fi \
    && chown -R appuser:appuser /app

USER appuser
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=7860 \
    MAX_DURATION_S=600 \
    CACHE_DB=/tmp/cache.db
# CACHE_DB in /tmp: writable by appuser on every host; cache is
# disposable by design (recompute is free). On Oracle, point CACHE_DB
# at a persistent path to keep the cache across restarts.

EXPOSE 7860

# /health answers immediately (model loads lazily on first analysis),
# which Render's 5-second health probe requires.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.environ.get('PORT','7860')}/health\", timeout=4)"

CMD ["python", "app.py"]
