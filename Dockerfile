FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    FFMPEG_THREADS=2 \
    PORT=5001

# System dependencies:
# - ffmpeg / ffprobe for green-screen keying, frame streaming, and joining steps
# - GL/GLib/OpenMP libraries required by mediapipe and opencv-contrib-python
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libegl1 \
    libgl1 \
    libgles2 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn

COPY expressive_avatars ./expressive_avatars
COPY scripts ./scripts

RUN mkdir -p /app/outputs /app/.cache

EXPOSE 5001

# Single worker with threads preserves the in-process download/render lock in web.py,
# and a 300s timeout accommodates multi-step 1080p compositing.
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-5001} --workers 1 --threads 4 --timeout 300 'expressive_avatars.web:create_app()'"]
