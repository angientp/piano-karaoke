FROM python:3.11-slim

WORKDIR /app

# System deps: ffmpeg (required by yt-dlp + basic-pitch audio processing)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-lite.txt .
RUN pip install --no-cache-dir -r requirements-lite.txt

# Create samples directory (optional: copy Salamander piano samples here)
RUN mkdir -p frontend/samples

COPY . .

EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
