FROM python:3.11-slim

WORKDIR /app

# System deps: ffmpeg (required by yt-dlp + basic-pitch audio processing)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-lite.txt .
RUN pip install --no-cache-dir -r requirements-lite.txt

# Pre-download Demucs htdemucs model at build time (~80MB)
# so runtime doesn't need internet access and avoids first-request timeout
RUN python3 -c "from demucs.pretrained import get_model; get_model('htdemucs'); print('Demucs model ready')"

# Pre-download Basic Pitch model at build time
RUN python3 -c "from basic_pitch import ICASSP_2022_MODEL_PATH; print('Basic Pitch model ready:', ICASSP_2022_MODEL_PATH)"

# Create samples directory (optional: copy Salamander piano samples here)
RUN mkdir -p frontend/samples

COPY . .

EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
