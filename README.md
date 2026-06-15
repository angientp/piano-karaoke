# 🎹 PianoKaraoke

> AI agent tạo sheet piano từ audio thật — upload MP3 hoặc paste link TikTok/Spotify, nhận sheet nhạc với nốt, hợp âm và lời.

## 🎯 Vấn đề giải quyết

Bạn đang scroll TikTok, nghe một giai điệu hay và muốn tự chơi trên đàn piano — nhưng tìm sheet ở đâu? Các trang sheet nhạc truyền thống không có bài mới, và bài viral trên mạng xã hội thì càng hiếm hơn.

**PianoKaraoke** giải quyết đúng vấn đề này: upload bất kỳ audio nào → AI tạo sheet piano ngay lập tức, kể cả bài vừa ra hôm nay.

## 🚀 Tính năng

- **Upload MP3** hoặc **paste link TikTok / Spotify**
- **Demucs (Meta)** tách vocal ra khỏi nhạc nền
- **Basic Pitch (Spotify)** transcribe nốt thật từ vocal
- **librosa** detect tông (key) và tempo chính xác từ audio
- **VNG Gemma** format thành sheet với hợp âm + lời khớp từng nốt
- **Piano Sheet** visual (abcjs) và **Jianpu** số — 2 chế độ xem
- Play sheet trực tiếp trên web

## 🛠️ Công nghệ

| Layer | Công nghệ |
|-------|-----------|
| Backend | Python, FastAPI, uvicorn |
| Vocal separation | **Demucs** (Meta, MIT license) |
| Audio transcription | **Basic Pitch** (Spotify, Apache 2.0) |
| Audio analysis | **librosa** — tempo + key detection |
| Audio download | **yt-dlp** — TikTok, Spotify via search |
| Lyrics | lrclib.net → lyrics.ovh → Genius |
| AI formatting | **GreenNode MaaS — google/gemma-4-31b-it** |
| Sheet rendering | **abcjs** — ABC notation → visual sheet |
| Deploy | Docker → GreenNode AgentBase |

## ⚠️ Khai báo theo rulebook

Dự án sử dụng các thư viện/model ngoài GreenNode MaaS:
- **Demucs** (Meta Research, MIT) — vocal separation
- **Basic Pitch** (Spotify Research, Apache 2.0) — audio transcription
- **librosa** (ISC) — audio analysis
- **yt-dlp** (Unlicense) — audio download
- Chi phí API MaaS do team tự chịu

## ⚙️ Cài đặt local

```bash
# Cần ffmpeg
# macOS: brew install ffmpeg
# Ubuntu: sudo apt install ffmpeg

git clone https://github.com/angientp/piano-karaoke.git
cd piano-karaoke

cp .env.example .env
# Điền GREENNODE_API_KEY vào .env

pip install -r requirements-lite.txt
uvicorn main:app --reload
# Mở http://localhost:8000
```

## 🐳 Deploy với Docker

```bash
docker build --platform linux/amd64 -t pianokaraoke .
docker run -p 8080:8080 --env-file .env pianokaraoke
```

## 📋 Team

- **Track:** Agentic Assistant
- **Cuộc thi:** VNG Claw-a-thon 2026
