# 🎹 PianoKaraoke

> AI agent tạo sheet piano thật từ audio — upload MP3 hoặc paste link YouTube/Spotify, nhận jianpu + hợp âm + lời.

## 🎯 Vấn đề giải quyết

Nhiều người yêu âm nhạc và muốn chơi đàn piano theo bài hát yêu thích, nhưng:
- Sheet nhạc truyền thống quá phức tạp với người mới
- Sheet đơn giản rất khó tìm, đặc biệt với nhạc Việt
- AI tạo sheet từ tên bài thường **sai nốt** vì model không nhớ chính xác giai điệu

**PianoKaraoke v2** giải quyết tận gốc: dùng **Basic Pitch (Spotify)** để "nghe" audio và đọc ra nốt thật — AI chỉ format, không phát minh.

## 🚀 Tính năng

- **Upload MP3** hoặc **paste link YouTube / Spotify**
- **Basic Pitch** transcribe audio → nốt nhạc thật
- **Gemma** format nốt thật thành **jianpu (簡譜) + hợp âm** + ghép lời
- **3 chế độ xem:** Piano Sheet (abcjs) / Jianpu số / Karaoke lời
- **Play** sheet trực tiếp trên web (phím Space)
- Chọn tông và level người chơi

## 🛠️ Công nghệ

| Layer | Công nghệ |
|-------|-----------|
| Backend | Python, FastAPI, uvicorn |
| Audio download | **yt-dlp** (YouTube), Spotify oEmbed + yt-dlp search |
| Audio transcription | **Basic Pitch** (Spotify open source, giấy phép Apache 2.0) |
| Lyrics | lyrics.ovh API (free) → Genius API (fallback) |
| AI formatting | **GreenNode MaaS — google/gemma-4-31b-it** |
| Sheet rendering | **abcjs** (ABC notation → visual sheet + playback) |
| Deploy | Docker → GreenNode AgentBase |

## ⚠️ Khai báo theo rulebook

Dự án sử dụng các thư viện/model ngoài GreenNode MaaS:
- **Basic Pitch** (Spotify Research, Apache 2.0) — audio transcription
- **yt-dlp** (Unlicense) — YouTube audio download
- **lyricsgenius** (MIT) — Genius API client
- Chi phí API MaaS do team tự chịu

## ⚙️ Cài đặt local

```bash
# Cài system deps (cần ffmpeg)
# macOS: brew install ffmpeg
# Ubuntu: sudo apt install ffmpeg

# Clone repo
git clone https://github.com/angientp/PianoKaraoke.git
cd PianoKaraoke

# Tạo file .env
cp .env.example .env
# Điền GREENNODE_API_KEY vào .env
# Tùy chọn: điền GENIUS_API_KEY (free tại genius.com/api-clients)

# Cài Python deps
pip install -r requirements.txt

# Chạy
uvicorn main:app --reload
# Mở http://localhost:8000
```

## 🐳 Deploy với Docker

```bash
docker build -t pianokaraoke .
docker run -p 8000:8000 --env-file .env pianokaraoke
```

## 📋 Team

- **Team:** Rubycordial (Nhóm 5)
- **Track:** Agentic Assistant
- **Cuộc thi:** VNG Claw-a-thon 2026
