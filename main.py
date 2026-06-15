"""
PianoKaraoke Agent — Backend v2
Audio-first: Basic Pitch transcribes REAL notes from audio.
Gemma formats (không phát minh) nốt thật thành jianpu sheet + chord + lyrics.
Fallback: nếu YouTube bị bot-detection → oEmbed lấy tên bài → Gemma tạo từ tên.
"""
import os
import re
import json
import logging
import tempfile
import subprocess
from typing import Optional

from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from dotenv import load_dotenv
import httpx

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BotDetectionError(RuntimeError):
    """YouTube từ chối vì bot detection — cần fallback Gemma-only"""
    pass

app = FastAPI(title="PianoKaraoke v2", description="AI agent tạo piano sheet từ audio thật")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="frontend"), name="static")

client = OpenAI(
    api_key=os.getenv("GREENNODE_API_KEY"),
    base_url=os.getenv("GREENNODE_BASE_URL", "https://maas-llm-aiplatform-hcm.api.vngcloud.vn/v1"),
)
MODEL = os.getenv("MODEL_NAME", "google/gemma-4-31b-it")
GENIUS_KEY = os.getenv("GENIUS_API_KEY", "")

# ─── System prompt mới: Gemma FORMAT nốt thật, KHÔNG phát minh ────────────────
SYSTEM_PROMPT = """Bạn là PianoKaraoke — chuyên gia piano. Bạn nhận được giai điệu chính (melody line) từ audio transcription (Basic Pitch AI) và lời bài hát.

NHIỆM VỤ: Tạo sheet piano ĐẸP, DỄ CHƠI, và NHẬN RA ĐƯỢC giai điệu bài này.

QUY TẮC QUAN TRỌNG:
- Basic Pitch cung cấp melody line (nốt cao nhất từ audio) — dùng để xác định KEY, TEMPO, và contour giai điệu.
- Kết hợp kiến thức âm nhạc của bạn về bài này để tạo nốt ĐÚNG và DỄ CHƠI hơn.
- Ưu tiên: người chơi piano phải NHẬN RA được bài hát từ sheet.
- Nếu bài nổi tiếng (ví dụ "Em - Jack", "Chúng ta của hiện tại" etc): sử dụng giai điệu thật của bài đó.
- Giữ đơn giản (level beginner = chủ yếu quarter + half notes, range 1-2 octave).

FORMAT OUTPUT (dùng đúng format này, KHÔNG thay đổi):

===ABC===
[ABC notation string ở đây — đầy đủ, playable bởi abcjs]
===END_ABC===

===JIANPU===
## 🎵 [Tên bài] — [Ca sĩ]
**Tông:** [key] | **Nhịp:** [meter] | **Level:** [level]

### Giai điệu (簡譜)
[Mỗi câu nhạc trên 1 dòng: hợp âm + số jianpu + lời phía dưới]
Ví dụ:
[C]  [G]    [Am]   [F]
|1 2 3 -|5 5 3 2|6 - - -|4 4 3 2|
 Mình  ơi   anh   yêu    em      nhiều

### Hợp âm tay trái
| Hợp âm | Nốt bấm | Khi nào |
|--------|---------|---------|
| C      | Đô-Mi-Sol | Câu 1, 3 |
| ...    | ...     | ...     |

### Mẹo chơi
- [2-3 mẹo cụ thể cho bài này]
===END_JIANPU===

HƯỚNG DẪN ABC NOTATION — RẤT QUAN TRỌNG:
- Dùng cú pháp abcjs 6.x chuẩn
- Header bắt buộc: X:, T:, M:4/4, L:1/8, Q:1/4=tempo, K:key
- KHÔNG dùng V: (voice) — chỉ 1 dòng giai điệu duy nhất
- Chord symbols: "Am" đặt TRỰC TIẾP trước nốt đầu measure: "Am"A2B2c2d2|
- w: lyrics: MỖI ÂM TIẾT = 1 nốt, cách nhau bằng SPACE. KHÔNG viết cả câu.
  Ví dụ 4 nốt "C"C2D2E2F2| → w: Toàn lý do ơi
  Dùng * để skip nốt không có lời (rest z hoặc nốt nối)
  Dùng ~ để nối 2 nốt cho 1 âm tiết (melisma): w: Toàn~lý do ơi
- w: line phải ngay sau dòng nhạc tương ứng, KHÔNG cách dòng
- Ví dụ chuẩn:
X:1
T:Ví dụ
M:4/4
L:1/8
Q:1/4=80
K:Am
"Am"A2c2e2d2|"F"c2A2F2E2|"G"G2B2d2c2|"Am"A4z4|
w: Toàn lý do ở đâu đâu * * *
"Am"A2c2e2d2|"F"c2A2F2E2|"G"G2B2d2c2|"Am"A4z4|
w: Như con nít đôi co nhau * * *
"""


SYSTEM_PROMPT_TITLE_ONLY = """Bạn là PianoKaraoke — chuyên gia piano. Khi không có audio, bạn tạo sheet piano đơn giản từ tên bài hát dựa trên kiến thức âm nhạc của bạn.

QUY TẮC:
- Tạo giai điệu đơn giản, dễ chơi, phù hợp level người dùng.
- Ưu tiên đúng cảm xúc bài hát. Nếu không chắc nốt chính xác, chọn nốt hợp lý trong tông đó.
- Luôn ghi chú "(Generated from title — not transcribed from audio)" trong sheet.

FORMAT OUTPUT (dùng đúng format này, KHÔNG thay đổi):

===ABC===
[ABC notation string ở đây — đầy đủ, playable bởi abcjs]
===END_ABC===

===JIANPU===
## 🎵 [Tên bài] — [Ca sĩ]
**Tông:** [key] | **Nhịp:** [meter] | **Level:** [level]
> ⚠️ Sheet được tạo từ tên bài (không có audio). Nốt có thể không chính xác 100%.

### Giai điệu (簡譜)
[Mỗi câu nhạc trên 1 dòng: hợp âm + số jianpu + lời phía dưới]

### Hợp âm tay trái
| Hợp âm | Nốt bấm | Khi nào |
|--------|---------|---------|
| ...    | ...     | ...     |

### Mẹo chơi
- [2-3 mẹo cụ thể]
===END_JIANPU===

HƯỚNG DẪN ABC NOTATION:
- Dùng cú pháp abcjs chuẩn
- Thêm chord symbols: "C" trước nốt
- Thêm lyrics bằng w: field
"""


# ─── Helper: download audio từ YouTube/Spotify ────────────────────────────────

# Invidious — open YouTube frontends, không bị bot detection
INVIDIOUS_INSTANCES = [
    "inv.nadeko.net",
    "invidious.privacyredirect.com",
    "yt.cdaut.de",
    "invidious.fdn.fr",
    "iv.melmac.space",
]


def extract_video_id(url: str) -> str:
    """Lấy video ID từ YouTube URL"""
    if "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?")[0].strip()
    if "v=" in url:
        return url.split("v=")[1].split("&")[0].strip()
    return ""


async def download_via_invidious(url: str, output_dir: str) -> tuple[str, str, str]:
    """Tải audio qua Invidious API — bypass YouTube bot detection, vẫn có audio thật."""
    video_id = extract_video_id(url)
    if not video_id:
        raise RuntimeError("Không lấy được video ID từ URL")

    for instance in INVIDIOUS_INSTANCES:
        try:
            api_url = f"https://{instance}/api/v1/videos/{video_id}?fields=adaptiveFormats,title,author"
            logger.info(f"Trying Invidious: {instance}")
            async with httpx.AsyncClient(timeout=15, follow_redirects=True) as c:
                resp = await c.get(api_url)
            if resp.status_code != 200:
                logger.warning(f"Invidious {instance} returned {resp.status_code}")
                continue

            data = resp.json()
            title = data.get("title", "")
            artist = data.get("author", "")

            # Chọn audio-only stream bitrate cao nhất
            formats = data.get("adaptiveFormats", [])
            audio_formats = [f for f in formats if "audio" in f.get("type", "")]
            if not audio_formats:
                logger.warning(f"Invidious {instance}: no audio formats")
                continue
            audio_formats.sort(key=lambda x: int(x.get("bitrate", 0)), reverse=True)
            audio_url = audio_formats[0].get("url", "")
            if not audio_url:
                continue

            # Download audio stream
            raw_path = os.path.join(output_dir, "invidious_audio.webm")
            mp3_path = os.path.join(output_dir, "audio.mp3")
            logger.info(f"Downloading audio from Invidious {instance}...")
            async with httpx.AsyncClient(timeout=120, follow_redirects=True) as c:
                audio_resp = await c.get(audio_url)
                audio_resp.raise_for_status()
                with open(raw_path, "wb") as f:
                    f.write(audio_resp.content)

            # Convert to MP3 with ffmpeg
            conv = subprocess.run(
                ["ffmpeg", "-y", "-i", raw_path, "-q:a", "5", mp3_path],
                capture_output=True, timeout=60
            )
            if conv.returncode == 0 and os.path.exists(mp3_path):
                logger.info(f"Invidious success: {title} ({instance})")
                return mp3_path, title, artist
            else:
                logger.warning(f"ffmpeg convert failed: {conv.stderr[:200]}")

        except Exception as e:
            logger.warning(f"Invidious {instance} error: {e}")
            continue

    raise RuntimeError("Tất cả Invidious instances đều fail — YouTube bị hạn chế từ server này")


def detect_url_type(url: str) -> str:
    """Trả về 'youtube', 'tiktok', 'spotify', hoặc 'unknown'"""
    if "youtube.com" in url or "youtu.be" in url:
        return "youtube"
    if "tiktok.com" in url or "vm.tiktok.com" in url:
        return "tiktok"
    if "spotify.com" in url:
        return "spotify"
    return "unknown"


def download_youtube(url: str, output_dir: str) -> tuple[str, str, str]:
    """Download audio từ YouTube. Returns (audio_path, title, artist)"""
    output_template = os.path.join(output_dir, "%(title)s.%(ext)s")
    cmd = [
        "yt-dlp",
        "-x", "--audio-format", "mp3", "--audio-quality", "5",
        "--no-playlist",
        "--extractor-args", "youtube:player_client=android,web",
        "--print", "%(title)s|||%(uploader)s",
        "-o", output_template,
        url
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        stderr = result.stderr[:600]
        # Detect YouTube bot/sign-in block
        bot_keywords = ["Sign in to confirm", "not a bot", "bot", "cookies", "age-restricted", "login required"]
        if any(kw.lower() in stderr.lower() for kw in bot_keywords):
            raise BotDetectionError(f"YouTube bot detection: {stderr[:200]}")
        raise RuntimeError(f"yt-dlp failed: {stderr}")

    # Extract title/artist from stdout
    title, artist = "", ""
    for line in result.stdout.strip().split("\n"):
        if "|||" in line:
            parts = line.split("|||")
            title = parts[0].strip()
            artist = parts[1].strip() if len(parts) > 1 else ""
            break

    # Find downloaded file
    for f in os.listdir(output_dir):
        if f.endswith(".mp3"):
            return os.path.join(output_dir, f), title, artist
    raise RuntimeError("MP3 file not found after yt-dlp download")


def get_spotify_track_info(spotify_url: str) -> tuple[str, str]:
    """Lấy title + artist từ Spotify oEmbed (không cần auth)"""
    try:
        resp = httpx.get(
            f"https://open.spotify.com/oembed?url={spotify_url}",
            timeout=10, follow_redirects=True
        )
        if resp.status_code == 200:
            data = resp.json()
            title = data.get("title", "")
            # title thường là "Track Name by Artist"
            if " by " in title.lower():
                parts = title.split(" by ", 1)
                return parts[0].strip(), parts[1].strip()
            return title, ""
    except Exception as e:
        logger.warning(f"Spotify oEmbed failed: {e}")
    return "", ""


def download_spotify(spotify_url: str, output_dir: str) -> tuple[str, str, str]:
    """Spotify → lấy metadata → search YouTube → download"""
    title, artist = get_spotify_track_info(spotify_url)
    if not title:
        raise RuntimeError("Không lấy được thông tin từ Spotify URL")

    # Search YouTube bằng title + artist
    search_query = f"{title} {artist} audio"
    yt_search_url = f"ytsearch1:{search_query}"
    audio_path, _, _ = download_youtube(yt_search_url, output_dir)
    return audio_path, title, artist


# ─── Helper: trim audio trước khi xử lý ──────────────────────────────────────

def trim_audio(audio_path: str, output_dir: str, duration: int = 60) -> str:
    """Cắt audio còn N giây đầu để Demucs + Basic Pitch chạy nhanh hơn."""
    trimmed = os.path.join(output_dir, "trimmed.mp3")
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", audio_path, "-t", str(duration), "-q:a", "4", trimmed],
        capture_output=True, timeout=30
    )
    if r.returncode == 0 and os.path.exists(trimmed):
        logger.info(f"Trimmed audio to {duration}s: {trimmed}")
        return trimmed
    logger.warning("Audio trim failed — using original")
    return audio_path


# ─── Helper: Demucs vocal separation ─────────────────────────────────────────

def separate_vocals(audio_path: str, output_dir: str) -> str:
    """Dùng Demucs (Meta) để tách vocal track. Returns path to vocal MP3."""
    try:
        logger.info(f"Running Demucs vocal separation on: {audio_path}")
        result = subprocess.run(
            ["python3", "-m", "demucs", "--two-stems=vocals",
             "-o", output_dir, audio_path],
            capture_output=True, text=True, timeout=300
        )
        if result.returncode != 0:
            raise RuntimeError(f"Demucs failed: {result.stderr[:300]}")

        # Demucs output: {output_dir}/htdemucs/{filename}/vocals.wav
        base = os.path.splitext(os.path.basename(audio_path))[0]
        vocal_wav = os.path.join(output_dir, "htdemucs", base, "vocals.wav")
        if not os.path.exists(vocal_wav):
            # Try finding it
            for root, dirs, files in os.walk(output_dir):
                for f in files:
                    if f == "vocals.wav":
                        vocal_wav = os.path.join(root, f)
                        break

        if not os.path.exists(vocal_wav):
            raise RuntimeError("vocals.wav not found after Demucs")

        # Convert to MP3
        vocal_mp3 = os.path.join(output_dir, "vocals.mp3")
        subprocess.run(
            ["ffmpeg", "-y", "-i", vocal_wav, "-q:a", "4", vocal_mp3],
            capture_output=True, timeout=60
        )
        logger.info(f"Demucs vocal separation done: {vocal_mp3}")
        return vocal_mp3

    except FileNotFoundError:
        raise RuntimeError("demucs chưa được cài. Pip install demucs.")


# ─── Helper: Basic Pitch transcription ───────────────────────────────────────

def transcribe_audio(audio_path: str, max_seconds: int = 90) -> list[dict]:
    """Tách vocal bằng Demucs, rồi chạy Basic Pitch trên vocal track."""
    try:
        from basic_pitch.inference import predict
        from basic_pitch import ICASSP_2022_MODEL_PATH
        import pretty_midi

        # Step 1: Trim audio + vocal separation
        tmpdir = os.path.dirname(audio_path)
        audio_to_process = trim_audio(audio_path, tmpdir, duration=60)
        try:
            vocal_path = separate_vocals(audio_to_process, tmpdir)
            transcribe_path = vocal_path
            logger.info("Using Demucs vocal track for transcription")
        except Exception as e:
            logger.warning(f"Demucs failed, falling back to trimmed audio: {e}")
            transcribe_path = audio_to_process

        # Step 2: Basic Pitch on vocal (or original if Demucs failed)
        logger.info(f"Running Basic Pitch on: {transcribe_path}")
        _, midi_data, _ = predict(transcribe_path, ICASSP_2022_MODEL_PATH)

        notes = []
        for instrument in midi_data.instruments:
            for note in instrument.notes:
                if note.start > max_seconds:
                    continue
                notes.append({
                    "note": pretty_midi.note_number_to_name(note.pitch),
                    "midi": note.pitch,
                    "start": round(note.start, 2),
                    "duration": round(note.end - note.start, 2),
                    "velocity": note.velocity,
                })

        notes.sort(key=lambda x: x["start"])
        logger.info(f"Transcribed {len(notes)} notes from vocal track")
        return notes[:300]

    except ImportError:
        logger.error("basic-pitch not installed!")
        raise RuntimeError("basic-pitch chưa được cài. Chạy: pip install basic-pitch")


def analyze_audio_metadata(audio_path: str) -> dict:
    """Detect tempo + key từ audio thật bằng librosa."""
    try:
        import librosa
        import numpy as np
        y, sr = librosa.load(audio_path, duration=60)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = round(float(tempo), 1)
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
        key_names = ['C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B']
        dominant_idx = int(np.argmax(chroma))
        key = key_names[dominant_idx]
        # Detect minor vs major (simplified: minor if relative minor is stronger)
        minor_idx = (dominant_idx - 3) % 12
        is_minor = chroma[minor_idx] > chroma[dominant_idx] * 0.9
        key_full = f"{key}m" if is_minor else key
        logger.info(f"Audio analysis: BPM={bpm}, Key={key_full}")
        return {"bpm": bpm, "key": key_full}
    except Exception as e:
        logger.warning(f"Audio metadata analysis failed: {e}")
        return {"bpm": None, "key": None}


def notes_to_summary(notes: list[dict]) -> str:
    """Lọc melody line (nốt cao nhất mỗi beat) từ Basic Pitch output.
    Pop music: melody thường là nốt cao nhất. Loại bỏ bass/harmony noise."""
    if not notes:
        return "(không có nốt)"

    # Quantize theo 0.5s beat, chỉ giữ nốt cao nhất mỗi beat
    beats: dict[float, dict] = {}
    for n in notes:
        beat = int(n["start"] * 4) / 4  # quantize to 0.25s (quicker resolution)
        if beat not in beats or n["midi"] > beats[beat]["midi"]:
            beats[beat] = n

    lines = []
    for beat in sorted(beats.keys()):
        n = beats[beat]
        lines.append(f"t={beat:.2f}: {n['note']} dur={n['duration']:.2f}s vel={n['velocity']}")

    return "\n".join(lines[:120])  # Max 120 nốt melody


# ─── Helper: Lyrics ──────────────────────────────────────────────────────────

async def get_lyrics_lrclib(title: str, artist: str) -> str:
    """lrclib.net — free, có nhạc Việt, không cần API key"""
    if not title:
        return ""
    try:
        params = {"track_name": title}
        if artist:
            params["artist_name"] = artist
        async with httpx.AsyncClient(timeout=10) as c:
            resp = await c.get("https://lrclib.net/api/search", params=params)
        if resp.status_code == 200:
            results = resp.json()
            if results:
                lyrics = results[0].get("plainLyrics", "") or results[0].get("syncedLyrics", "")
                if lyrics:
                    lines = [l for l in lyrics.split("\n") if l.strip()]
                    return "\n".join(lines[:50])
    except Exception as e:
        logger.warning(f"lrclib failed: {e}")
    return ""


async def get_lyrics_ovh(title: str, artist: str) -> str:
    """Dùng lyrics.ovh — free, không cần API key"""
    if not title:
        return ""
    try:
        url = f"https://api.lyrics.ovh/v1/{artist or 'unknown'}/{title}"
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(url, follow_redirects=True)
        if resp.status_code == 200:
            lyrics = resp.json().get("lyrics", "")
            # Trim first 50 lines (verse + chorus) to avoid token overflow
            lines = [l for l in lyrics.split("\n") if l.strip()]
            return "\n".join(lines[:50])
    except Exception as e:
        logger.warning(f"lyrics.ovh failed: {e}")
    return ""


async def get_lyrics_genius(title: str, artist: str) -> str:
    """Dùng Genius API nếu có key"""
    if not GENIUS_KEY or not title:
        return ""
    try:
        headers = {"Authorization": f"Bearer {GENIUS_KEY}"}
        search_url = f"https://api.genius.com/search?q={title} {artist}"
        async with httpx.AsyncClient(timeout=10, headers=headers) as c:
            resp = await c.get(search_url)
        if resp.status_code == 200:
            hits = resp.json().get("response", {}).get("hits", [])
            if hits:
                return hits[0].get("result", {}).get("full_title", "") + "\n(Lyrics từ Genius)"
    except Exception as e:
        logger.warning(f"Genius API failed: {e}")
    return ""


async def get_lyrics(title: str, artist: str) -> str:
    """Try lrclib → lyrics.ovh → Genius → empty"""
    lyrics = await get_lyrics_lrclib(title, artist)
    if not lyrics:
        lyrics = await get_lyrics_ovh(title, artist)
    if not lyrics and GENIUS_KEY:
        lyrics = await get_lyrics_genius(title, artist)
    if not lyrics:
        logger.info(f"No lyrics found for: {title} - {artist}")
    return lyrics


# ─── Helper: Format với Gemma ────────────────────────────────────────────────

def format_with_ai(notes_summary: str, lyrics: str, title: str, artist: str,
                   key: str = "auto", level: str = "beginner",
                   detected_bpm: float = None, detected_key: str = None) -> dict:
    """Gửi nốt thật + lyrics + tempo/key đã detect cho Gemma để format thành sheet"""
    tempo_line = f"Tempo thật (từ audio): {detected_bpm:.0f} BPM" if detected_bpm else ""
    key_line = f"Tông thật (từ audio): {detected_key}" if detected_key else ""
    key_prompt = detected_key or (key if key != 'auto' else 'tự chọn tông dễ nhất')

    user_msg = f"""Tên bài: {title or 'Unknown'}
Ca sĩ: {artist or 'Unknown'}
Tông: {key_prompt}
Level: {level}
{tempo_line}
{key_line}

=== NỐT NHẠC THẬT (melody từ vocal track — Basic Pitch + Demucs) ===
{notes_summary}

=== LỜI BÀI HÁT ===
{lyrics if lyrics else '(không tìm được lời — bỏ trống phần lyrics)'}

Hãy tạo ABC notation và jianpu sheet theo format đã quy định. Dùng đúng tempo và tông từ audio ở trên."""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
        max_tokens=4000,
    )
    raw = response.choices[0].message.content

    # Parse ABC notation
    abc_match = re.search(r"===ABC===\n(.*?)===END_ABC===", raw, re.DOTALL)
    jianpu_match = re.search(r"===JIANPU===\n(.*?)===END_JIANPU===", raw, re.DOTALL)

    return {
        "abc": abc_match.group(1).strip() if abc_match else "",
        "jianpu": jianpu_match.group(1).strip() if jianpu_match else raw,
        "raw": raw,
    }


# ─── Helper: YouTube oEmbed (không cần download, không bị block) ─────────────

async def get_youtube_title_oembed(url: str) -> tuple[str, str]:
    """Dùng YouTube oEmbed API để lấy title + author mà không download audio.
    Endpoint này public, không cần auth, không bị bot detection."""
    try:
        oembed_url = f"https://www.youtube.com/oembed?url={url}&format=json"
        async with httpx.AsyncClient(timeout=10, follow_redirects=True) as c:
            resp = await c.get(oembed_url)
        if resp.status_code == 200:
            data = resp.json()
            title = data.get("title", "")
            author = data.get("author_name", "")
            logger.info(f"oEmbed: title={title!r} author={author!r}")
            return title, author
    except Exception as e:
        logger.warning(f"YouTube oEmbed failed: {e}")
    return "", ""


def format_with_ai_title_only(title: str, artist: str, lyrics: str,
                               key: str = "auto", level: str = "beginner") -> dict:
    """Gemma tạo sheet từ tên bài (không có audio). Dùng khi YouTube bị block."""
    user_msg = f"""Tên bài: {title or 'Unknown'}
Ca sĩ: {artist or 'Unknown'}
Tông mong muốn: {key if key != 'auto' else 'tự chọn tông dễ nhất'}
Level: {level}

=== LỜI BÀI HÁT ===
{lyrics if lyrics else '(không tìm được lời — bỏ trống)'}

Không có audio để transcribe. Hãy tạo sheet piano đơn giản từ kiến thức của bạn về bài này.
Tạo ABC notation và jianpu sheet theo format đã quy định."""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_TITLE_ONLY},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.4,
        max_tokens=4000,
    )
    raw = response.choices[0].message.content

    abc_match = re.search(r"===ABC===\n(.*?)===END_ABC===", raw, re.DOTALL)
    jianpu_match = re.search(r"===JIANPU===\n(.*?)===END_JIANPU===", raw, re.DOTALL)

    return {
        "abc": abc_match.group(1).strip() if abc_match else "",
        "jianpu": jianpu_match.group(1).strip() if jianpu_match else raw,
        "raw": raw,
        "title_only_mode": True,
    }


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/health")
async def health():
    return {"status": "ok", "agent": "PianoKaraoke", "version": "2.0"}


@app.get("/debug")
async def debug():
    """Debug endpoint — kiểm tra môi trường và dependencies"""
    info = {"version": "2.0"}

    # basic-pitch
    try:
        from basic_pitch import ICASSP_2022_MODEL_PATH
        info["basic_pitch"] = f"✅ model={ICASSP_2022_MODEL_PATH}"
    except Exception as e:
        info["basic_pitch"] = f"❌ {e}"

    # demucs
    try:
        import demucs
        info["demucs_pkg"] = f"✅ {demucs.__version__}"
    except Exception as e:
        info["demucs_pkg"] = f"❌ {e}"

    # demucs model loaded
    try:
        from demucs.pretrained import get_model
        get_model('htdemucs')
        info["demucs_model"] = "✅ htdemucs loaded"
    except Exception as e:
        info["demucs_model"] = f"❌ {e}"

    # librosa
    try:
        import librosa
        info["librosa"] = f"✅ {librosa.__version__}"
    except Exception as e:
        info["librosa"] = f"❌ {e}"

    # ffmpeg
    r = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
    info["ffmpeg"] = "✅" if r.returncode == 0 else f"❌ {r.stderr[:100]}"

    # yt-dlp
    r = subprocess.run(["yt-dlp", "--version"], capture_output=True, text=True)
    info["yt_dlp"] = f"✅ {r.stdout.strip()}" if r.returncode == 0 else f"❌ {r.stderr[:100]}"

    # env vars
    info["api_key_set"] = "✅" if os.getenv("GREENNODE_API_KEY") else "❌ missing"
    info["model"] = MODEL

    return info


@app.post("/transcribe")
async def transcribe_endpoint(
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    key: str = Form("auto"),
    level: str = Form("beginner"),
):
    """
    Main endpoint: nhận MP3 upload hoặc YouTube/Spotify URL.
    Trả về jianpu sheet + ABC notation + lyrics.
    """
    if not file and not url:
        return JSONResponse(status_code=400, content={"error": "Cần upload file MP3 hoặc nhập URL"})

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = None
        title = ""
        artist = ""

        try:
            # ── Step 1: Lấy audio ────────────────────────────
            if file:
                audio_path = os.path.join(tmpdir, file.filename)
                content = await file.read()
                with open(audio_path, "wb") as f:
                    f.write(content)
                title = file.filename.rsplit(".", 1)[0]
                logger.info(f"Saved uploaded file: {audio_path}")

            elif url:
                url_type = detect_url_type(url)
                logger.info(f"Downloading from {url_type}: {url}")

                if url_type == "spotify":
                    audio_path, title, artist = download_spotify(url, tmpdir)
                elif url_type == "tiktok":
                    # TikTok: yt-dlp hỗ trợ native, ít bị bot detection hơn YouTube
                    try:
                        audio_path, title, artist = download_youtube(url, tmpdir)
                        logger.info(f"TikTok download success: {title}")
                    except Exception as e:
                        logger.warning(f"TikTok download failed → title-only: {e}")
                        title = "TikTok audio"
                        artist = ""
                        lyrics = await get_lyrics(title, artist)
                        result = format_with_ai_title_only(title, artist, lyrics, key, level)
                        return {
                            "success": True,
                            "title": title,
                            "artist": artist,
                            "note_count": 0,
                            "has_lyrics": bool(lyrics),
                            "abc": result["abc"],
                            "sheet": result["jianpu"],
                            "warning": "⚠️ Không tải được TikTok audio — sheet tạo từ AI.",
                        }
                else:
                    # YouTube + fallback chain
                    try:
                        audio_path, title, artist = download_youtube(url, tmpdir)
                    except BotDetectionError as e:
                        logger.warning(f"YouTube bot detection → trying Invidious: {e}")
                        try:
                            audio_path, title, artist = await download_via_invidious(url, tmpdir)
                        except RuntimeError as inv_err:
                            logger.warning(f"Invidious also failed → title-only: {inv_err}")
                            title, artist = await get_youtube_title_oembed(url)
                            if not title:
                                title = url.split("v=")[-1][:11] if "v=" in url else "Unknown song"
                            lyrics = await get_lyrics(title, artist)
                            result = format_with_ai_title_only(title, artist, lyrics, key, level)
                            return {
                                "success": True,
                                "title": title,
                                "artist": artist,
                                "note_count": 0,
                                "has_lyrics": bool(lyrics),
                                "abc": result["abc"],
                                "sheet": result["jianpu"],
                                "warning": "⚠️ YouTube bị block — sheet tạo từ tên bài bằng AI.",
                            }

            # ── Step 2: Basic Pitch transcription ────────────
            notes = []
            notes_summary = "(không có audio để transcribe)"
            if audio_path:
                try:
                    notes = transcribe_audio(audio_path, max_seconds=90)
                    notes_summary = notes_to_summary(notes)
                except RuntimeError as e:
                    if "basic-pitch" in str(e).lower():
                        # basic-pitch chưa cài → fallback title-only
                        logger.warning("basic-pitch not installed — using title-only fallback")
                        lyrics = await get_lyrics(title, artist)
                        result = format_with_ai_title_only(title, artist, lyrics, key, level)
                        return {
                            "success": True,
                            "title": title,
                            "artist": artist,
                            "note_count": 0,
                            "has_lyrics": bool(lyrics),
                            "abc": result["abc"],
                            "sheet": result["jianpu"],
                            "warning": "⚠️ Chưa cài Basic Pitch — sheet tạo từ tên bài. Upload MP3 vẫn hoạt động với fallback này.",
                        }
                    raise

            # ── Step 3: Lyrics + audio metadata ──────────────
            lyrics = await get_lyrics(title, artist)
            audio_meta = analyze_audio_metadata(audio_path) if audio_path else {}

            # ── Step 4: Format với Gemma ──────────────────────
            if notes:
                result = format_with_ai(
                    notes_summary, lyrics, title, artist, key, level,
                    detected_bpm=audio_meta.get("bpm"),
                    detected_key=audio_meta.get("key"),
                )
            else:
                result = format_with_ai_title_only(title, artist, lyrics, key, level)

            return {
                "success": True,
                "title": title,
                "artist": artist,
                "note_count": len(notes),
                "has_lyrics": bool(lyrics),
                "abc": result["abc"],
                "sheet": result["jianpu"],
            }

        except Exception as e:
            logger.error(f"Transcribe error: {e}", exc_info=True)
            return JSONResponse(status_code=500, content={"success": False, "error": str(e)})


@app.post("/chat")
async def chat(request: Request):
    """Chat endpoint — compatible với AgentBase conversation format"""
    try:
        body = await request.json()
        messages = body.get("messages", [])
        full_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
        response = client.chat.completions.create(
            model=MODEL, messages=full_messages, temperature=0.3, max_tokens=3000,
        )
        return {"response": response.choices[0].message.content}
    except Exception as e:
        logger.error(f"Chat error: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})
