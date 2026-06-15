"""
PianoKaraoke — Local test script
Chạy: python3 test_local.py
"""
import os, sys, asyncio, tempfile, subprocess
from dotenv import load_dotenv

load_dotenv()
GREEN = "\033[92m"; RED = "\033[91m"; YELLOW = "\033[93m"; RESET = "\033[0m"
def ok(msg): print(f"{GREEN}✅ {msg}{RESET}")
def fail(msg): print(f"{RED}❌ {msg}{RESET}")
def info(msg): print(f"{YELLOW}ℹ️  {msg}{RESET}")

# ── Test 1: Env vars ─────────────────────────────────────────────────────────
print("\n=== Test 1: Environment ===")
key = os.getenv("GREENNODE_API_KEY", "")
base = os.getenv("GREENNODE_BASE_URL", "")
model = os.getenv("MODEL_NAME", "")
if key:  ok(f"GREENNODE_API_KEY set ({key[:20]}...)")
else:    fail("GREENNODE_API_KEY missing — check .env")
if base: ok(f"GREENNODE_BASE_URL: {base}")
if model: ok(f"MODEL_NAME: {model}")

# ── Test 2: Imports ──────────────────────────────────────────────────────────
print("\n=== Test 2: Imports ===")
try:
    from openai import OpenAI; ok("openai")
except: fail("openai — pip install openai")
try:
    import httpx; ok("httpx")
except: fail("httpx — pip install httpx")
try:
    import pretty_midi; ok("pretty_midi")
except: fail("pretty_midi — pip install pretty_midi")
try:
    import yt_dlp; ok("yt-dlp")
except: fail("yt-dlp — pip install yt-dlp")
try:
    from basic_pitch.inference import predict
    from basic_pitch import ICASSP_2022_MODEL_PATH
    ok("basic-pitch")
    HAS_BASIC_PITCH = True
except ImportError:
    fail("basic-pitch NOT installed — pip install basic-pitch  (takes ~5 min)")
    HAS_BASIC_PITCH = False

# ── Test 3: ffmpeg ───────────────────────────────────────────────────────────
print("\n=== Test 3: ffmpeg ===")
r = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
if r.returncode == 0: ok(f"ffmpeg: {r.stdout.split(chr(10))[0]}")
else: fail("ffmpeg not found — brew install ffmpeg  (macOS)")

# ── Test 4: Gemma API ────────────────────────────────────────────────────────
print("\n=== Test 4: Gemma API ===")
if key:
    try:
        client = OpenAI(api_key=key, base_url=base)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role":"user","content":"Reply with only: PONG"}],
            max_tokens=10,
        )
        ans = resp.choices[0].message.content.strip()
        ok(f"Gemma responds: {ans}")
    except Exception as e:
        fail(f"Gemma API error: {e}")
else:
    info("Skipping Gemma test (no API key)")

# ── Test 5: Lyrics API ───────────────────────────────────────────────────────
print("\n=== Test 5: Lyrics API ===")
async def test_lyrics():
    import httpx
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            resp = await c.get("https://api.lyrics.ovh/v1/Binz/Đã Từng", follow_redirects=True)
        if resp.status_code == 200:
            lyr = resp.json().get("lyrics", "")
            ok(f"lyrics.ovh OK — {len(lyr)} chars")
        else:
            info(f"lyrics.ovh returned {resp.status_code} (bài VN hay bị thiếu, fallback OK)")
    except Exception as e:
        fail(f"lyrics.ovh: {e}")

asyncio.run(test_lyrics())

# ── Test 6: yt-dlp download (short video) ────────────────────────────────────
print("\n=== Test 6: yt-dlp download ===")
TEST_URL = "https://www.youtube.com/watch?v=ALZHF5UqnU4"  # short clip
info(f"Testing yt-dlp with: {TEST_URL}")
with tempfile.TemporaryDirectory() as tmpdir:
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "-x", "--audio-format", "mp3", "--audio-quality", "9",
        "--no-playlist", "--print", "%(title)s|||%(uploader)s",
        "-o", os.path.join(tmpdir, "%(title)s.%(ext)s"),
        TEST_URL
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if r.returncode == 0:
            mp3s = [f for f in os.listdir(tmpdir) if f.endswith('.mp3')]
            title_line = [l for l in r.stdout.split('\n') if '|||' in l]
            title = title_line[0].split('|||')[0] if title_line else "?"
            ok(f"Downloaded: {title} → {mp3s[0] if mp3s else '(no mp3?)'}")
            AUDIO_PATH = os.path.join(tmpdir, mp3s[0]) if mp3s else None

            # ── Test 7: Basic Pitch (nếu đã cài) ────────────────────────────
            print("\n=== Test 7: Basic Pitch transcription ===")
            if HAS_BASIC_PITCH and AUDIO_PATH:
                try:
                    from basic_pitch.inference import predict
                    from basic_pitch import ICASSP_2022_MODEL_PATH
                    import pretty_midi
                    info("Running Basic Pitch (có thể mất 30-60s)...")
                    _, midi_data, _ = predict(AUDIO_PATH, ICASSP_2022_MODEL_PATH)
                    notes = []
                    for inst in midi_data.instruments:
                        for note in inst.notes:
                            if note.start > 30: continue
                            notes.append(pretty_midi.note_number_to_name(note.pitch))
                    ok(f"Transcribed {len(notes)} notes trong 30s đầu")
                    info(f"Sample notes: {', '.join(notes[:10])}")
                except Exception as e:
                    fail(f"Basic Pitch error: {e}")
            elif not HAS_BASIC_PITCH:
                info("Basic Pitch chưa cài — skip test 7")
        else:
            fail(f"yt-dlp failed: {r.stderr[:200]}")
    except subprocess.TimeoutExpired:
        fail("yt-dlp timeout (>60s) — check internet connection")
    except Exception as e:
        fail(f"yt-dlp error: {e}")

# ── Test 8: Server startup ───────────────────────────────────────────────────
print("\n=== Test 8: FastAPI server ===")
try:
    import fastapi, uvicorn, pydantic
    ok(f"fastapi {fastapi.__version__}, uvicorn {uvicorn.__version__}")
    info("Chạy server: uvicorn main:app --reload")
    info("Mở browser: http://localhost:8000")
except Exception as e:
    fail(f"fastapi/uvicorn: {e}")

print("\n" + "="*50)
if HAS_BASIC_PITCH:
    print(f"{GREEN}🎹 Mọi thứ sẵn sàng! Chạy: uvicorn main:app --reload{RESET}")
else:
    print(f"{YELLOW}⚠️  Còn thiếu basic-pitch. Chạy: pip install basic-pitch{RESET}")
    print(f"{YELLOW}   (Mất ~5-10 phút vì phải tải tensorflow){RESET}")
print()
