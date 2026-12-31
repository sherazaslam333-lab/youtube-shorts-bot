import asyncio
import datetime
import json
import os
import random
import re
import subprocess
import time

import edge_tts
import imageio_ffmpeg
from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError, ServerError
from moviepy import AudioFileClip

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
ENGLISH_VOICE = os.environ.get("TTS_VOICE", "en-US-ChristopherNeural")
TTS_RATE = os.environ.get("TTS_RATE", "-2%")
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

MODEL_FALLBACKS = [
    os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    "gemini-3.5-flash",
    "gemini-2.5-flash-lite",
]

TOPICS = [
    "history",
    "technology",
    "AI tools",
]

QUEUE_FILE = "scripts_queue.json"
os.makedirs("outputs_voice", exist_ok=True)
os.makedirs("temp", exist_ok=True)


def _count_words(text: str) -> int:
    return len([w for w in (text or "").split() if w.strip()])


def _clean_narration(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    text = re.sub(r"\[[^\]]*\]", "", text)
    return text.strip()


def _pop_queued_script() -> dict | None:
    """Agar aapne ChatGPT web se scripts copy kar ke scripts_queue.json mein rakhi hain to unhein use karta hai."""
    if not os.path.exists(QUEUE_FILE):
        return None
    try:
        with open(QUEUE_FILE, "r", encoding="utf-8") as f:
            items = json.load(f)
        if not isinstance(items, list) or not items:
            return None
        entry = items.pop(0)
        with open(QUEUE_FILE, "w", encoding="utf-8") as f:
            json.dump(items, f, indent=2, ensure_ascii=False)
        if isinstance(entry, str):
            return {"topic": "manual", "title": "Queued Script", "script": entry}
        if isinstance(entry, dict) and entry.get("script"):
            return entry
    except Exception as e:
        print(f"Queue read skipped: {e}")
    return None


def _generate_english_script_gemini() -> dict:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY set nahi hai (ya scripts_queue.json mein script rakhein).")

    client = genai.Client(api_key=GEMINI_API_KEY)
    topic = random.choice(TOPICS)

    prompt = f"""
    Write a crisp, engaging 30-second English voiceover script for a short-form audio/video channel.
    Topic focus: {topic}.
    Rules:
    - Length: 90 to 115 English words.
    - Start with a strong hook, give concrete facts/examples, and end with a punchy takeaway.
    - Natural spoken English with commas and periods for breathing pauses.
    - NO stage directions, NO brackets, NO emojis.
    - Return ONLY valid JSON:
      {{
        "topic": "{topic}",
        "title": "Short catchy title",
        "script": "Full English narration text"
      }}
    """

    last_err = None
    for model_name in dict.fromkeys(MODEL_FALLBACKS):
        for attempt in range(3):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={"response_mime_type": "application/json"},
                )
                if not resp.text:
                    raise ValueError("Empty response from Gemini.")
                data = json.loads(resp.text)
                if data.get("script"):
                    return data
            except ServerError as e:
                last_err = e
                time.sleep(2 ** attempt)
            except APIError:
                raise
            except Exception as e:
                last_err = e
                break

    raise RuntimeError(f"Script generation failed: {last_err}")


async def _synthesize_english_voice(text: str, out_mp3: str) -> float:
    clean = _clean_narration(text)
    raw_path = "temp/en_voice_raw.mp3"
    for p in (raw_path, out_mp3):
        if os.path.exists(p):
            os.remove(p)

    communicate = edge_tts.Communicate(clean, ENGLISH_VOICE, rate=TTS_RATE)
    await communicate.save(raw_path)

    cmd = [
        FFMPEG_EXE, "-y", "-i", raw_path,
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-c:a", "libmp3lame", "-q:a", "2", out_mp3,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    final_path = out_mp3 if proc.returncode == 0 and os.path.exists(out_mp3) else raw_path

    clip = AudioFileClip(final_path)
    dur = clip.duration
    clip.close()
    return dur


def main() -> None:
    queued = _pop_queued_script()
    if queued:
        data = queued
        source = "scripts_queue.json (manual ChatGPT paste)"
    else:
        data = _generate_english_script_gemini()
        source = "gemini-api"

    script_text = _clean_narration(data["script"])
    run_id = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = os.path.join("outputs_voice", run_id)
    os.makedirs(run_dir, exist_ok=True)

    out_mp3 = os.path.join(run_dir, "voice_en.mp3")
    duration = asyncio.run(_synthesize_english_voice(script_text, out_mp3))

    meta = {
        "run_id": run_id,
        "source": source,
        "topic": data.get("topic", "history/tech/ai"),
        "title": data.get("title", "English Voiceover"),
        "voice": ENGLISH_VOICE,
        "tts_rate": TTS_RATE,
        "word_count": _count_words(script_text),
        "duration_sec": round(duration, 2),
        "script": script_text,
        "audio_file": out_mp3,
    }
    with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Source: {source}")
    print(f"Topic: {meta['topic']} | Words: {meta['word_count']} | Duration: {duration:.1f}s")
    print(f"Saved audio: {out_mp3}")


if __name__ == "__main__":
    main()