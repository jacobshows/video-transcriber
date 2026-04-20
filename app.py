import os
import tempfile
import subprocess
from pathlib import Path

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class TranscribeRequest(BaseModel):
    media_url: str


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/transcribe-from-url")
def transcribe_from_url(payload: TranscribeRequest):
    media_url = payload.media_url.strip()
    if not media_url:
        raise HTTPException(status_code=400, detail="media_url is required")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        video_path = tmp / "input_video.mp4"
        audio_path = tmp / "audio.mp3"

        try:
            with requests.get(media_url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(video_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

            cmd = [
                "ffmpeg",
                "-y",
                "-i", str(video_path),
                "-vn",
                "-acodec", "mp3",
                "-ar", "16000",
                "-ac", "1",
                str(audio_path),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise HTTPException(
                    status_code=500,
                    detail=f"ffmpeg failed: {result.stderr[:1000]}"
                )

            with open(audio_path, "rb") as audio_file:
                transcript = client.audio.transcriptions.create(
                    model="gpt-4o-mini-transcribe",
                    file=audio_file,
                )

            return {
                "ok": True,
                "transcript": transcript.text,
            }

        except requests.RequestException as e:
            raise HTTPException(status_code=502, detail=f"download failed: {str(e)}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))