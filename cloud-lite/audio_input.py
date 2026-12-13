"""Render-only Whisper adapter. Decode locally and send speech to Groq."""

import os
from pathlib import Path
import tempfile
import wave
from itertools import chain

import av
import requests
from werkzeug.exceptions import BadRequest

ENDPOINT = "https://api.groq.com/openai/v1/audio/transcriptions"
SAMPLE_RATE = 16000


class TranscriptionUnavailable(BadRequest):
    def __init__(self, message, status=503, retry_after=None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


def _write_audio(source, target, max_seconds):
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    samples = 0
    with av.open(str(source), options={"protocol_whitelist": "file"}) as container, wave.open(target, "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        for frame in chain(container.decode(audio=0), (None,)):
            for output in resampler.resample(frame):
                samples += output.samples
                if samples > max_seconds * SAMPLE_RATE:
                    raise ValueError("Audio duration exceeded")
                wav.writeframesraw(bytes(output.planes[0])[:output.samples * 2])
    if not samples:
        raise ValueError("The audio track is empty.")


def transcribe_audio(audio_path=None, language_choice=None, *, save_transcript=False, max_seconds=None):
    if save_transcript:
        raise ValueError("This deployment does not write transcripts to disk.")
    languages = {"1": "hi", "2": "en", "3": None}
    if language_choice not in languages:
        raise ValueError("Invalid language choice.")
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise TranscriptionUnavailable("Audio transcription is unavailable. Contact the site administrator.")
    fields = {"model": "whisper-large-v3", "temperature": "0", "response_format": "json"}
    if languages[language_choice]:
        fields["language"] = languages[language_choice]
    with tempfile.TemporaryDirectory(prefix="groq-audio-") as folder:
        audio = Path(folder) / "speech.wav"
        _write_audio(audio_path, str(audio), min(max_seconds or 180, 180))
        try:
            with audio.open("rb") as stream:
                response = requests.post(
                    ENDPOINT, headers={"Authorization": f"Bearer {key}"},
                    data=fields, files={"file": ("speech.wav", stream, "audio/wav")},
                    timeout=(5, 45), allow_redirects=False,
                )
        except requests.RequestException:
            raise TranscriptionUnavailable("Audio transcription could not reach Groq. Retry shortly.") from None
    if response.status_code == 429:
        retry = response.headers.get("Retry-After", "")
        if not (retry.isascii() and retry.isdecimal() and 0 < len(retry) <= 10):
            retry = "60"
        raise TranscriptionUnavailable("Groq’s audio transcription limit was reached. Retry later.", 429, retry)
    if response.status_code != 200:
        raise TranscriptionUnavailable("Groq could not transcribe the audio. Retry shortly.")
    try:
        payload = response.json()
        text = payload.get("text") if isinstance(payload, dict) else None
    except ValueError:
        text = None
    if not isinstance(text, str):
        raise TranscriptionUnavailable("Groq returned an unreadable transcript. Retry shortly.")
    return text.strip()
