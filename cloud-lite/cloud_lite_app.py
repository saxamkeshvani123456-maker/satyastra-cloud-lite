"""Cloud-lite WSGI entry point with the original app and audio error contract."""

import os

from audio_input import TranscriptionUnavailable

if os.getenv("RENDER_EXTERNAL_URL"):
    os.environ.setdefault("PUBLIC_ORIGINS", os.environ["RENDER_EXTERNAL_URL"])

from web_app import app  # Load the origin policy after setting Render's service URL.


@app.errorhandler(TranscriptionUnavailable)
def transcription_unavailable(error):
    headers = {"Retry-After": error.retry_after} if error.retry_after else {}
    return {"error": error.description}, error.status, headers
