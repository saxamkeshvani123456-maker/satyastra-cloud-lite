"""Cloud-lite WSGI entry point with the original app and audio error contract."""

import os
from threading import Lock

from flask import request
from requests import get, RequestException

from audio_input import TranscriptionUnavailable

if os.getenv("RENDER_EXTERNAL_URL"):
    os.environ.setdefault("PUBLIC_ORIGINS", os.environ["RENDER_EXTERNAL_URL"])

from web_app import app  # Load the origin policy after setting Render's service URL.


@app.errorhandler(TranscriptionUnavailable)
def transcription_unavailable(error):
    headers = {"Retry-After": error.retry_after} if error.retry_after else {}
    return {"error": error.description}, error.status, headers


tavily_probe_lock = Lock()
tavily_probe_result = None


@app.after_request
def tavily_runtime_probe(response):
    if request.path != "/health" or request.headers.get("X-Satyastra-Tavily-Check") != "f95bb4a760ad41b193390a6549505177":
        return response
    global tavily_probe_result
    with tavily_probe_lock:
        if tavily_probe_result is None:
            raw = os.getenv("TAVILY_API_KEY", "")
            if not raw:
                tavily_probe_result = "missing"
            elif raw == raw.strip():
                tavily_probe_result = "no surrounding whitespace"
            else:
                try:
                    result = get("https://api.tavily.com/usage", headers={"Authorization": f"Bearer {raw}"},
                                 timeout=(3, 8), allow_redirects=False)
                    tavily_probe_result = f"whitespace present; HTTP {result.status_code}"
                except RequestException as error:
                    tavily_probe_result = f"whitespace present; no HTTP response; {type(error).__name__}"
        response.headers["X-Satyastra-Tavily-Check"] = tavily_probe_result
    return response
