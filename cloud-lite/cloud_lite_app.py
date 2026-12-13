"""Cloud-lite WSGI entry point with the original app and audio error contract."""

import os
from flask import request

from audio_input import TranscriptionUnavailable

if os.getenv("RENDER_EXTERNAL_URL"):
    os.environ.setdefault("PUBLIC_ORIGINS", os.environ["RENDER_EXTERNAL_URL"])

from web_app import app  # Load the origin policy after setting Render's service URL.


@app.errorhandler(TranscriptionUnavailable)
def transcription_unavailable(error):
    headers = {"Retry-After": error.retry_after} if error.retry_after else {}
    return {"error": error.description}, error.status, headers


@app.after_request
def ingress_probe(response):
    if request.path == "/health" and request.headers.get("X-Satyastra-Ingress-Check") == "1":
        flags = {
            "render": os.getenv("RENDER") == "true",
            "web": os.getenv("RENDER_SERVICE_TYPE") == "web",
            "cpu": os.getenv("RENDER_CPU_COUNT") == "0.1",
            "url": os.getenv("RENDER_EXTERNAL_URL") == "https://satyastra-cloud-lite.onrender.com",
            "origin": os.getenv("PUBLIC_ORIGINS") == "https://satyastra-cloud-lite.onrender.com",
            "host": request.host == "satyastra-cloud-lite.onrender.com",
            "proto": request.headers.get("X-Forwarded-Proto", "").lower() == "https",
            "cfip": bool(request.headers.get("CF-Connecting-IP")),
            "trueip": bool(request.headers.get("True-Client-IP")),
            "xff": bool(request.headers.get("X-Forwarded-For")),
        }
        response.headers["X-Satyastra-Ingress-Check"] = ",".join(f"{key}={int(val)}" for key, val in flags.items())
    return response
