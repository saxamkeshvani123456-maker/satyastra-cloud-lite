# Satyastra cloud-lite

This isolated browser deployment builds the existing React source and Python API. It changes two audio privacy notices and the SHRUTI error guidance in the built bundle. It uses Groq Whisper Large v3 for transcription and the existing Gemini and Tavily integrations for fact-checking. VACHAN, DRISHTI, GRANTH and SUTRA use the existing extraction paths.

SHRUTI decodes audio on the server and sends a temporary 16 kHz mono WAV to Groq for every analysis mode. It sends the audio without the original filename or container metadata. Audio stays subject to the existing three-minute limit and upload validation. Groq rate limits return HTTP 429 and `Retry-After`, which the existing UI handles. The adapter makes one provider attempt per submission. [Groq audio API](https://console.groq.com/docs/speech-to-text) · [Groq data handling](https://console.groq.com/docs/your-data)

Local passage comparison stays disabled, matching the running Cloudflare service. The grounded fact-check and citation validation remain in use. The image omits PyTorch, local Whisper and the optional Transformers stack. It retains PyAV for media validation and decoding, Tesseract with English and Hindi data, PyMuPDF and article extraction dependencies. The cloud-lite image allows up to 90 seconds per OCR attempt to accommodate Render Free’s CPU quota.

## Local verification

Run from the repository root in PowerShell. The test container has no network, a 512,000,000-byte memory cap and zero swap. It checks all five workspaces, mocks provider responses, and prints the kernel's peak memory and OOM counters.

```powershell
docker build -f cloud-lite/Dockerfile -t satyastra-cloud-lite:local .
docker run --rm --network none --memory 512000000 --memory-swap 512000000 --cpus 0.1 -e CHECKS_PER_MINUTE=60 --mount "type=bind,source=$($PWD.Path)/cloud-lite/smoke.py,target=/app/cloud_lite_smoke.py,readonly" satyastra-cloud-lite:local python /app/cloud_lite_smoke.py
```

Keep `GROQ_API_KEY`, `GEMINI_API_KEY`, and `TAVILY_API_KEY` in runtime environment variables. The local live test uses only `GROQ_API_KEY` from the ignored `cloud-lite.env` file and only the Gemini and Tavily keys from the existing `.env.production` file. Mount both files read-only at runtime. The Docker context excludes environment files.

```powershell
docker run --rm --memory 512000000 --memory-swap 512000000 --cpus 0.1 --mount "type=bind,source=$($PWD.Path)/cloud-lite.env,target=/run/lite.env,readonly" --mount "type=bind,source=$($PWD.Path)/.env.production,target=/run/providers.env,readonly" --mount "type=bind,source=$($PWD.Path)/cloud-lite/live_smoke.py,target=/app/cloud_lite_live.py,readonly" satyastra-cloud-lite:local python /app/cloud_lite_live.py
```

Public Render setup requires a successful live Groq smoke test with a Free account. The app defaults to Render’s exact `RENDER_EXTERNAL_URL` if `PUBLIC_ORIGINS` is unset. Confirm the actual ingress peers and how Render handles forwarded HTTPS and caller-supplied headers before setting `TRUSTED_PROXY_CIDRS`. Render Free also has a 0.1 CPU quota and sleeps when idle. [Render compute plans](https://render.com/docs/compute-plans) · [Render Free limits](https://render.com/docs/free)
