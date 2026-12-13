FROM node:24-bookworm-slim AS frontend
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
COPY cloud-lite/frontend_disclosure.mjs ./
RUN node frontend_disclosure.mjs && npm run build

FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000 \
    OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 \
    ENABLE_NLI=0 MAX_CONCURRENT_CHECKS=1 \
    CHECKS_PER_MINUTE=6 TOTAL_CHECKS_PER_MINUTE=30 CHECK_TIMEOUT_SECONDS=210 \
    SCAM_AI=0 STORE_ANALYSIS_SUPABASE=0 PUBLIC_FACT_EXPORT=0
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app
COPY requirements.txt ./
RUN sed '/^openai-whisper$/d' requirements.txt > requirements-lite.txt \
    && pip install --no-cache-dir -r requirements-lite.txt && pip check
COPY *.py ./
COPY cloud-lite/audio_input.py cloud-lite/cloud_lite_app.py ./
RUN python -c "from pathlib import Path; file = Path('verification_service.py'); source = file.read_text(); original = 'extract_image_text(str(path), timeout=25)'; assert source.count(original) == 1; file.write_text(source.replace(original, 'extract_image_text(str(path), timeout=90)'))"
COPY --from=frontend /ui/dist ./frontend/dist
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/health',timeout=3)"
CMD ["gunicorn", "--config", "gunicorn.conf.py", "cloud_lite_app:app"]
