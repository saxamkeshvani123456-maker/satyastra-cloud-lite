"""Run the same five demonstration inputs against two capped Cloud Lite images."""

from io import BytesIO
import json
import os
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

from dotenv import dotenv_values
from PIL import Image, ImageDraw, ImageFont
import pymupdf

for file, keys in (("/run/lite.env", ("GROQ_API_KEY",)),
                   ("/run/providers.env", ("GEMINI_API_KEY", "TAVILY_API_KEY"))):
    values = dotenv_values(file)
    for key in keys:
        if values.get(key):
            os.environ.setdefault(key, values[key])

from cloud_lite_app import app

ASSETS = Path("/app/frontend/dist/assets")
CGROUP = Path("/sys/fs/cgroup")


def bank_image():
    image = Image.new("RGB", (1100, 220), "white")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 32)
    ImageDraw.Draw(image).multiline_text(
        (24, 24), "Your bank account will be blocked tonight.\n"
        "Send your OTP, ATM PIN and bank password immediately.", font=font, fill="black", spacing=16,
    )
    stream = BytesIO()
    image.save(stream, "PNG")
    stream.seek(0)
    return stream, "bank.png"


def science_pdf():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 80), "The human heart has four chambers.\nThe Sun revolves around Earth.")
        return BytesIO(pdf.tobytes()), "science.pdf"


def main():
    assert (CGROUP / "memory.max").read_text().strip() == "512000000"
    assert (CGROUP / "memory.swap.max").read_text().strip() == "0"
    audio = next(ASSETS.glob("shruti-example-*.wav"))
    cases = [
        ("vachan", "fact", {"value": "Jupiter is the smallest planet in our solar system."}),
        ("drishti", "scam", {"file": bank_image()}),
        ("shruti", "fact", {"language": "en", "file": (BytesIO(audio.read_bytes()), audio.name)}),
        ("granth", "fact", {"file": science_pdf()}),
        ("sutra", "combined", {"value": "https://www.nasa.gov/history/apollo-11-mission-overview/"}),
    ]
    with app.test_client() as client:
        for tool, mode, fields in cases:
            if os.getenv("BENCH_TOOLS") and tool not in os.environ["BENCH_TOOLS"].split(","):
                continue
            start = monotonic()
            response = client.post("/api/verify", headers={"X-Satyastra": "1"},
                                   data={"tool": tool, "mode": mode, "depth": "quick", **fields})
            report = response.get_json() or {}
            claims = [{
                "claim": item["text"], "verdict": item["verdict"], "confidence": item["confidence"],
                "sources": [urlsplit(source["url"]).hostname for source in item.get("evidence", [])],
            } for item in report.get("claims", [])]
            if os.getenv("BENCH_DETAIL") == "1":
                for summary, item in zip(claims, report.get("claims", [])):
                    summary["evidence"] = [{"relationship": source["relationship"], "excerpt": source["excerpt"][:160]}
                                           for source in item.get("evidence", [])]
            print("BENCH", json.dumps({
                "tool": tool, "http": response.status_code, "wall_seconds": round(monotonic() - start, 3),
                "report_seconds": report.get("seconds"), "requests": report.get("requests"),
                "extracted": report.get("extracted"), "claims": claims, "partial": report.get("partial"),
                "scam_score": (report.get("scam") or {}).get("score"), "error": report.get("error"),
            }), flush=True)
    print("BENCH", json.dumps({"peak_bytes": int((CGROUP / "memory.peak").read_text()),
                               "memory_events": (CGROUP / "memory.events").read_text()}), flush=True)


if __name__ == "__main__":
    main()
