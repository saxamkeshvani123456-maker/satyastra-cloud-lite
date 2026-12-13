"""Run the five workspaces with real providers in the capped local image."""

from io import BytesIO
import os
from pathlib import Path
from time import monotonic

from dotenv import dotenv_values

for credential_file, names in (
    ("/run/lite.env", ("GROQ_API_KEY",)),
    ("/run/providers.env", ("GEMINI_API_KEY", "TAVILY_API_KEY")),
):
    credentials = dotenv_values(credential_file)
    for name in names:
        if credentials.get(name):
            os.environ.setdefault(name, credentials[name])

from cloud_lite_app import app

ASSETS = Path("/app/frontend/dist/assets")
CGROUP = Path("/sys/fs/cgroup")


def media(pattern):
    fixture = next(ASSETS.glob(pattern))
    return BytesIO(fixture.read_bytes()), fixture.name


def verify(tool, mode, **data):
    started = monotonic()
    response = app.test_client().post(
        "/api/verify", headers={"X-Satyastra": "1"},
        data={"tool": tool, "mode": mode, "depth": "quick", **data},
    )
    result = response.get_json() or {}
    print(tool, response.status_code, f"{monotonic() - started:.1f}s",
          "claims", len(result.get("claims", [])), "partial", result.get("partial"), flush=True)
    if response.status_code != 200:
        print("  app diagnostic:", result.get("error", "none"), flush=True)
    return response.status_code == 200, result


def main():
    assert (CGROUP / "memory.max").read_text().strip() == "512000000"
    assert (CGROUP / "memory.swap.max").read_text().strip() == "0"
    passed = []
    ok, report = verify("shruti", "scam", language="en", file=media("shruti-example-*.wav"))
    transcript = report.get("transcript", "")
    print("  bundled sample transcript:", transcript, flush=True)
    passed.append(ok and "apollo 11" in transcript.lower() and "1969" in transcript)
    ok, report = verify("vachan", "fact", value="Jupiter is the largest planet in our Solar System.")
    verdicts = [claim["verdict"] for claim in report.get("claims", [])]
    print("  verdicts:", verdicts, "provider calls:", report.get("requests"), flush=True)
    passed.append(ok and not report.get("partial") and report.get("requests", 0) >= 3 and bool(verdicts))
    ok, report = verify("drishti", "scam", file=media("drishti-example-*.png"))
    passed.append(ok and bool(report.get("extractedText")))
    ok, report = verify("granth", "scam", file=media("granth-example-*.pdf"))
    passed.append(ok and "Apollo" in report.get("extractedText", ""))
    ok, report = verify("sutra", "fact", value="https://example.org/")
    passed.append(ok and not report.get("partial") and bool(report.get("article", {}).get("content")))
    print("cgroup peak bytes:", (CGROUP / "memory.peak").read_text().strip(), flush=True)
    print((CGROUP / "memory.events").read_text(), flush=True)
    return 0 if all(passed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
