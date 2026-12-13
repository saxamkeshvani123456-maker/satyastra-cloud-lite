"""Exercise the cloud-lite image without any external provider calls."""

from io import BytesIO
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

import requests

from cloud_lite_app import app
from fact_checker import FactCheckError, _get_clients, _keep_tavily_http_status, search_evidence
from url_input import extract_article
from web_security import RENDER_ORIGIN, RENDER_SERVICE_ID, WebPolicy

ASSETS = Path("/app/frontend/dist/assets")
CLAIM = "The Moon orbits Earth."
CGROUP = Path("/sys/fs/cgroup")


@patch.dict(os.environ, {"GROQ_API_KEY": "fixture-key"})
class CloudLiteSmoke(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def post(self, tool, mode="scam", **data):
        return self.client.post("/api/verify", headers={"X-Satyastra": "1"},
                                data={"tool": tool, "mode": mode, **data})

    def attachment(self, name):
        asset = next(ASSETS.glob(name))
        return BytesIO(asset.read_bytes()), asset.name

    def test_frontend_and_dependency_boundary(self):
        self.assertEqual(self.client.get("/health").json, {"status": "ok"})
        self.assertEqual(self.client.get("/").status_code, 200)
        for package in ("torch", "whisper", "transformers"):
            self.assertIsNone(importlib.util.find_spec(package), package)
        self.assertTrue(any("Audio is sent to Groq" in f.read_text()
                            for f in ASSETS.glob("*.js")))
        self.assertEqual((CGROUP / "memory.max").read_text().strip(), "512000000")
        self.assertEqual((CGROUP / "memory.swap.max").read_text().strip(), "0")

    @patch("fact_checker._get_clients")
    def test_vachan_combined_keeps_gemini_and_tavily(self, clients):
        gemini, tavily = Mock(), Mock()
        clients.return_value = gemini, tavily
        gemini.models.generate_content.side_effect = [SimpleNamespace(text=json.dumps(payload)) for payload in (
            {"claims": [{"claim": CLAIM}]},
            {"verdict": "Supported", "confidence": "medium", "explanation": CLAIM,
             "citations": [{"id": "E001", "stance": "supports", "quote": CLAIM}]},
        )]
        tavily.search.return_value = {"results": [{"title": "Astronomy", "url": "https://example.org/moon",
                                                   "content": CLAIM}]}
        result = self.post("vachan", "combined", value=CLAIM)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json["claims"][0]["evidence"][0]["excerpt"], CLAIM)
        self.assertIsNotNone(result.json["scam"])
        self.assertGreater(tavily.search.call_count, 0)

    def test_drishti_real_ocr(self):
        result = self.post("drishti", file=self.attachment("drishti-example-*.png"))
        self.assertEqual(result.status_code, 200)
        self.assertTrue(result.json["extractedText"].strip())

    def test_granth_real_pdf(self):
        result = self.post("granth", file=self.attachment("granth-example-*.pdf"))
        self.assertEqual(result.status_code, 200)
        self.assertIn("Apollo", result.json["extractedText"])

    @patch("url_input._download_html")
    @patch("fact_checker._get_clients")
    def test_sutra_parses_article(self, clients, download):
        html = "<html><head><title>Earth science</title></head><body><article><h1>Earth science</h1>"
        html += "<p>The Moon orbits Earth. The Moon reflects sunlight and its orbit brings changing phases.</p>" * 12
        download.return_value = (html + "</article></body></html>", "https://example.org/moon")
        gemini, tavily = Mock(), Mock()
        clients.return_value = gemini, tavily
        gemini.models.generate_content.return_value = SimpleNamespace(text='{"claims": []}')
        result = self.post("sutra", "fact", value="https://example.org/moon")
        self.assertEqual(result.status_code, 200, result.json)
        self.assertIn(CLAIM, result.json["article"]["content"])

    def test_sutra_blocks_loopback(self):
        _, _, error = extract_article("http://127.0.0.1/private")
        self.assertIsNotNone(error)

    @patch.dict(os.environ, {"SEARCH_RETRIES": "0"})
    def test_tavily_http_errors_keep_status_without_exposing_the_response(self):
        for status, kind in [(400, "search_request"), (401, "search_access"),
                             (403, "search_access"), (429, "search_limit"),
                             (432, "search_limit"), (503, "search_unavailable")]:
            with self.subTest(status=status):
                response = requests.Response()
                response.status_code = status
                response.url = "https://api.tavily.com/search"
                response.reason = "do not expose this diagnostic"
                response.headers["Retry-After"] = "3"
                tavily = Mock()
                tavily.search.side_effect = lambda **_: _keep_tavily_http_status(response)
                with self.assertRaises(FactCheckError) as error:
                    search_evidence(tavily, CLAIM)
                self.assertEqual(error.exception.kind, kind)
                self.assertIn(f"HTTP {status}", error.exception.diagnostic)
                self.assertNotIn(response.reason, error.exception.diagnostic)

    @patch("fact_checker.genai.Client")
    @patch.dict(os.environ, {"GEMINI_API_KEY": "fixture", "TAVILY_API_KEY": " tvly-fixture\r\n"})
    def test_tavily_strips_surrounding_whitespace_from_render_key(self, _gemini):
        _, tavily = _get_clients()
        with tavily:
            request = requests.Request("POST", "https://api.tavily.com/search")
            prepared = tavily.session.prepare_request(request)
            self.assertEqual(prepared.headers["Authorization"], "Bearer tvly-fixture")

    def test_cross_origin_post_rejected(self):
        result = self.client.post("/api/verify", headers={"X-Satyastra": "1", "Sec-Fetch-Site": "cross-site"})
        self.assertEqual(result.status_code, 403)

    def test_render_free_ingress_uses_only_the_edge_client_and_https(self):
        with patch.dict(os.environ, {
            "PUBLIC_ORIGINS": RENDER_ORIGIN, "RENDER": "true",
            "RENDER_SERVICE_TYPE": "web", "RENDER_SERVICE_ID": RENDER_SERVICE_ID,
            "RENDER_EXTERNAL_URL": RENDER_ORIGIN,
        }):
            policy = WebPolicy()
            with patch.dict(os.environ, {"RENDER_SERVICE_ID": "srv-different"}):
                other_service = WebPolicy()
        headers = {"CF-Connecting-IP": "192.0.2.2", "X-Forwarded-Proto": "https",
                   "X-Forwarded-For": "192.0.2.3", "X-Forwarded-Host": "spoof.example"}
        base = RENDER_ORIGIN.replace("https:", "http:")
        with app.test_request_context("/", base_url=base, headers=headers):
            self.assertEqual(policy.client(), ("192.0.2.2", True))
            self.assertIsNone(policy.admit())
            self.assertEqual(other_service.admit()[1], 403)
        for untrusted_headers, host in (
            ({**headers, "CF-Connecting-IP": "192.0.2.2, 192.0.2.3"}, base),
            ({**headers, "X-Forwarded-Proto": "http"}, base),
            ({"X-Forwarded-Proto": "https", "X-Forwarded-For": "192.0.2.3"}, base),
            (headers, "http://spoof.example"),
        ):
            with app.test_request_context("/", base_url=host, headers=untrusted_headers):
                self.assertEqual(policy.admit()[1], 403)
        with app.test_request_context("/api/verify", method="POST", base_url=base, headers={
            **headers, "Origin": "https://spoof.example", "X-Satyastra": "1",
        }):
            self.assertEqual(policy.admit()[1], 403)

    @patch("audio_input.requests.post")
    def test_shruti_decodes_real_recording_and_preserves_transcript(self, post):
        transcript = "Humans first landed on the Moon in 1960."

        def transcribe(url, *, headers, files, data, timeout, allow_redirects):
            self.assertEqual(url, "https://api.groq.com/openai/v1/audio/transcriptions")
            self.assertEqual(headers["Authorization"], "Bearer fixture-key")
            self.assertEqual((data["model"], data["language"]), ("whisper-large-v3", "hi"))
            self.assertFalse(allow_redirects)
            with wave.open(files["file"][1], "rb") as submitted:
                self.assertEqual((submitted.getframerate(), submitted.getnchannels()), (16000, 1))
                self.assertGreater(submitted.getnframes(), 0)
            return Mock(status_code=200, json=lambda: {"text": transcript})

        post.side_effect = transcribe
        result = self.post("shruti", language="hi", file=self.attachment("shruti-example-*.wav"))
        self.assertEqual(result.status_code, 200, result.json)
        self.assertEqual(result.json["transcript"], transcript)
        post.assert_called_once()

    @patch("audio_input.requests.post")
    def test_shruti_rate_limit_without_retry_or_leaked_diagnostics(self, post):
        post.return_value = Mock(status_code=429, headers={"Retry-After": "42"}, text="fixture-key")
        result = self.post("shruti", file=self.attachment("shruti-example-*.wav"))
        self.assertEqual(result.status_code, 429)
        self.assertEqual(result.headers["Retry-After"], "42")
        self.assertNotIn("fixture-key", result.text)
        post.assert_called_once()

    @patch("audio_input.requests.post", side_effect=requests.Timeout("fixture-key"))
    def test_shruti_handles_provider_timeout(self, post):
        result = self.post("shruti", file=self.attachment("shruti-example-*.wav"))
        self.assertEqual(result.status_code, 503)
        self.assertNotIn("fixture-key", result.text)

    @patch("audio_input.requests.post")
    def test_shruti_without_an_api_key_cannot_send_audio(self, post):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            result = self.post("shruti", file=self.attachment("shruti-example-*.wav"))
        self.assertEqual(result.status_code, 503)
        post.assert_not_called()

    @patch("audio_input.requests.post")
    def test_shruti_validates_before_upload(self, post):
        invalid = self.post("shruti", file=(BytesIO(b"not wav"), "bad.wav"))
        self.assertEqual(invalid.status_code, 400)
        clip = BytesIO()
        with wave.open(clip, "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            wav.writeframes(bytes(2 * 8000 * 181))
        clip.seek(0)
        long = self.post("shruti", file=(clip, "long.wav"))
        self.assertEqual(long.status_code, 400)
        post.assert_not_called()


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CloudLiteSmoke)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print("cgroup peak bytes:", (CGROUP / "memory.peak").read_text().strip(), flush=True)
    print((CGROUP / "memory.events").read_text(), end="", flush=True)
    raise SystemExit(0 if result.wasSuccessful() else 1)
