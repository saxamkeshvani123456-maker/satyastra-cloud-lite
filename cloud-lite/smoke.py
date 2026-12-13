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
from claim_context import build_claims
from evidence_registry import Registry
from fact_checker import FactCheckError, _get_clients, _keep_tavily_http_status, search_evidence
from url_input import extract_article
from verdicts import validate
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

    def test_warning_about_credentials_remains_low_risk(self):
        result = self.post("vachan", value="Never share your OTP, ATM PIN or bank password with anyone.")
        self.assertEqual(result.status_code, 200)
        self.assertLess(result.json["scam"]["score"], 20)

    def test_compound_claims_keep_the_shared_subject_and_measurements(self):
        sentence = "Apollo 11 entered lunar orbit on July 19, 1969 and landed at 0.67 degrees north."
        spans = ["Apollo 11 entered lunar orbit on July 19, 1969", "landed at 0.67 degrees north"]
        claims = build_claims({"claims": [{"original_claim": span, "shared_subject": "Apollo 11"}
                                        for span in spans]}, [sentence], None, 10)
        self.assertEqual([c["original_claim"] for c in claims], spans)
        self.assertEqual(claims[1]["contextualized_claim"], "Apollo 11 landed at 0.67 degrees north")
        self.assertIn("0.67", claims[1]["search_queries"][0])

    def test_unseparated_launch_manifest_and_orbit_are_checked_as_three_facts(self):
        text = ("Apollo 11 launched from Cape Kennedy on July 16, 1969, carrying Neil Armstrong "
                "and Michael Collins into an initial Earth-orbit of 114 by 116 miles.")
        claims = build_claims({"claims": [{"claim": text, "time_scope": "historical"}]}, [text], None, 10)
        self.assertEqual(len(claims), 3)
        self.assertTrue(all(item["original_claim"] in text for item in claims))
        self.assertIn("July 16, 1969", claims[0]["original_claim"])
        self.assertIn("Apollo 11 carried Neil Armstrong and Michael Collins", claims[1]["contextualized_claim"])
        self.assertIn("Apollo 11 entered an initial Earth-orbit of 114 by 116 miles", claims[2]["contextualized_claim"])

    def test_jupiter_search_uses_neutral_query_and_authority_preferences(self):
        source = "Jupiter is the smallest planet in our solar system."
        item = build_claims({"claims": [{"claim": source}]}, [source], None, 1)[0]
        query = item["search_queries"][0]
        self.assertIn("planet size comparison", query)
        self.assertNotIn("smallest", query)
        tavily = Mock()
        tavily.search.return_value = {"results": []}
        search_evidence(tavily, source, query=query)
        self.assertEqual(tavily.search.call_args.kwargs["include_domains_mode"], "prefer")
        self.assertIn("nasa.gov", tavily.search.call_args.kwargs["include_domains"])

    def test_same_publisher_subdomains_cannot_inflate_independence(self):
        registry = Registry()
        for host, excerpt in (("www.nasa.gov", "The Moon orbits Earth."),
                              ("science.nasa.gov", "Lunar gravity keeps the Moon bound to Earth.")):
            registry.add({"url": f"https://{host}/moon", "snippet": excerpt,
                          "authority_score": 5, "authority_tier": "official_or_government"})
        self.assertEqual(len(registry.rows), 2)
        self.assertEqual(len({row["cluster_id"] for row in registry.rows.values()}), 1)

    def test_confidence_uses_full_cited_evidence_and_independent_publishers(self):
        claim = "The human heart has four chambers."
        item = build_claims({"claims": [{"claim": claim}]}, [claim], None, 1)[0]
        def row(key, cluster, score):
            return {"source_id": key, "cluster_id": cluster, "snippet": claim, "relevant": True,
                    "authority_score": score, "authority_tier": "official_or_government"}
        def citation(key, coverage="full", stance="supports", quote=claim):
            return {"id": key, "quote": quote, "stance": stance, "coverage": coverage}
        data = {"verdict": "Supported", "confidence": "low", "explanation": claim}
        rows = [row("E001", "A", 5), row("E002", "B", 4)]
        self.assertEqual(validate({**data, "citations": [citation("E001")]}, item, rows, {})["confidence"], "medium")
        self.assertEqual(validate({**data, "citations": [citation("E001", None)]}, item, rows, {})["confidence"], "medium")
        self.assertEqual(validate({**data, "citations": [citation("E001"), citation("E002")]},
                                  item, rows, {})["confidence"], "high")
        rows[1]["cluster_id"] = "A"
        self.assertEqual(validate({**data, "citations": [citation("E001"), citation("E002")]},
                                  item, rows, {})["confidence"], "medium")
        self.assertEqual(validate({**data, "citations": [citation("E001", "partial")]},
                                  item, rows, {})["verdict"], "Insufficient Evidence")
        counter = "The human heart has three chambers."
        rows[1]["snippet"] = counter
        result = validate({**data, "citations": [citation("E001"), citation("E002", stance="contradicts", quote=counter)]},
                          item, rows, {})
        self.assertEqual(result["verdict"], "Insufficient Evidence")
        silence = "There is no evidence the human heart has four chambers."
        rows[1]["snippet"] = silence
        result = validate({**data, "verdict": "Contradicted", "explanation": silence,
                           "citations": [citation("E002", stance="contradicts", quote=silence)]}, item, rows, {})
        self.assertEqual(result["verdict"], "Insufficient Evidence")

    def test_same_event_with_a_different_year_can_refute_the_stated_date(self):
        claim = "Apollo 11 landed on the Moon in 1970."
        item = build_claims({"claims": [{"claim": claim, "time_scope": "historical"}]}, [claim], None, 1)[0]
        quote = "Apollo 11 landed on the Moon in 1969."
        evidence = [{"source_id": "E001", "cluster_id": "A", "snippet": quote, "relevant": True,
                     "authority_score": 5, "authority_tier": "official_or_government"}]
        data = {"verdict": "Contradicted", "explanation": quote,
                "citations": [{"id": "E001", "quote": quote, "stance": "contradicts", "coverage": "full"}]}
        self.assertEqual(validate(data, item, evidence, {})["confidence"], "medium")

    @patch("fact_checker._get_clients")
    def test_quick_coverage_and_ambiguous_references_report_without_verdict_guessing(self, clients):
        gemini, tavily = Mock(), Mock()
        clients.return_value = gemini, tavily
        claims = ["It flew in 1969.", "The Moon orbits Earth.", "Earth orbits the Sun.", "Mars has two moons."]
        gemini.models.generate_content.return_value = SimpleNamespace(
            text=json.dumps({"claims": [{"claim": x, "priority": "primary"} for x in claims]}))
        tavily.search.return_value = {"results": []}
        result = self.post("vachan", "fact", value=" ".join(claims)).json
        self.assertEqual(result["extracted"], 4)
        self.assertEqual(len(result["claims"]), 3)
        self.assertIn("Quick scheduled 3 of 4", " ".join(result["limitations"]))
        self.assertEqual([item["verdict"] for item in result["claims"]], ["Insufficient Evidence"] * 3)
        self.assertIn("ambiguous", result["claims"][0]["explanation"])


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
