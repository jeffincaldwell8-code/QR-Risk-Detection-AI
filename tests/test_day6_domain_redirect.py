"""Automated tests for Day 6 Domain Intelligence & SSRF-Safe Redirect Analysis.

All network tests use mocked DNS resolvers and mocked HTTP requesters.
Zero live requests are made to external or phishing websites.
"""

import io
import socket
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import qrcode
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as qcrcl_app
from modules.domain_intelligence import analyze_domain_intelligence
from modules.redirect_analyzer import analyze_redirects


def _public_dns(hostname: str, _port: int):
    """Mock DNS resolver returning a globally routable example IP (no live requests)."""
    return ["93.184.216.34"]


def _private_dns(hostname: str, _port: int):
    """Mock DNS resolver simulating DNS pointing to internal private IP (SSRF)."""
    return ["10.0.0.15"]


def _make_qr_bytes(payload: str) -> io.BytesIO:
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=4,
    )
    qr.add_data(payload)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


class Day6DomainAndRedirectTestCase(unittest.TestCase):
    """Test suite verifying Day 6 domain intelligence, redirect safety, and Flask integration."""

    def setUp(self):
        qcrcl_app.app.config["TESTING"] = True
        self.client = qcrcl_app.app.test_client()
        self.upload_dir = Path(qcrcl_app.app.config["UPLOAD_FOLDER"])
        self.existing_uploads = set(self.upload_dir.iterdir())

    def tearDown(self):
        for item in self.upload_dir.iterdir():
            if item not in self.existing_uploads and item.is_file():
                item.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Domain Intelligence Tests
    # ------------------------------------------------------------------
    def test_normal_domain_intelligence(self):
        res = analyze_domain_intelligence("https://www.example.org/about")
        self.assertEqual(res["domain_analysis_status"], "completed")
        self.assertEqual(res["domain"], "example.org")
        self.assertEqual(res["normalized_hostname"], "www.example.org")
        self.assertEqual(res["indicator_count"], 0)
        self.assertEqual(res["domain_risk_level"], "low")
        self.assertIn("cannot guarantee", res["summary"].lower())

    def test_suspicious_hostname_patterns(self):
        res = analyze_domain_intelligence(
            "http://paypal.secure-check-9911.xkcdqzpr.example.xyz/login.php?next=1"
        )
        names = [i["name"] for i in res["suspicious_indicators"]]
        self.assertEqual(res["domain_analysis_status"], "completed")
        self.assertTrue(res["domain_features"]["brand_impersonation_detected"])
        self.assertIn("Non-HTTPS Scheme", names)
        self.assertIn("Commonly Abused TLD Notice", names)
        self.assertIn("Unusually Long Hostname", names)
        self.assertEqual(res["domain_risk_level"], "high")

    def test_ip_based_url_intelligence(self):
        res = analyze_domain_intelligence("http://192.0.2.45/login")
        names = [i["name"] for i in res["suspicious_indicators"]]
        self.assertTrue(res["domain_features"]["is_ip_address"])
        self.assertIn("IP-Based Destination", names)

    def test_punycode_domain_intelligence(self):
        res = analyze_domain_intelligence("https://xn--pple-43d.com/")
        names = [i["name"] for i in res["suspicious_indicators"]]
        self.assertTrue(res["domain_features"]["is_punycode"])
        self.assertIn("Punycode / IDN Hostname", names)

    def test_url_shortener_detection(self):
        res = analyze_domain_intelligence("https://bit.ly/3example")
        names = [i["name"] for i in res["suspicious_indicators"]]
        self.assertTrue(res["domain_features"]["is_shortener"])
        self.assertIn("URL Shortening Service", names)

    def test_invalid_url_domain_intelligence(self):
        res = analyze_domain_intelligence("http://example.org:99999/test")
        self.assertEqual(res["domain_analysis_status"], "invalid_url")
        self.assertEqual(res["domain_risk_level"], "moderate")

    # ------------------------------------------------------------------
    # Redirect Analyzer Tests (Strictly Mocked — Zero Live Requests)
    # ------------------------------------------------------------------
    def test_redirect_disabled_offline_mode(self):
        res = analyze_redirects("https://example.org", enabled=False)
        self.assertEqual(res["status"], "disabled")
        self.assertFalse(res["enabled"])
        self.assertEqual(res["redirect_count"], 0)

    def test_no_redirect_detection(self):
        def fake_http(method, url, timeout, max_bytes):
            return {"status_code": 200, "location": None}

        res = analyze_redirects(
            "https://example.org/",
            enabled=True,
            dns_resolver=_public_dns,
            http_requester=fake_http,
        )
        self.assertEqual(res["status"], "no_redirect")
        self.assertFalse(res["redirects_detected"])
        self.assertEqual(res["redirect_count"], 0)
        self.assertEqual(res["final_hostname"], "example.org")

    def test_redirect_chain_and_hostname_change(self):
        routes = {
            "https://bit.ly/abc": {"status_code": 301, "location": "https://hop.example.net/step1"},
            "https://hop.example.net/step1": {"status_code": 302, "location": "https://final.example.org/landing"},
            "https://final.example.org/landing": {"status_code": 200, "location": None},
        }

        def fake_http(method, url, timeout, max_bytes):
            return routes[url]

        res = analyze_redirects(
            "https://bit.ly/abc",
            enabled=True,
            dns_resolver=_public_dns,
            http_requester=fake_http,
        )
        self.assertEqual(res["status"], "completed")
        self.assertTrue(res["redirects_detected"])
        self.assertEqual(res["redirect_count"], 2)
        self.assertTrue(res["hostname_changed"])
        self.assertTrue(res["shortener_redirect_detected"])
        self.assertFalse(res["https_downgrade"])
        self.assertEqual(res["original_hostname"], "bit.ly")
        self.assertEqual(res["final_hostname"], "final.example.org")
        self.assertEqual(len(res["redirect_chain"]), 3)

    def test_https_to_http_downgrade_detected(self):
        routes = {
            "https://secure.example.org/start": {"status_code": 302, "location": "http://legacy.example.net/login"},
            "http://legacy.example.net/login": {"status_code": 200, "location": None},
        }

        def fake_http(method, url, timeout, max_bytes):
            return routes[url]

        res = analyze_redirects(
            "https://secure.example.org/start",
            enabled=True,
            dns_resolver=_public_dns,
            http_requester=fake_http,
        )
        self.assertTrue(res["https_downgrade"])
        self.assertTrue(res["hostname_changed"])
        names = [i["name"] for i in res["indicators"]]
        self.assertIn("HTTPS-to-HTTP Downgrade", names)

    def test_excessive_redirect_chain_halted(self):
        def fake_http(method, url, timeout, max_bytes):
            hop_num = int(url.rsplit("/", 1)[1])
            return {"status_code": 302, "location": f"https://example.org/hop/{hop_num + 1}"}

        res = analyze_redirects(
            "https://example.org/hop/0",
            enabled=True,
            max_hops=3,
            dns_resolver=_public_dns,
            http_requester=fake_http,
        )
        self.assertTrue(res["excessive_redirects"])
        self.assertEqual(res["redirect_count"], 3)
        names = [i["name"] for i in res["indicators"]]
        self.assertIn("Excessive Redirect Chain", names)

    def test_timeout_handling_not_marked_malicious(self):
        def fake_timeout(method, url, timeout, max_bytes):
            raise requests.exceptions.Timeout("Timed out")

        res = analyze_redirects(
            "https://example.org/",
            enabled=True,
            dns_resolver=_public_dns,
            http_requester=fake_timeout,
        )
        self.assertEqual(res["status"], "timeout")
        self.assertIn("not automatically", res["summary"].lower())

    def test_unreachable_dns_handled_gracefully(self):
        def failing_dns(host, port):
            raise socket.gaierror("Name resolution failed")

        res = analyze_redirects("https://nonexistent.invalid/", enabled=True, dns_resolver=failing_dns)
        self.assertEqual(res["status"], "unreachable")
        self.assertIn("not automatically", res["summary"].lower())

    def test_unsafe_private_and_metadata_destinations_blocked(self):
        blocked_targets = [
            "http://127.0.0.1/admin",
            "http://localhost:8080/internal",
            "http://10.0.0.5/secret",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://[::1]/",
            "http://[::ffff:127.0.0.1]/",
            "file:///etc/passwd",
            "javascript:alert(1)",
        ]
        for target in blocked_targets:
            res = analyze_redirects(target, enabled=True, dns_resolver=_private_dns)
            self.assertEqual(res["status"], "blocked_for_safety", f"Failed to block: {target}")
            self.assertEqual(res["status_label"], "Analysis unavailable or blocked for safety")

    def test_redirect_hop_to_private_ip_blocked(self):
        routes = {
            "https://public.example.org/go": {"status_code": 302, "location": "http://internal.example.local/secret"},
        }

        def fake_http(method, url, timeout, max_bytes):
            return routes[url]

        res = analyze_redirects(
            "https://public.example.org/go",
            enabled=True,
            dns_resolver=_public_dns,
            http_requester=fake_http,
        )
        self.assertEqual(res["status"], "blocked_for_safety")
        names = [i["name"] for i in res["indicators"]]
        self.assertIn("Unsafe Redirect Hop Blocked", names)

    def test_invalid_url_redirect_analyzer(self):
        res = analyze_redirects("http://example.org:99999/", enabled=True, dns_resolver=_public_dns)
        self.assertEqual(res["status"], "invalid_url")

    # ------------------------------------------------------------------
    # Flask Integration & Missing Model Tests
    # ------------------------------------------------------------------
    def test_flask_integration_domain_intel_and_mocked_redirect(self):
        mock_redirect_out = {
            "status": "completed",
            "status_label": "Redirects Detected",
            "enabled": True,
            "original_url": "https://bit.ly/3example",
            "original_hostname": "bit.ly",
            "final_url": "http://final.example.net/login",
            "final_hostname": "final.example.net",
            "redirects_detected": True,
            "redirect_count": 1,
            "excessive_redirects": False,
            "hostname_changed": True,
            "shortener_redirect_detected": True,
            "https_downgrade": True,
            "redirect_chain": [
                {
                    "hop": 0,
                    "url": "https://bit.ly/3example",
                    "hostname": "bit.ly",
                    "scheme": "https",
                    "status_code": 301,
                    "location": "http://final.example.net/login",
                }
            ],
            "indicators": [
                {
                    "name": "HTTPS-to-HTTP Downgrade",
                    "severity": "high",
                    "detail": "Downgraded from HTTPS to HTTP.",
                }
            ],
            "summary": "Detected 1 redirect hop(s) from 'bit.ly' to 'final.example.net'.",
            "error": None,
        }

        with patch("app.analyze_redirects", return_value=mock_redirect_out):
            resp = self.client.post(
                "/scan",
                data={
                    "qr_image": (_make_qr_bytes("https://bit.ly/3example"), "short.png"),
                    "check_redirects": "1",
                },
                content_type="multipart/form-data",
            )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Domain Intelligence &amp; Redirect Analysis", resp.data)
        self.assertIn(b"HTTPS Downgrade Warning", resp.data)
        self.assertIn(b"Hostname Change Warning", resp.data)
        self.assertIn(b"final.example.net", resp.data)
        self.assertNotIn(b'href="http://final.example.net/login"', resp.data)

    def test_flask_api_works_if_ml_model_missing(self):
        fake_predictor = type(
            "MissingPredictor",
            (),
            {
                "loaded": False,
                "get_status": lambda self: {
                    "loaded": False,
                    "model_name": None,
                    "model_version": None,
                    "training_date": None,
                    "feature_count": 0,
                    "error": "Model file missing",
                },
                "predict_url": lambda self, url, extracted_features=None: {
                    "available": False,
                    "predicted_class": None,
                    "predicted_label": "Unavailable",
                    "phishing_probability": None,
                    "benign_probability": None,
                    "ml_risk_level": "info",
                    "model_name": None,
                    "model_version": None,
                    "probability_note": "No trained ML model loaded.",
                    "warning": "Automated analysis cannot guarantee website safety.",
                    "error": "Model file missing",
                },
            },
        )()

        with patch("app.get_predictor", return_value=fake_predictor):
            resp = self.client.post(
                "/api/scan",
                data={"qr_image": (_make_qr_bytes("https://www.example.org"), "safe.png")},
                content_type="multipart/form-data",
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()["data"]
        self.assertFalse(data["ml_prediction"]["available"])
        self.assertEqual(data["domain_intelligence"]["domain_analysis_status"], "completed")
        self.assertEqual(data["redirect_analysis"]["status"], "disabled")


if __name__ == "__main__":
    unittest.main()
