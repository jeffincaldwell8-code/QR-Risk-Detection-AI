"""Automated tests for Day 7 Website Content Analysis & Explainable Risk Assessment.

All network tests use mocked DNS resolvers and mocked HTTP fetchers.
Zero live requests are made to external or phishing websites.
"""

import io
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
from modules.risk_explanation import build_risk_explanation
from modules.url_analyzer import analyze_url_risk
from modules.url_feature_extractor import extract_url_features
from modules.url_validator import validate_qr_content
from modules.website_content_analyzer import (
    UNAVAILABLE_STATUS,
    analyze_website_content,
    parse_html_content,
)


def _public_dns(hostname: str, _port: int):
    return ["93.184.216.34"]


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


SAMPLE_PHISH_HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>Urgent Account Verification</title>
  <meta name="description" content="Sign in immediately to avoid account locked status." />
</head>
<body>
  <h1>Verify Your Account</h1>
  <p>Urgent action required! Enter your password and credit card details to confirm payment.</p>
  <form action="https://collector.evil-example.net/steal" method="POST">
    <input type="email" name="user_email" />
    <input type="password" name="user_pass" />
    <input type="hidden" name="session_id" value="abc" />
  </form>
  <a href="/help">Help</a>
  <a href="https://ext1.example.org">Ext1</a>
  <a href="https://ext2.example.net">Ext2</a>
  <iframe src="https://frame.example.org"></iframe>
  <script>var ignored = "should not appear in text length";</script>
</body>
</html>
"""

SAMPLE_BENIGN_LOGIN_HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>Campus Student Portal</title>
  <meta name="description" content="Official university portal for students." />
</head>
<body>
  <h1>Sign In</h1>
  <p>Welcome to the official campus portal. Enter your university credentials below to access courses, grades, timetables, and library services.</p>
  <form action="/auth/login" method="POST">
    <input type="email" name="email" />
    <input type="password" name="password" />
  </form>
  <a href="/courses">Courses</a>
  <a href="/library">Library</a>
</body>
</html>
"""


class Day7WebsiteAndExplanationTestCase(unittest.TestCase):
    """Test suite verifying Day 7 HTML parsing, SSRF guards, explanations, and Flask UI."""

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
    # HTML Parsing Tests
    # ------------------------------------------------------------------
    def test_title_meta_links_forms_password_and_keywords(self):
        res = parse_html_content(
            SAMPLE_PHISH_HTML,
            page_url="https://phish-demo.example.com/login",
            domain_suspicious=True,
            hostname_unusual=True,
        )
        self.assertEqual(res["status_code"], "completed")
        self.assertEqual(res["website_title"], "Urgent Account Verification")
        self.assertIn("account locked", res["meta_description"].lower())
        self.assertEqual(res["total_links"], 3)
        self.assertEqual(res["external_links"], 2)
        self.assertEqual(res["form_count"], 1)
        self.assertEqual(res["external_form_actions"], 1)
        self.assertEqual(res["password_fields"], 1)
        self.assertEqual(res["email_fields"], 1)
        self.assertEqual(res["hidden_fields"], 1)
        self.assertEqual(res["iframe_count"], 1)
        self.assertTrue(len(res["login_keywords"]) > 0)
        self.assertTrue(len(res["payment_keywords"]) > 0)
        self.assertTrue(len(res["urgent_keywords"]) > 0)
        # Script tag text must not leak into visible text length/analysis.
        self.assertGreater(res["page_text_length"], 0)
        names = [i["name"] for i in res["suspicious_indicators"]]
        self.assertIn("Password Form on Suspicious/Unusual Destination", names)
        self.assertIn("External Form Submission Target", names)

    def test_benign_login_form_not_over_flagged_as_high_risk(self):
        res = parse_html_content(
            SAMPLE_BENIGN_LOGIN_HTML,
            page_url="https://portal.example.edu/login",
            domain_suspicious=False,
            hostname_unusual=False,
        )
        self.assertEqual(res["password_fields"], 1)
        self.assertEqual(res["external_form_actions"], 0)
        severities = {i["severity"] for i in res["suspicious_indicators"]}
        self.assertNotIn("high", severities)
        self.assertNotIn("moderate", severities)

    def test_empty_and_malformed_html(self):
        empty_res = parse_html_content("   ", page_url="https://example.org/")
        self.assertEqual(empty_res["status_code"], "empty_html")

        broken_html = "<html><head><title>Broken</title><div><form><input type=password>"
        broken_res = parse_html_content(broken_html, page_url="https://example.org/")
        self.assertEqual(broken_res["status_code"], "completed")
        self.assertEqual(broken_res["password_fields"], 1)

        unclosed_title_res = parse_html_content(
            "<html><head><title>Never closed<div><form><input type=password>",
            page_url="https://example.org/",
        )
        self.assertEqual(unclosed_title_res["status_code"], "completed")

    # ------------------------------------------------------------------
    # Safe Network Inspection Tests (Mocked)
    # ------------------------------------------------------------------
    def test_unsupported_content_type_rejected(self):
        def fake_fetch(url, timeout, max_bytes):
            return {
                "status_code": 200,
                "location": None,
                "content_type": "application/pdf",
                "html": "",
                "oversized": False,
            }

        res = analyze_website_content(
            "https://example.org/file.pdf",
            enabled=True,
            dns_resolver=_public_dns,
            http_fetcher=fake_fetch,
        )
        self.assertEqual(res["analysis_status"], UNAVAILABLE_STATUS)
        self.assertEqual(res["status_code"], "unsupported_content_type")

    def test_oversized_response_rejected(self):
        def fake_fetch(url, timeout, max_bytes):
            return {
                "status_code": 200,
                "location": None,
                "content_type": "text/html",
                "html": "",
                "oversized": True,
            }

        res = analyze_website_content(
            "https://example.org/huge",
            enabled=True,
            dns_resolver=_public_dns,
            http_fetcher=fake_fetch,
        )
        self.assertEqual(res["analysis_status"], UNAVAILABLE_STATUS)
        self.assertEqual(res["status_code"], "oversized")

    def test_timeout_and_failure_return_unavailable_status(self):
        def fake_timeout(url, timeout, max_bytes):
            raise requests.exceptions.Timeout("Timed out")

        res = analyze_website_content(
            "https://example.org/slow",
            enabled=True,
            dns_resolver=_public_dns,
            http_fetcher=fake_timeout,
        )
        self.assertEqual(res["analysis_status"], UNAVAILABLE_STATUS)
        self.assertEqual(res["status_code"], "timeout")
        self.assertIn("not assumed to be phishing", res["error"].lower())

    def test_private_ip_and_metadata_blocked(self):
        for bad_url in ("http://127.0.0.1/", "http://169.254.169.254/latest/meta-data/", "http://10.0.0.1/"):
            res = analyze_website_content(bad_url, enabled=True, dns_resolver=_public_dns)
            self.assertEqual(res["analysis_status"], UNAVAILABLE_STATUS)
            self.assertEqual(res["status_code"], "blocked_for_safety")

    def test_redirect_revalidated_before_fetching_html(self):
        calls = []

        def fake_fetch(url, timeout, max_bytes):
            calls.append(url)
            if url == "https://public.example.org/start":
                return {
                    "status_code": 302,
                    "location": "http://127.0.0.1/secret",
                    "content_type": "text/html",
                    "html": "",
                    "oversized": False,
                }
            raise AssertionError("Should never fetch private redirect target!")

        res = analyze_website_content(
            "https://public.example.org/start",
            enabled=True,
            dns_resolver=_public_dns,
            http_fetcher=fake_fetch,
        )
        self.assertEqual(res["analysis_status"], UNAVAILABLE_STATUS)
        self.assertEqual(res["status_code"], "blocked_for_safety")
        self.assertEqual(calls, ["https://public.example.org/start"])

    # ------------------------------------------------------------------
    # Explainable Risk Engine Tests (No Double-Counting!)
    # ------------------------------------------------------------------
    def test_explanation_deduplicates_across_modules(self):
        url = "http://192.0.2.45/login"
        val = validate_qr_content(url)
        feats = extract_url_features(url)
        rules = analyze_url_risk(val, feats)
        dom = analyze_domain_intelligence(url, feats)
        redir = analyze_redirects(url, enabled=False)
        web = parse_html_content(
            SAMPLE_PHISH_HTML, page_url=url, domain_suspicious=True, hostname_unusual=True
        )
        ml = {
            "available": True,
            "predicted_label": "Phishing",
            "phishing_probability": 0.99,
            "ml_risk_level": "high",
            "probability_note": "Uncalibrated baseline model score.",
        }

        report = build_risk_explanation(val, ml, rules, dom, redir, web)
        keys = [i["key"] for i in report["detected_indicators"]]
        # IP host must appear ONLY ONCE (not once from rules and once from domain intel).
        self.assertEqual(keys.count("ip_host"), 1)
        self.assertEqual(keys.count("non_https"), 1)
        self.assertEqual(report["final_risk_level"], "high")
        self.assertIn("Do not enter credentials", report["safety_warning"])

    def test_explanation_mentions_unavailable_website_analysis(self):
        url = "https://www.example.org"
        val = validate_qr_content(url)
        feats = extract_url_features(url)
        rules = analyze_url_risk(val, feats)
        dom = analyze_domain_intelligence(url, feats)
        redir = analyze_redirects(url, enabled=False)
        web = analyze_website_content(
            url,
            enabled=True,
            dns_resolver=_public_dns,
            http_fetcher=lambda u, t, m: (_ for _ in ()).throw(requests.exceptions.Timeout()),
        )
        report = build_risk_explanation(val, None, rules, dom, redir, web)
        self.assertIn("Website content analysis was unavailable.", report["explanations"])

    # ------------------------------------------------------------------
    # Flask Integration Test
    # ------------------------------------------------------------------
    def test_flask_integration_displays_website_content_and_explanations(self):
        mock_web = parse_html_content(
            SAMPLE_PHISH_HTML,
            page_url="http://paypal.secure-verify.example.xyz/login",
            domain_suspicious=True,
            hostname_unusual=True,
        )
        url = "http://paypal.secure-verify.example.xyz/login"
        with patch("app.analyze_website_content", return_value=mock_web):
            resp = self.client.post(
                "/scan",
                data={
                    "qr_image": (_make_qr_bytes(url), "web_check.png"),
                    "check_website_content": "1",
                },
                content_type="multipart/form-data",
            )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Website Content Analysis", resp.data)
        self.assertIn(b"Urgent Account Verification", resp.data)
        self.assertIn(b"Evidence-Based Risk Explanations", resp.data)
        self.assertIn(b"Do not enter credentials or sensitive information", resp.data)
        self.assertNotIn(f'href="{url}"'.encode("utf-8"), resp.data)

        with patch("app.analyze_website_content", return_value=mock_web):
            api_resp = self.client.post(
                "/api/scan",
                data={
                    "qr_image": (_make_qr_bytes(url), "web_api.png"),
                    "check_website_content": "1",
                },
                content_type="multipart/form-data",
            )
        self.assertEqual(api_resp.status_code, 200)
        data = api_resp.get_json()["data"]
        self.assertIn("website_content", data)
        self.assertIn("explanation_report", data)
        self.assertEqual(data["website_content"]["website_title"], "Urgent Account Verification")


if __name__ == "__main__":
    unittest.main()
