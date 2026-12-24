"""Automated unit and integration tests for QCRCL Day 2.

Covers all 10 requested scenarios plus domain parsing (tldextract PSL),
brand impersonation heuristics, URL encoding obfuscation, and full Flask
QR-decode -> feature-extract -> analyze integration.
"""

import io
import sys
import unittest
from pathlib import Path

import qrcode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as qcrcl_app
from modules.url_analyzer import analyze_url_risk
from modules.url_feature_extractor import extract_url_features
from modules.url_validator import validate_qr_content


def _make_qr_bytes(payload: str, fmt: str = "PNG") -> io.BytesIO:
    """Generate an in-memory QR code image for safe integration testing."""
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
    img.save(buf, format=fmt)
    buf.seek(0)
    return buf


def _run_url_analysis(url: str):
    validation = validate_qr_content(url)
    features = extract_url_features(url)
    analysis = analyze_url_risk(validation, features)
    return validation, features, analysis


class Day2QCRCLTestCase(unittest.TestCase):
    """Test suite verifying Day 2 feature extraction, scoring, and integration."""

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
    # 10 Required Test Cases
    # ------------------------------------------------------------------
    def test_01_normal_https_website(self):
        url = "https://www.example.org/research/qcrcl?tab=overview#summary"
        _, features, analysis = _run_url_analysis(url)
        self.assertTrue(features["is_parseable"])
        self.assertTrue(features["security_features"]["uses_https"])
        self.assertEqual(features["basic_features"]["path_segment_count"], 2)
        self.assertEqual(features["basic_features"]["query_param_count"], 1)
        self.assertTrue(features["basic_features"]["has_fragment"])
        self.assertEqual(features["domain_features"]["registered_domain"], "example.org")
        self.assertEqual(features["domain_features"]["public_suffix"], "org")
        self.assertEqual(analysis["risk_score"], 0)
        self.assertEqual(analysis["classification"], "Low Risk")
        self.assertFalse(analysis["is_ai_model"])
        # Must explicitly state zero flags does not prove safety.
        self.assertIn("does NOT prove", analysis["confidence"]["reason"])

    def test_02_http_website_stays_low_risk_alone(self):
        url = "http://example.edu/department/notices"
        _, features, analysis = _run_url_analysis(url)
        self.assertFalse(features["security_features"]["uses_https"])
        # HTTP alone should NOT falsely escalate to High/Critical Risk.
        self.assertLess(analysis["risk_score"], 30)
        self.assertEqual(analysis["classification"], "Low Risk")

    def test_03_ip_address_url(self):
        url = "http://192.0.2.45:8080/portal/login"
        _, features, analysis = _run_url_analysis(url)
        self.assertTrue(features["security_features"]["is_ip_address"])
        self.assertEqual(features["security_features"]["ip_version"], "IPv4")
        self.assertTrue(features["security_features"]["uses_non_standard_port"])
        self.assertGreaterEqual(analysis["risk_score"], 45)
        self.assertIn(analysis["classification"], ("Moderate Risk", "High Risk", "Critical Risk"))

    def test_04_suspicious_keywords_url(self):
        url = "https://example.net/account/login/verify-password/update"
        _, features, analysis = _run_url_analysis(url)
        kws = features["security_features"]["suspicious_keywords"]
        for expected in ("account", "login", "verify", "password", "update"):
            self.assertIn(expected, kws)
        self.assertGreaterEqual(features["security_features"]["keyword_count"], 5)
        self.assertGreaterEqual(analysis["risk_score"], 20)

    def test_05_excessive_subdomains_not_automatically_malicious(self):
        url = "https://a.b.c.d.e.example.org/docs"
        _, features, analysis = _run_url_analysis(url)
        self.assertEqual(features["basic_features"]["subdomain_count"], 5)
        self.assertEqual(features["domain_features"]["registered_domain"], "example.org")
        # Excessive subdomains alone on clean HTTPS should stay Low Risk.
        self.assertLess(analysis["risk_score"], 30)
        self.assertEqual(analysis["classification"], "Low Risk")

    def test_06_at_symbol_authority_trick(self):
        url = "https://trusted.example.com@malicious.example.net/signin"
        _, features, analysis = _run_url_analysis(url)
        self.assertTrue(features["security_features"]["at_in_authority"])
        self.assertEqual(features["domain_features"]["registered_domain"], "example.net")
        self.assertGreaterEqual(analysis["risk_score"], 30)
        names = [i["name"] for i in analysis["indicators"]]
        self.assertIn("Embedded '@' Authority Trick", names)

    def test_07_extremely_long_url(self):
        url = "https://example.org/search/" + ("a" * 210) + "?q=test&lang=en"
        _, features, analysis = _run_url_analysis(url)
        self.assertGreater(features["basic_features"]["url_length"], 220)
        self.assertEqual(features["basic_features"]["query_param_count"], 2)
        names = [i["name"] for i in analysis["indicators"]]
        self.assertIn("Extremely Long URL", names)
        # Long URL alone should NOT jump to High/Critical Risk.
        self.assertLess(analysis["risk_score"], 30)

    def test_08_invalid_url_bad_port(self):
        url = "http://example.org:99999/login"
        validation, features, analysis = _run_url_analysis(url)
        self.assertFalse(validation["is_valid_url"])
        self.assertFalse(features["is_parseable"])
        self.assertGreaterEqual(analysis["risk_score"], 25)
        names = [i["name"] for i in analysis["indicators"]]
        self.assertIn("Invalid or Malformed URL Syntax", names)

    def test_09_malformed_qr_content_unsafe_scheme(self):
        payload = "javascript:alert('test')"
        resp = self.client.post(
            "/api/scan",
            data={"qr_image": (_make_qr_bytes(payload), "bad_scheme.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()["data"]
        self.assertEqual(data["validation"]["content_type"], "unsafe_scheme")
        self.assertEqual(data["analysis"]["classification"], "Critical Risk")
        self.assertGreaterEqual(data["analysis"]["risk_score"], 80)

    def test_10_plain_text_qr_instead_of_url(self):
        payload = "Conference Hall B — Room 204, 10:00 AM"
        resp = self.client.post(
            "/api/scan",
            data={"qr_image": (_make_qr_bytes(payload), "plain.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()["data"]
        self.assertIsNone(data["features"])
        self.assertFalse(data["analysis"]["is_url_scored"])
        self.assertIsNone(data["analysis"]["risk_score"])
        self.assertEqual(data["analysis"]["classification"], "Informational (Non-URL)")

    # ------------------------------------------------------------------
    # Additional Day 2 Domain, Brand, Encoding & UI Integration Tests
    # ------------------------------------------------------------------
    def test_multi_part_public_suffix_extraction(self):
        url = "https://portal.student.karunya.edu.in/login"
        _, features, _ = _run_url_analysis(url)
        dom = features["domain_features"]
        self.assertEqual(dom["public_suffix"], "edu.in")
        self.assertEqual(dom["registered_domain"], "karunya.edu.in")
        self.assertEqual(dom["subdomain"], "portal.student")

    def test_official_brand_domain_not_flagged_as_impersonation(self):
        url = "https://accounts.google.com/signin"
        _, features, _ = _run_url_analysis(url)
        self.assertFalse(features["domain_features"]["brand_impersonation"]["detected"])

    def test_brand_impersonation_and_homoglyph_detected(self):
        url = "http://paypal.secure-verify.example.xyz/login/update"
        _, features, analysis = _run_url_analysis(url)
        brand = features["domain_features"]["brand_impersonation"]
        self.assertTrue(brand["detected"])
        self.assertEqual(brand["suspected_brands"][0]["brand"], "paypal")
        self.assertGreaterEqual(analysis["risk_score"], 60)

        typo_url = "https://paypa1.example-check.net/login"
        _, typo_feat, _ = _run_url_analysis(typo_url)
        self.assertFalse(typo_feat["domain_features"]["brand_impersonation"]["detected"])

        homoglyph_url = "http://paypa1.com/login"
        _, hg_feat, hg_analysis = _run_url_analysis(homoglyph_url)
        self.assertTrue(hg_feat["domain_features"]["brand_impersonation"]["detected"])
        self.assertGreaterEqual(hg_analysis["risk_score"], 50)

    def test_suspicious_encoding_detected(self):
        url = "https://example.org/redirect%2f%2fnext%2520page%40fake"
        _, features, analysis = _run_url_analysis(url)
        self.assertTrue(features["security_features"]["has_suspicious_encoding"])
        names = [i["name"] for i in analysis["indicators"]]
        self.assertIn("Suspicious URL Encoding", names)

    def test_html_result_displays_day2_sections_safely(self):
        url = "http://paypal.verify-account.example.org:8443/login?next=1#top"
        resp = self.client.post(
            "/scan",
            data={"qr_image": (_make_qr_bytes(url), "phish_sim.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"URL Feature Extraction Summary", resp.data)
        self.assertIn(b"Preliminary Risk Score", resp.data)
        self.assertIn(b"example.org", resp.data)
        self.assertIn(b"Possible Brand Impersonation", resp.data)
        self.assertIn(b"Provisional", resp.data)
        # Ensure URL is NEVER made clickable.
        self.assertNotIn(f'href="{url}"'.encode("utf-8"), resp.data)


if __name__ == "__main__":
    unittest.main()
