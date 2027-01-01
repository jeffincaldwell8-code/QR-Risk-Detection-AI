"""Automated tests for Day 10 Advanced Explainable Risk Intelligence Dashboard.

All mock dictionaries below are strictly synthetic test data (not real scan results).

Covers:
    - Unified risk explanation generation
    - Missing / unavailable module results (never assumed safe)
    - QCRCL explanation & influencing features extraction
    - Non-averaging, deduplicated evidence aggregation
    - Risk classification (Low / Moderate / High / Critical / Non-URL)
    - Sanitized JSON & valid PDF report generation (no leaked secrets/paths)
    - Flask dashboard integration & /api/report/{json,pdf} downloads
"""

import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf
import qrcode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as qcrcl_app
from modules.report_generator import (
    build_sanitized_report,
    generate_json_report_bytes,
    generate_pdf_report_bytes,
)
from modules.risk_explainer import build_unified_risk_intelligence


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


def _mock_high_risk_inputs():
    """Controlled mock module outputs (TEST DATA ONLY)."""
    validation = {"content_type": "url", "is_valid_url": True, "raw_content": "http://192.0.2.10/login"}
    url_features = {
        "security_features": {"uses_https": False, "is_ip_address": True},
        "domain_features": {"brand_impersonation": {"detected": False}},
    }
    url_analysis = {
        "is_url_scored": True,
        "risk_score": 42,
        "classification": "Moderate Risk",
        "risk_level": "moderate",
        "indicator_count": 3,
        "indicators": [
            {"name": "IP Address-Based Destination", "severity": "moderate", "explanation": "Raw IP used."},
            {"name": "Unencrypted HTTP Protocol", "severity": "low", "explanation": "Uses HTTP."},
        ],
    }
    ml_prediction = {
        "available": True,
        "predicted_label": "Phishing",
        "phishing_probability": 0.94,
        "ml_risk_level": "high",
    }
    domain_intel = {
        "domain_analysis_status": "completed",
        "domain": "192.0.2.10",
        "normalized_hostname": "192.0.2.10",
        "domain_risk_level": "moderate",
        "indicator_count": 2,
        "suspicious_indicators": [
            {"name": "IP-Based Destination", "severity": "moderate", "detail": "Direct IP host."},
            {"name": "Non-HTTPS Scheme", "severity": "low", "detail": "Plain HTTP."},
        ],
    }
    redirect_analysis = {
        "enabled": True,
        "status": "completed",
        "status_label": "Redirects Detected",
        "redirect_count": 2,
        "hostname_changed": True,
        "https_downgrade": True,
        "excessive_redirects": False,
        "shortener_redirect_detected": False,
        "indicators": [
            {"name": "HTTPS-to-HTTP Downgrade", "severity": "high", "detail": "Dropped HTTPS to HTTP."}
        ],
    }
    website_content = {
        "analysis_status": "Completed",
        "status_code": "completed",
        "website_title": "Urgent Bank Login",
        "meta_description": "Enter password now",
        "form_count": 1,
        "password_fields": 1,
        "external_form_actions": 1,
        "suspicious_indicators": [
            {"name": "External Form Submission Target", "severity": "high", "detail": "Posts externally."},
            {"name": "Password Form on Suspicious/Unusual Destination", "severity": "high", "detail": "Password field."},
        ],
    }
    qcrcl = {
        "context": {"context_available": True, "context_source": "manual_input", "context_text": "Scan to register for a college event"},
        "context_purpose": {"detected_purpose": "Event registration"},
        "destination_purpose": {
            "detected_purpose": "Banking",
            "website_available": True,
            "behavior_indicators": ["password_field", "external_form_action"],
        },
        "consistency": {
            "consistency_status": "Potential Context-Route Mismatch",
            "consistency_score": 15,
            "disclaimer": "Mismatch is not automatic proof of phishing.",
        },
        "ml_consistency": {
            "available": True,
            "predicted_class": 0,
            "predicted_label": "Inconsistent (Mismatch)",
            "consistent_probability": 0.08,
        },
        "explanation": {
            "explanations": ["The advertised purpose and detected destination purpose appear inconsistent."]
        },
    }
    return validation, url_analysis, ml_prediction, domain_intel, redirect_analysis, website_content, qcrcl, url_features


class Day10DashboardTestCase(unittest.TestCase):
    """Test suite verifying Day 10 unified explainability, reports, and Flask UI."""

    def setUp(self):
        qcrcl_app.app.config["TESTING"] = True
        self.client = qcrcl_app.app.test_client()
        self.upload_dir = Path(qcrcl_app.app.config["UPLOAD_FOLDER"])
        self.existing_uploads = set(self.upload_dir.iterdir())

    def tearDown(self):
        for item in self.upload_dir.iterdir():
            if item not in self.existing_uploads and item.is_file():
                item.unlink(missing_ok=True)

    def test_unified_risk_aggregation_and_deduplication(self):
        val, rules, ml, dom, redir, web, qcrcl, feats = _mock_high_risk_inputs()
        uni = build_unified_risk_intelligence(val, rules, ml, dom, redir, web, qcrcl, feats)

        # Deduplicated keys: ip_host and non_https appear only once.
        keys = [i["key"] for i in uni["suspicious_indicators"]]
        self.assertEqual(keys.count("ip_host"), 1)
        self.assertEqual(keys.count("non_https"), 1)

        # Non-averaging synthesis: 42 + 15(ML) + 18(downgrade) + 18(ext form) + 15(pwd) + 16(QCRCL agree) -> capped at 100
        self.assertEqual(uni["unified_risk_score"], 100)
        self.assertEqual(uni["main_risk_classification"], "Critical Risk")
        self.assertEqual(len(uni["module_findings"]), 5)
        self.assertEqual(len(uni["evidence_breakdown"]), 5)
        self.assertTrue(len(uni["qcrcl_influencing_features"]) > 0)
        self.assertIn("inconsistent", uni["context_route_explanation"].lower())
        self.assertTrue(any("do not open" in a.lower() for a in uni["recommended_actions"]))

    def test_missing_modules_reported_not_assumed_safe(self):
        uni = build_unified_risk_intelligence(
            validation={"content_type": "url", "is_valid_url": True, "raw_content": "https://www.example.org"},
            url_analysis={"is_url_scored": True, "risk_score": 0, "classification": "Low Risk", "risk_level": "low", "indicators": []},
            ml_prediction={"available": False, "predicted_label": "Unavailable", "error": "Missing model"},
            domain_intelligence={"domain_analysis_status": "invalid_url"},
            redirect_analysis={"enabled": False, "status": "disabled", "status_label": "Not Run"},
            website_content={"status_code": "disabled", "analysis_status": "Not Run"},
            qcrcl={"context": {"context_available": False}, "consistency": {"consistency_status": "Context Unavailable"}},
        )
        self.assertEqual(uni["unified_risk_score"], 0)
        self.assertEqual(uni["main_risk_classification"], "Low Risk")
        self.assertGreaterEqual(len(uni["missing_or_inconclusive"]), 4)
        self.assertTrue(any("does not guarantee" in lim.lower() for lim in uni["limitations"]))
        self.assertTrue(any(row["missing"] for row in uni["evidence_breakdown"]))

    def test_sanitized_json_and_pdf_report_generation(self):
        mock_scan = {
            "scan_id": "TEST123456",
            "timestamp": "2027-01-01 12:00:00 UTC",
            "secret_key": "SHOULD_NOT_LEAK",
            "file_info": {"stored_filename": "secret_path.png"},
            "validation": {"raw_content": "https://www.example.org", "content_type_label": "Web URL"},
            "ml_prediction": {"available": True, "model_name": "TestModel", "predicted_label": "Benign", "phishing_probability": 0.02},
            "analysis": {"risk_score": 0, "classification": "Low Risk", "indicator_count": 0},
            "domain_intelligence": {"domain_analysis_status": "completed", "domain": "example.org", "normalized_hostname": "www.example.org", "domain_risk_level": "low", "indicator_count": 0},
            "redirect_analysis": {"status_label": "Not Run", "redirect_count": 0},
            "website_content": {"analysis_status": "Not Run"},
            "qcrcl": {"context": {"context_source": "none"}, "context_purpose": {"detected_purpose": "Unknown purpose"}, "destination_purpose": {"detected_purpose": "Unknown purpose"}, "consistency": {"consistency_status": "Context Unavailable", "consistency_score": None}, "ml_consistency": {"predicted_label": "Insufficient Evidence"}},
            "risk_intelligence": {
                "main_risk_classification": "Low Risk",
                "risk_level": "low",
                "unified_risk_score": 0,
                "aggregation_methodology": "Non-averaging synthesis.",
                "context_route_explanation": "No readable context available.",
                "suspicious_indicators": [],
                "positive_safety_indicators": ["URL uses HTTPS."],
                "recommended_actions": ["Verify destination manually."],
                "missing_or_inconclusive": ["Redirect check skipped."],
                "limitations": ["Cannot detect every malicious QR code."],
            },
        }
        sanitized = build_sanitized_report(mock_scan)
        self.assertNotIn("secret_key", sanitized)
        self.assertNotIn("file_info", sanitized)

        json_bytes = generate_json_report_bytes(sanitized)
        self.assertNotIn(b"SHOULD_NOT_LEAK", json_bytes)
        parsed = json.loads(json_bytes.decode("utf-8"))
        self.assertEqual(parsed["scan_id"], "TEST123456")

        pdf_bytes = generate_pdf_report_bytes(sanitized)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        full_text = "\n".join(page.get_text() for page in doc)
        doc.close()
        self.assertIn("TEST123456", full_text)
        self.assertIn("QCRCL", full_text)
        self.assertNotIn("SHOULD_NOT_LEAK", full_text)

    def test_flask_dashboard_and_report_download_endpoints(self):
        resp = self.client.post(
            "/scan",
            data={
                "qr_image": (_make_qr_bytes("https://www.example.org"), "d10.png"),
                "manual_context": "Scan to view the event schedule.",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Unified Risk Intelligence Summary", resp.data)
        self.assertIn(b"Risk Evidence Breakdown", resp.data)
        self.assertIn(b"Download PDF Report", resp.data)
        self.assertIn(b"Download Sanitized JSON", resp.data)
        self.assertIn(b"QCRCL Features Influencing Consistency", resp.data)

        # Fetch JSON via /api/scan then test /api/report/json and /api/report/pdf
        api_resp = self.client.post(
            "/api/scan",
            data={"qr_image": (_make_qr_bytes("https://www.example.org"), "d10_api.png")},
            content_type="multipart/form-data",
        )
        payload = api_resp.get_json()["data"]
        self.assertIn("risk_intelligence", payload)

        dl_json = self.client.post("/api/report/json", json=payload)
        self.assertEqual(dl_json.status_code, 200)
        self.assertIn("application/json", dl_json.content_type)
        self.assertIn("attachment;", dl_json.headers.get("Content-Disposition", ""))

        dl_pdf = self.client.post("/api/report/pdf", json=payload)
        self.assertEqual(dl_pdf.status_code, 200)
        self.assertIn("application/pdf", dl_pdf.content_type)
        self.assertTrue(dl_pdf.data.startswith(b"%PDF"))

        bad_fmt = self.client.post("/api/report/exe", json=payload)
        self.assertEqual(bad_fmt.status_code, 400)


if __name__ == "__main__":
    unittest.main()
