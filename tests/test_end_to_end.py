"""Day 11 End-to-End Pipeline, Failure Handling, Security & QCRCL Evaluation Tests.

All URLs use RFC 2606 reserved domains (.example / .example.org / .example.edu)
or RFC 5737 documentation IPs (192.0.2.x). Network requests are strictly mocked.
Clearly distinguishes synthetic and manual test cases — zero fake real-world data.
"""

import io
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import qrcode
import requests
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as qcrcl_app
from modules.ml_predictor import PhishingURLPredictor
from modules.qcrcl_evaluator import (
    build_controlled_test_collection,
    evaluate_on_day9_test_split,
    evaluate_qcrcl_module,
)
from modules.qcrcl_predictor import QCRCLConsistencyPredictor
from modules.redirect_analyzer import analyze_redirects, validate_safe_target_url
from modules.website_content_analyzer import UNAVAILABLE_STATUS, analyze_website_content


def _make_qr_bytes(payload: str, fmt: str = "PNG") -> io.BytesIO:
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


def _make_blank_png() -> io.BytesIO:
    img = Image.new("RGB", (200, 200), color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _public_dns(_host: str, _port: int):
    return ["93.184.216.34"]


class Day11EndToEndTestCase(unittest.TestCase):
    """Comprehensive 10-stage workflow, security, failure & QCRCL evaluation tests."""

    def setUp(self):
        qcrcl_app.app.config["TESTING"] = True
        self.client = qcrcl_app.app.test_client()
        self.upload_dir = Path(qcrcl_app.app.config["UPLOAD_FOLDER"])
        self.existing_uploads = set(self.upload_dir.iterdir())

    def tearDown(self):
        for item in self.upload_dir.iterdir():
            if item not in self.existing_uploads and item.is_file():
                item.unlink(missing_ok=True)

    def test_full_10_stage_pipeline_all_required_scenarios(self):
        """Run all 10 required QR security scenarios through /api/scan."""
        scenarios = [
            ("normal_website", "https://www.university.example.edu", "Scan for university courses and lectures."),
            ("suspicious_url", "http://192.0.2.10/login/verify-account?update=1", "Scan for event schedule."),
            ("url_shortener", "https://bit.ly/3xAmPlE", "Scan to register for seminar."),
            ("misleading_destination", "https://paypal-secure-verify.login-check.example.com/account", "Scan for picnic brochure."),
            ("unusual_params", "https://portal.example.org/go?next=https%3A%2F%2Fother.example&token=1234567890", "Scan for event registration."),
            ("legit_ctx_susp_dest", "https://www.workshop-info.example.org/docs", "Scan to view robotics workshop schedule."),
            ("matching_ctx_dest", "https://events.college.example.edu/register", "Scan to register for the college event."),
            ("insufficient_context", "https://www.example.org", ""),
            ("non_url_text", "ROOM-204-LAB-INFO", "Lab room label info."),
        ]

        for name, payload, ctx in scenarios:
            with self.subTest(scenario=name):
                resp = self.client.post(
                    "/api/scan",
                    data={
                        "qr_image": (_make_qr_bytes(payload), f"{name}.png"),
                        "manual_context": ctx,
                    },
                    content_type="multipart/form-data",
                )
                self.assertEqual(resp.status_code, 200)
                body = resp.get_json()
                self.assertTrue(body["success"])
                data = body["data"]
                # Verify all 10 pipeline outputs exist and communicate cleanly.
                for key in (
                    "decode", "validation", "analysis", "ml_prediction",
                    "domain_intelligence", "redirect_analysis", "website_content",
                    "qcrcl", "risk_intelligence", "module_execution_status",
                ):
                    self.assertIn(key, data)
                self.assertEqual(len(data["module_execution_status"]), 10)
                self.assertEqual(data["decode"]["decoded_text"], payload)

        # Scenario 10: unreadable/blank image returns HTTP 422 gracefully.
        bad_resp = self.client.post(
            "/api/scan",
            data={"qr_image": (_make_blank_png(), "blank_no_qr.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_resp.status_code, 422)
        self.assertFalse(bad_resp.get_json()["success"])

    def test_security_headers_and_input_hardening(self):
        # Security headers on homepage
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("Content-Security-Policy", home.headers)
        self.assertIn("object-src 'none'", home.headers["Content-Security-Policy"])
        self.assertIn("frame-ancestors 'none'", home.headers["Content-Security-Policy"])
        self.assertEqual(home.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(home.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(home.headers.get("Referrer-Policy"), "no-referrer")
        self.assertIn("Permissions-Policy", home.headers)

        # no-store Cache-Control on /api/ endpoints
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertIn("no-store", health.headers.get("Cache-Control", ""))

        # CRLF / control character URL blocked in redirect validator
        safe, _s, _h, reason, hint = validate_safe_target_url(
            "https://example.org/\r\nX-Injected: 1", dns_resolver=_public_dns
        )
        self.assertFalse(safe)
        self.assertEqual(hint, "blocked_for_safety")
        self.assertIn("control", reason.lower())

        # Null byte filename rejected
        bad_name = self.client.post(
            "/api/scan",
            data={"qr_image": (_make_qr_bytes("https://www.example.org"), "evil\x00.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_name.status_code, 400)

        # Oversized manual context is safely capped server-side
        long_ctx = "A" * 2500
        scan_resp = self.client.post(
            "/api/scan",
            data={
                "qr_image": (_make_qr_bytes("https://www.example.org"), "longctx.png"),
                "manual_context": long_ctx,
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(scan_resp.status_code, 200)
        stored_ctx = scan_resp.get_json()["data"]["qcrcl"]["context"]["context_text"]
        self.assertLessEqual(len(stored_ctx), qcrcl_app.MAX_MANUAL_CONTEXT_CHARS)

        # Oversized report payload rejected with 413
        huge_report = {"scan_id": "X", "pad": "Z" * (qcrcl_app.MAX_REPORT_PAYLOAD_BYTES + 100)}
        rep_resp = self.client.post("/api/report/json", json=huge_report)
        self.assertEqual(rep_resp.status_code, 413)

        # Decompression bomb guard rejects oversized image dimensions
        with patch.object(qcrcl_app, "MAX_IMAGE_DIMENSION", 100):
            bomb_resp = self.client.post(
                "/api/scan",
                data={"qr_image": (_make_qr_bytes("https://www.example.org"), "wide.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(bomb_resp.status_code, 400)
            self.assertIn("dimension", bomb_resp.get_json()["error"].lower())

    def test_failure_handling_and_unexpected_model_outputs(self):
        # 1. Missing ML model file -> clean unavailable response
        missing_pred = PhishingURLPredictor(
            model_path=PROJECT_ROOT / "models" / "does_not_exist_123.pkl",
            metadata_path=PROJECT_ROOT / "models" / "does_not_exist_123.json",
        )
        self.assertFalse(missing_pred.loaded)
        out = missing_pred.predict_url("https://www.example.org")
        self.assertFalse(out["available"])
        self.assertEqual(out["predicted_label"], "Unavailable")

        # 2. Unexpected ML model outputs (invalid class label & NaN probabilities)
        pred = PhishingURLPredictor()
        self.assertTrue(pred.loaded)
        bad_cls_pipe = MagicMock()
        bad_cls_pipe.predict.return_value = [9]
        pred.pipeline = bad_cls_pipe
        out_cls = pred.predict_url("https://www.example.org")
        self.assertFalse(out_cls["available"])
        self.assertEqual(out_cls["predicted_label"], "Inference Error")

        nan_pipe = MagicMock()
        nan_pipe.predict.return_value = [1]
        nan_pipe.classes_ = [0, 1]
        nan_pipe.predict_proba.return_value = [[math.nan, 0.5]]
        pred.pipeline = nan_pipe
        out_nan = pred.predict_url("https://www.example.org")
        self.assertFalse(out_nan["available"])
        self.assertEqual(out_nan["predicted_label"], "Inference Error")

        # 3. Missing QCRCL model file & unexpected QCRCL output
        missing_qcrcl = QCRCLConsistencyPredictor(
            model_path=PROJECT_ROOT / "models" / "missing_qcrcl.pkl",
            metadata_path=PROJECT_ROOT / "models" / "missing_qcrcl.json",
        )
        self.assertFalse(missing_qcrcl.loaded)
        q_out = missing_qcrcl.predict_consistency(
            {"context_available": True, "context_text": "Scan for event"},
            {"detected_purpose": "Event information"},
            {"detected_purpose": "Banking"},
        )
        self.assertFalse(q_out["available"])

        q_pred = QCRCLConsistencyPredictor()
        self.assertTrue(q_pred.loaded)
        bad_q_pipe = MagicMock()
        bad_q_pipe.predict.return_value = [1]
        bad_q_pipe.classes_ = [0, 1]
        bad_q_pipe.predict_proba.return_value = [[1.5, -0.5]]  # out of [0,1]
        q_pred.pipeline = bad_q_pipe
        q_bad = q_pred.predict_consistency(
            {"context_available": True, "context_text": "Scan for event"},
            {"detected_purpose": "Event information"},
            {"detected_purpose": "Banking"},
        )
        self.assertFalse(q_bad["available"])
        self.assertEqual(q_bad["predicted_label"], "Inference Error")

        # 4. Timeout & unreachable website handled gracefully (not assumed malicious)
        def _timeout_http(*_args, **_kwargs):
            raise requests.exceptions.Timeout("simulated timeout")

        redir_to = analyze_redirects(
            "https://www.example.org",
            enabled=True,
            dns_resolver=_public_dns,
            http_requester=_timeout_http,
        )
        self.assertEqual(redir_to["status"], "timeout")
        self.assertIn("not automatically", redir_to["summary"].lower())

        web_to = analyze_website_content(
            "https://www.example.org",
            enabled=True,
            dns_resolver=_public_dns,
            http_fetcher=_timeout_http,
        )
        self.assertEqual(web_to["analysis_status"], UNAVAILABLE_STATUS)
        self.assertEqual(web_to["status_code"], "timeout")

        # 5. Missing evidence in Flask pipeline does NOT crash & surfaces explicitly
        with patch.object(qcrcl_app, "get_predictor", side_effect=RuntimeError("boom")):
            resp = self.client.post(
                "/api/scan",
                data={"qr_image": (_make_qr_bytes("https://www.example.org"), "failml.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()["data"]
            self.assertFalse(data["ml_prediction"]["available"])
            self.assertTrue(len(data["risk_intelligence"]["missing_or_inconclusive"]) >= 1)

    def test_html_dashboard_renders_testing_reliability_separation(self):
        resp = self.client.post(
            "/scan",
            data={
                "qr_image": (_make_qr_bytes("https://www.example.org"), "dash.png"),
                "manual_context": "Scan to read general documentation.",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Per-Scan Module Execution Status", resp.data)
        self.assertIn(b"1. Upload &amp; Image Validation", resp.data)
        self.assertIn(b"10. Explainable Risk Synthesis", resp.data)

    def test_qcrcl_evaluator_metrics_and_baseline_comparison(self):
        collection = build_controlled_test_collection()
        self.assertGreaterEqual(len(collection), 10)
        types = {s["sample_type"] for s in collection}
        self.assertEqual(types, {"synthetic", "manual_test_case"})

        ev = evaluate_qcrcl_module(collection)
        self.assertEqual(ev["total_scenarios"], len(collection))
        self.assertGreaterEqual(ev["context_extraction_success_rate"], 0.9)
        self.assertEqual(
            ev["insufficient_evidence_handled"],
            ev["insufficient_evidence_expected"],
        )
        self.assertIn("confusion_matrix", ev["rule_consistency_metrics"])
        buckets = ev["baseline_comparison_buckets"]
        self.assertEqual(sum(buckets.values()), len(collection))
        # At least one legit-context + suspicious-destination mismatch case should exist.
        self.assertGreaterEqual(buckets["both_concerning"] + buckets["context_mismatch_only"], 1)

        split_ev = evaluate_on_day9_test_split()
        if split_ev is not None:
            self.assertTrue(split_ev["is_synthetic"])
            self.assertGreater(split_ev["test_rows"], 0)
            self.assertIsNotNone(split_ev["ml_model_metrics"]["accuracy"])


if __name__ == "__main__":
    unittest.main()
