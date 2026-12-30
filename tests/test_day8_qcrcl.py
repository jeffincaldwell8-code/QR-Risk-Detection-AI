"""Automated tests for Day 8 QCRCL Context-Route Consistency Foundation.

Uses mocked OCR outputs and mocked HTML website content.
Never depends on Tesseract binary being installed or live external websites.
"""

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import qrcode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as qcrcl_app
from modules.context_purpose_analyzer import classify_context_purpose
from modules.context_route_consistency import analyze_context_route_consistency
from modules.destination_purpose_analyzer import analyze_destination_purpose
from modules.qcrcl_explanation import build_qcrcl_explanations
from modules.qr_context_extractor import extract_qr_context
from modules.website_content_analyzer import parse_html_content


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


EVENT_SCHEDULE_HTML = """
<html>
<head>
  <title>Annual Tech Symposium Event Schedule</title>
  <meta name="description" content="View the complete event schedule, agenda, and speaker list." />
</head>
<body>
  <h1>Event Schedule</h1>
  <p>Welcome to the workshop and conference agenda. Venue details and speaker timings are listed below.</p>
  <a href="/speakers">Speakers</a>
</body>
</html>
"""

BANKING_LOGIN_HTML = """
<html>
<head>
  <title>Online Banking Login - Netbanking</title>
  <meta name="description" content="Enter your bank account credentials and password." />
</head>
<body>
  <h1>Netbanking Sign In</h1>
  <p>Urgent: enter your bank account password and credit card details to make payment.</p>
  <form action="https://collector.example.net/submit" method="POST">
    <input type="text" name="user" />
    <input type="password" name="password" />
  </form>
</body>
</html>
"""

CAMPUS_LOGIN_HTML = """
<html>
<head>
  <title>College Student Portal Sign In</title>
  <meta name="description" content="Access university course materials, syllabus, and grades." />
</head>
<body>
  <h1>Student Portal Login</h1>
  <p>Sign in to view your course materials, lecture notes, and library resources.</p>
  <form action="/auth" method="POST">
    <input type="email" name="email" />
    <input type="password" name="password" />
  </form>
</body>
</html>
"""


class Day8QCRCLFoundationTestCase(unittest.TestCase):
    """Test suite verifying Day 8 QCRCL context-route consistency pipeline."""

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
    # Task 1: Context Extraction
    # ------------------------------------------------------------------
    def test_mocked_ocr_context_extraction(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(b"fake")
        try:
            ctx = extract_qr_context(
                image_path=tmp_path,
                ocr_runner=lambda _p: (
                    "Karunya Tech Fest — Scan to register for a college event at https://events.example.edu",
                    88.5,
                ),
            )
            self.assertTrue(ctx["context_available"])
            self.assertEqual(ctx["context_source"], "ocr")
            self.assertEqual(ctx["ocr_confidence"], 88.5)
            self.assertIn("event", ctx["purpose_keywords"])
            self.assertIn("register", ctx["purpose_keywords"])
            self.assertTrue(len(ctx["context_entities"]) >= 1)
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_ocr_empty_and_error_degrade_gracefully(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(b"fake")
        try:
            empty_ctx = extract_qr_context(image_path=tmp_path, ocr_runner=lambda _p: ("  12 !  ", None))
            self.assertFalse(empty_ctx["context_available"])
            self.assertEqual(empty_ctx["context_type"], "qr_only")

            def fail_ocr(_p):
                raise RuntimeError("OCR crash")

            err_ctx = extract_qr_context(image_path=tmp_path, ocr_runner=fail_ocr)
            self.assertFalse(err_ctx["context_available"])
            self.assertEqual(err_ctx["context_source"], "ocr_error")
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_manual_context_input_labeled_explicitly(self):
        ctx = extract_qr_context(manual_context="Scan to pay campus canteen via UPI")
        self.assertTrue(ctx["context_available"])
        self.assertEqual(ctx["context_source"], "manual_input")
        self.assertIn("payment", ctx["keyword_groups"])

    # ------------------------------------------------------------------
    # Task 2: Context Purpose Classification
    # ------------------------------------------------------------------
    def test_context_purpose_classification(self):
        cases = [
            ("Scan to register for a college event.", "Event registration"),
            ("Scan to view the event schedule.", "Event information"),
            ("Scan to download course materials and syllabus.", "Education"),
            ("Scan for online netbanking account statement.", "Banking"),
            ("Scan to pay bill using UPI payment.", "Payment"),
            ("Follow us on Instagram and LinkedIn.", "Social media"),
            ("Book appointment at the hospital clinic.", "Healthcare"),
            ("Random unrelated symbols xyzqwerty", "Unknown purpose"),
        ]
        for text, expected in cases:
            ctx = extract_qr_context(manual_context=text)
            res = classify_context_purpose(ctx)
            self.assertEqual(res["detected_purpose"], expected, f"Failed for: {text}")
            if expected != "Unknown purpose":
                self.assertIn("NOT a scientifically calibrated probability", res["note"])

    # ------------------------------------------------------------------
    # Task 3 & 4: Destination Purpose + Context-Route Consistency
    # ------------------------------------------------------------------
    def test_event_schedule_match(self):
        ctx = extract_qr_context(manual_context="Scan to view the event schedule.")
        cp = classify_context_purpose(ctx)
        web = parse_html_content(EVENT_SCHEDULE_HTML, page_url="https://events.example.edu/schedule")
        dp = analyze_destination_purpose("https://events.example.edu/schedule", website_content=web)
        cs = analyze_context_route_consistency(ctx, cp, dp)
        exp = build_qcrcl_explanations(ctx, cp, dp, cs)

        self.assertEqual(dp["detected_purpose"], "Event information")
        self.assertEqual(cs["consistency_status"], "Likely Context-Route Match")
        self.assertGreaterEqual(cs["consistency_score"], 70)
        self.assertIn("appear consistent", " ".join(exp["explanations"]))

    def test_event_registration_vs_banking_login_mismatch(self):
        ctx = extract_qr_context(manual_context="Scan to register for a college event.")
        cp = classify_context_purpose(ctx)
        web = parse_html_content(
            BANKING_LOGIN_HTML,
            page_url="http://weird.example.xyz/account",
            domain_suspicious=True,
            hostname_unusual=True,
        )
        dp = analyze_destination_purpose("http://weird.example.xyz/account", website_content=web)
        cs = analyze_context_route_consistency(ctx, cp, dp)
        exp = build_qcrcl_explanations(ctx, cp, dp, cs)

        self.assertEqual(dp["detected_purpose"], "Banking")
        self.assertEqual(cs["consistency_status"], "Potential Context-Route Mismatch")
        self.assertLess(cs["consistency_score"], 45)
        self.assertIn("not automatic proof of phishing", cs["disclaimer"].lower())
        joined = " ".join(exp["explanations"])
        self.assertIn("banking credentials", joined.lower())
        self.assertIn("inconsistent", joined.lower())

    def test_education_context_with_campus_login_is_compatible(self):
        ctx = extract_qr_context(manual_context="Scan to access course materials.")
        cp = classify_context_purpose(ctx)
        web = parse_html_content(CAMPUS_LOGIN_HTML, page_url="https://portal.example.edu/courses")
        dp = analyze_destination_purpose("https://portal.example.edu/courses", website_content=web)
        cs = analyze_context_route_consistency(ctx, cp, dp)

        self.assertNotEqual(cs["consistency_status"], "Potential Context-Route Mismatch")
        self.assertGreaterEqual(cs["consistency_score"], 70)

    def test_inaccessible_destination_gives_insufficient_evidence(self):
        ctx = extract_qr_context(manual_context="Scan to access course materials.")
        cp = classify_context_purpose(ctx)
        web = {"status_code": "timeout", "website_title": "", "meta_description": ""}
        dp = analyze_destination_purpose("https://example.org/", website_content=web)
        cs = analyze_context_route_consistency(ctx, cp, dp)
        exp = build_qcrcl_explanations(ctx, cp, dp, cs)

        self.assertEqual(dp["detected_purpose"], "Unknown purpose")
        self.assertEqual(cs["consistency_status"], "Insufficient Evidence")
        self.assertIsNone(cs["consistency_score"])
        self.assertIn("remains unknown", " ".join(exp["explanations"]).lower())

    def test_missing_context_gives_context_unavailable(self):
        ctx = extract_qr_context(manual_context="")
        cp = classify_context_purpose(ctx)
        dp = analyze_destination_purpose("https://example.org/events", website_content=None)
        cs = analyze_context_route_consistency(ctx, cp, dp)
        exp = build_qcrcl_explanations(ctx, cp, dp, cs)

        self.assertEqual(cs["consistency_status"], "Context Unavailable")
        self.assertIsNone(cs["consistency_score"])
        self.assertIn("no readable contextual text", " ".join(exp["explanations"]).lower())

    def test_custom_weights_configurable(self):
        ctx = extract_qr_context(manual_context="Scan to view the event schedule.")
        cp = classify_context_purpose(ctx)
        web = parse_html_content(EVENT_SCHEDULE_HTML, page_url="https://events.example.edu/schedule")
        dp = analyze_destination_purpose("https://events.example.edu/schedule", website_content=web)
        custom_w = {
            "purpose_alignment": 50,
            "action_behavior_alignment": 20,
            "keyword_overlap": 20,
            "content_presence": 10,
        }
        cs = analyze_context_route_consistency(ctx, cp, dp, weights=custom_w)
        self.assertEqual(cs["weights_used"], custom_w)
        self.assertEqual(cs["score_breakdown"]["purpose_alignment"], 50)

    # ------------------------------------------------------------------
    # Flask Integration Test
    # ------------------------------------------------------------------
    def test_flask_integration_qcrcl_separate_from_ml(self):
        url = "https://events.example.edu/login"
        mock_web = parse_html_content(
            BANKING_LOGIN_HTML,
            page_url=url,
            domain_suspicious=True,
            hostname_unusual=True,
        )
        with patch("app.analyze_website_content", return_value=mock_web):
            resp = self.client.post(
                "/scan",
                data={
                    "qr_image": (_make_qr_bytes(url), "poster.png"),
                    "check_website_content": "1",
                    "manual_context": "Scan to register for a college event.",
                },
                content_type="multipart/form-data",
            )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"QCRCL Context-Route Consistency Analysis", resp.data)
        self.assertIn(b"Potential Context-Route Mismatch", resp.data)
        self.assertIn(b"Separate from ML Model", resp.data)

        with patch("app.analyze_website_content", return_value=mock_web):
            api_resp = self.client.post(
                "/api/scan",
                data={
                    "qr_image": (_make_qr_bytes(url), "poster_api.png"),
                    "check_website_content": "1",
                    "manual_context": "Scan to register for a college event.",
                },
                content_type="multipart/form-data",
            )
        self.assertEqual(api_resp.status_code, 200)
        data = api_resp.get_json()["data"]
        self.assertIn("qcrcl", data)
        self.assertEqual(data["qcrcl"]["consistency"]["consistency_status"], "Potential Context-Route Mismatch")
        # Existing ML model output remains intact and separate.
        self.assertIn("ml_prediction", data)
        self.assertIn("analysis", data)


if __name__ == "__main__":
    unittest.main()
