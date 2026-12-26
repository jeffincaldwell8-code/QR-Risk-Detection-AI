"""Automated unit and integration tests for QCRCL Day 1 Foundation.

Tests cover:
    - Homepage, /health, and /result redirect routes
    - QR image decoding for HTTPS URLs, suspicious URLs, plain text, UPI, Wi-Fi, unsafe schemes
    - Offline URL validation and Day 1 placeholder risk analyzer behavior
    - Error handling for missing files, invalid extensions, spoofed files, unreadable QR images,
      empty files, and oversized uploads
    - Path traversal protection on /uploads/<filename>
    - XSS-safe escaping of decoded QR payloads in result.html
"""

import io
import sys
import unittest
from pathlib import Path

import qrcode
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as qcrcl_app
from modules.risk_analyzer import analyze_preliminary_risk
from modules.url_validator import validate_qr_content


def _make_qr_bytes(payload: str, fmt: str = "PNG") -> io.BytesIO:
    """Generate an in-memory QR code image for testing."""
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


def _make_blank_png_bytes() -> io.BytesIO:
    """Generate a valid PNG image containing no QR code."""
    img = Image.new("RGB", (240, 240), color=(240, 240, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


class Day1QCRCLTestCase(unittest.TestCase):
    """Test suite verifying Day 1 functionality end-to-end."""

    def setUp(self):
        qcrcl_app.app.config["TESTING"] = True
        self.client = qcrcl_app.app.test_client()
        self.upload_dir = Path(qcrcl_app.app.config["UPLOAD_FOLDER"])
        self.existing_uploads = set(self.upload_dir.iterdir())

    def tearDown(self):
        # Clean up any temporary images created during the test run.
        for item in self.upload_dir.iterdir():
            if item not in self.existing_uploads and item.is_file():
                item.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Basic Route Tests
    # ------------------------------------------------------------------
    def test_index_loads(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"QCRCL", resp.data)
        self.assertIn(b"Day 1", resp.data)
        self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertIsInstance(data["ai_model_loaded"], bool)

    def test_result_get_redirects_home(self):
        resp = self.client.get("/result", follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        self.assertTrue(resp.location.endswith("/"))

    def test_unknown_route_returns_404(self):
        resp = self.client.get("/nonexistent-page")
        self.assertEqual(resp.status_code, 404)

    # ------------------------------------------------------------------
    # Valid QR Scanning Tests
    # ------------------------------------------------------------------
    def test_scan_clean_https_url(self):
        url = "https://www.example.org/research/paper"
        resp = self.client.post(
            "/scan",
            data={"qr_image": (_make_qr_bytes(url), "clean.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"No Basic Flags Detected", resp.data)
        self.assertIn(url.encode("utf-8"), resp.data)
        self.assertIn(b"Overall Preliminary Security Assessment", resp.data)
        self.assertIn(b"not a guarantee of website safety", resp.data)
        # Ensure decoded URL is NOT rendered as a clickable href link.
        self.assertNotIn(f'href="{url}"'.encode("utf-8"), resp.data)

    def test_api_scan_suspicious_url_flags_indicators(self):
        url = "http://trusted-bank.com@192.168.1.50:8080/login/verify?otp=1"
        resp = self.client.post(
            "/api/scan",
            data={"qr_image": (_make_qr_bytes(url), "suspect.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertTrue(body["success"])
        risk = body["data"]["risk"]
        self.assertFalse(risk["is_ai_model"])
        self.assertEqual(risk["status_level"], "high")
        self.assertGreaterEqual(risk["flags_triggered"], 4)

    def test_api_scan_shortener_url(self):
        url = "https://bit.ly/3example"
        resp = self.client.post(
            "/api/scan",
            data={"qr_image": (_make_qr_bytes(url), "short.jpg")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        risk = resp.get_json()["data"]["risk"]
        self.assertEqual(risk["status_level"], "medium")
        triggered_names = [i["name"] for i in risk["indicators"] if i["triggered"]]
        self.assertIn("URL Shortener Service", triggered_names)

    def test_api_scan_plain_text_qr(self):
        payload = "Welcome to QCRCL Day 1 Lab Test!"
        resp = self.client.post(
            "/api/scan",
            data={"qr_image": (_make_qr_bytes(payload), "text.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()["data"]
        self.assertEqual(data["validation"]["content_type"], "plain_text")
        self.assertEqual(data["risk"]["status_level"], "info")

    def test_api_scan_upi_payment_qr(self):
        payload = "upi://pay?pa=merchant@upi&pn=CoffeeShop&am=150&cu=INR"
        resp = self.client.post(
            "/api/scan",
            data={"qr_image": (_make_qr_bytes(payload), "upi.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()["data"]
        self.assertEqual(data["validation"]["content_type"], "upi")
        self.assertEqual(data["risk"]["status_level"], "medium")
        self.assertEqual(data["validation"]["extra_metadata"]["payee_vpa"], "merchant@upi")

    def test_api_scan_open_wifi_qr(self):
        payload = "WIFI:T:nopass;S:FreeAirportWiFi;H:false;;"
        resp = self.client.post(
            "/api/scan",
            data={"qr_image": (_make_qr_bytes(payload), "wifi.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()["data"]
        self.assertEqual(data["validation"]["content_type"], "wifi")
        self.assertEqual(data["risk"]["status_level"], "medium")

    def test_scan_unsafe_scheme_is_escaped(self):
        payload = "javascript:alert('<script>xss</script>')"
        resp = self.client.post(
            "/scan",
            data={"qr_image": (_make_qr_bytes(payload), "xss.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"High Preliminary Warning", resp.data)
        self.assertNotIn(b"<script>xss</script>", resp.data)
        self.assertIn(b"&lt;script&gt;xss&lt;/script&gt;", resp.data)

    def test_preview_image_served_safely(self):
        url = "https://example.com"
        resp = self.client.post(
            "/api/scan",
            data={"qr_image": (_make_qr_bytes(url), "preview.png")},
            content_type="multipart/form-data",
        )
        preview_url = resp.get_json()["data"]["file_info"]["preview_url"]
        with self.client.get(preview_url) as img_resp:
            self.assertEqual(img_resp.status_code, 200)
            self.assertEqual(img_resp.headers.get("X-Content-Type-Options"), "nosniff")

    # ------------------------------------------------------------------
    # Error Handling & Security Tests
    # ------------------------------------------------------------------
    def test_missing_file_returns_400(self):
        resp = self.client.post("/scan", data={}, content_type="multipart/form-data")
        self.assertEqual(resp.status_code, 400)
        self.assertIn(b"Please select a QR code image file", resp.data)

    def test_unsupported_extension_rejected(self):
        resp = self.client.post(
            "/api/scan",
            data={"qr_image": (io.BytesIO(b"hello world"), "notes.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Unsupported file format", resp.get_json()["error"])

    def test_spoofed_image_rejected(self):
        resp = self.client.post(
            "/api/scan",
            data={"qr_image": (io.BytesIO(b"not really a png"), "fake.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("valid or supported image", resp.get_json()["error"])

    def test_empty_file_rejected(self):
        resp = self.client.post(
            "/api/scan",
            data={"qr_image": (io.BytesIO(b""), "empty.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn("empty", resp.get_json()["error"].lower())

    def test_unreadable_blank_image_returns_422(self):
        resp = self.client.post(
            "/api/scan",
            data={"qr_image": (_make_blank_png_bytes(), "blank.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 422)
        self.assertIn("No readable QR code", resp.get_json()["error"])

    def test_oversized_upload_returns_413(self):
        huge = io.BytesIO(b"0" * (qcrcl_app.MAX_UPLOAD_BYTES + 1024))
        resp = self.client.post(
            "/api/scan",
            data={"qr_image": (huge, "huge.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 413)
        self.assertIn("too large", resp.get_json()["error"].lower())

    def test_upload_traversal_blocked(self):
        resp = self.client.get("/uploads/..%2Fapp.py")
        self.assertEqual(resp.status_code, 404)

    # ------------------------------------------------------------------
    # Direct Module Unit Tests
    # ------------------------------------------------------------------
    def test_punycode_and_long_url_unit(self):
        long_url = "https://a.b.c.xn--pple-43d.example/" + ("x" * 110)
        validation = validate_qr_content(long_url)
        risk = analyze_preliminary_risk(validation)
        self.assertTrue(validation["is_valid_url"])
        self.assertEqual(validation["extra_metadata"]["is_punycode"], "Yes")
        flagged = {i["name"] for i in risk["indicators"] if i["triggered"]}
        self.assertIn("Punycode / IDN Check", flagged)
        self.assertIn("Excessive Subdomain Depth", flagged)
        self.assertIn("Long URL Length", flagged)


if __name__ == "__main__":
    unittest.main()
