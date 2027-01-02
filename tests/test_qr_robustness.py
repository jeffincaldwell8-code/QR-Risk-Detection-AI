"""Day 11 Adversarial QR Robustness Tests.

Evaluates OpenCV QR decoding & downstream risk-assessment consistency across
controlled synthetic image transformations:
    - Formats: PNG, JPEG, WEBP, BMP
    - Resizing: small (120px) and large (900px)
    - Heavy JPEG compression (q=15)
    - Rotation (+10 deg, -15 deg)
    - Brightness (dark, bright) & low contrast
    - Gaussian blur (light & heavy)
    - Partial obstruction (small 10% & heavy 30% center patch)
    - Gaussian noise (moderate & heavy)

Honesty note:
    Decoding a transformed QR code does NOT prove adversarial robustness
    against maliciously crafted QR attacks. Heavy blur/obstruction/noise are
    expected to degrade decode rate and must fail gracefully without crashing.
"""

import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import qrcode
from PIL import Image, ImageEnhance, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.qr_decoder import decode_qr_image
from modules.url_analyzer import analyze_url_risk
from modules.url_feature_extractor import extract_url_features
from modules.url_validator import validate_qr_content


def _make_qr(payload: str) -> Image.Image:
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=4,
    )
    qr.add_data(payload)
    qr.make(fit=True)
    return qr.make_image(fill_color="black", back_color="white").convert("RGB")


def _encode(img: Image.Image, fmt: str, ext: str, **kwargs):
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue(), ext


def _noise(img: Image.Image, sigma: float) -> Image.Image:
    rng = np.random.default_rng(7)
    arr = np.array(img, dtype=np.float32) + rng.normal(0.0, sigma, (*img.size[::-1], 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _obstruct(img: Image.Image, frac: float) -> Image.Image:
    arr = np.array(img.copy())
    h, w = arr.shape[:2]
    ph, pw = max(8, int(h * frac)), max(8, int(w * frac))
    y0, x0 = (h - ph) // 2, (w - pw) // 2
    arr[y0:y0 + ph, x0:x0 + pw] = [180, 180, 180]
    return Image.fromarray(arr, mode="RGB")


class Day11QRRobustnessTestCase(unittest.TestCase):
    """Controlled QR transformation robustness & consistency verification."""

    def test_supported_formats_and_moderate_transforms_decode_consistently(self):
        payload = "https://www.university.example.edu/courses"
        base_img = _make_qr(payload)
        base_rules = analyze_url_risk(validate_qr_content(payload), extract_url_features(payload))
        base_sig = (base_rules["risk_score"], base_rules["classification"])

        cases = [
            ("png", lambda im: _encode(im, "PNG", ".png")),
            ("jpeg_q90", lambda im: _encode(im, "JPEG", ".jpg", quality=90)),
            ("webp_q80", lambda im: _encode(im, "WEBP", ".webp", quality=80)),
            ("bmp", lambda im: _encode(im, "BMP", ".bmp")),
            ("resize_small", lambda im: _encode(im.resize((120, 120), Image.Resampling.BILINEAR), "PNG", ".png")),
            ("resize_large", lambda im: _encode(im.resize((900, 900), Image.Resampling.NEAREST), "PNG", ".png")),
            ("jpeg_q15", lambda im: _encode(im, "JPEG", ".jpg", quality=15)),
            ("bright_dark", lambda im: _encode(ImageEnhance.Brightness(im).enhance(0.45), "PNG", ".png")),
            ("contrast_low", lambda im: _encode(ImageEnhance.Contrast(im).enhance(0.45), "PNG", ".png")),
            ("noise_mod", lambda im: _encode(_noise(im, 25.0), "PNG", ".png")),
        ]

        decoded_count = 0
        consistent_count = 0
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for name, fn in cases:
                raw, ext = fn(base_img)
                fpath = tmp / f"{name}{ext}"
                fpath.write_bytes(raw)
                res = decode_qr_image(str(fpath))
                if res["success"] and res["decoded_text"]:
                    decoded_count += 1
                    txt = str(res["decoded_text"])
                    self.assertEqual(txt, payload, f"Corrupted decode under {name}")
                    rules = analyze_url_risk(validate_qr_content(txt), extract_url_features(txt))
                    if (rules["risk_score"], rules["classification"]) == base_sig:
                        consistent_count += 1

        # Majority of moderate transforms should decode cleanly, and EVERY decoded identical
        # payload must yield an identical deterministic risk assessment.
        self.assertGreaterEqual(decoded_count, 8)
        self.assertEqual(consistent_count, decoded_count)

    def test_heavy_degradations_fail_gracefully_without_crash(self):
        payload = "http://192.0.2.10/login/verify-account"
        base_img = _make_qr(payload)
        base_rules = analyze_url_risk(validate_qr_content(payload), extract_url_features(payload))
        base_sig = (base_rules["risk_score"], base_rules["classification"])

        harsh_cases = [
            ("rotate_10", lambda im: _encode(im.rotate(10, expand=True, fillcolor="white"), "PNG", ".png")),
            ("rotate_minus15", lambda im: _encode(im.rotate(-15, expand=True, fillcolor="white"), "PNG", ".png")),
            ("blur_light", lambda im: _encode(im.filter(ImageFilter.GaussianBlur(radius=1.2)), "PNG", ".png")),
            ("blur_heavy", lambda im: _encode(im.filter(ImageFilter.GaussianBlur(radius=3.5)), "PNG", ".png")),
            ("obstruct_10pct", lambda im: _encode(_obstruct(im, 0.10), "PNG", ".png")),
            ("obstruct_30pct", lambda im: _encode(_obstruct(im, 0.30), "PNG", ".png")),
            ("noise_heavy", lambda im: _encode(_noise(im, 65.0), "PNG", ".png")),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for name, fn in harsh_cases:
                raw, ext = fn(base_img)
                fpath = tmp / f"{name}{ext}"
                fpath.write_bytes(raw)
                res = decode_qr_image(str(fpath))
                self.assertIn("success", res)
                if res["success"] and res["decoded_text"]:
                    rules = analyze_url_risk(
                        validate_qr_content(str(res["decoded_text"])),
                        extract_url_features(str(res["decoded_text"])),
                    )
                    self.assertEqual((rules["risk_score"], rules["classification"]), base_sig)
                else:
                    self.assertTrue(bool(res["error"]))


if __name__ == "__main__":
    unittest.main()
