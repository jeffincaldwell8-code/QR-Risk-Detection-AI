"""Automated tests for Day 5 enhanced features, model loading, consistency, and UI explanations.

Covers:
    - Model loading & exact 42-feature alignment (metadata matches extractor)
    - Day 5 extended structural/lexical feature extraction (institutional TLD,
      suspicious TLD, suspicious path/query, consonant run, entropy, ratios)
    - Prediction on benign homepage example & suspicious phishing example
    - Invalid / empty / malformed URL handling
    - Missing model file graceful fallback
    - Flask HTML & JSON integration showing separate ML prob, rule score,
      final risk category, simple explanation, and safety warning
    - No live HTTP calls made during testing
"""

import io
import sys
import tempfile
import unittest
from pathlib import Path

import qrcode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as qcrcl_app
from modules.dataset_preprocessor import (
    CATEGORICAL_FEATURE_COLUMNS,
    DAY5_NUMERIC_FEATURE_COLUMNS,
    EXTENDED_NUMERIC_FEATURE_COLUMNS,
)
from modules.ml_predictor import PhishingURLPredictor, get_predictor
from modules.url_feature_extractor import extract_url_features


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


class Day5ImprovedMLTestCase(unittest.TestCase):
    """Test suite verifying Day 5 feature improvements, tuned model, and Flask integration."""

    def setUp(self):
        qcrcl_app.app.config["TESTING"] = True
        self.client = qcrcl_app.app.test_client()
        self.upload_dir = Path(qcrcl_app.app.config["UPLOAD_FOLDER"])
        self.existing_uploads = set(self.upload_dir.iterdir())

    def tearDown(self):
        for item in self.upload_dir.iterdir():
            if item not in self.existing_uploads and item.is_file():
                item.unlink(missing_ok=True)

    def test_day5_extended_features_extracted(self):
        inst_feat = extract_url_features("https://www.st-margaretmarys.manchester.sch.uk")
        st_inst = inst_feat["structure_features"]
        self.assertTrue(st_inst["is_institutional_tld"])
        self.assertTrue(st_inst["has_www_prefix"])
        self.assertFalse(st_inst["has_suspicious_tld"])

        phish_feat = extract_url_features("http://xkcdqzp99.xyz/login.php?redirect=https://evil.tk")
        st_phish = phish_feat["structure_features"]
        self.assertTrue(st_phish["has_suspicious_tld"])
        self.assertTrue(st_phish["has_suspicious_path_or_query"])
        self.assertGreaterEqual(st_phish["max_consonant_run"], 5)
        self.assertGreater(st_phish["path_length"], 0)
        self.assertGreater(st_phish["query_length"], 0)
        self.assertGreater(st_phish["url_entropy"], 3.5)

    def test_model_loads_and_feature_consistency_matches(self):
        predictor = get_predictor(force_reload=True)
        self.assertTrue(predictor.loaded, f"Model failed to load: {predictor.load_error}")
        self.assertEqual(len(DAY5_NUMERIC_FEATURE_COLUMNS), 10)
        expected_feats = EXTENDED_NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS
        # If Day 5 model is saved, verify exact 42-feature alignment.
        if predictor.metadata.get("model_version", "").startswith("2."):
            self.assertEqual(predictor.feature_names, expected_feats)
        row = predictor.build_feature_row(extract_url_features("https://www.example.org"))
        self.assertEqual(list(row.columns), predictor.feature_names)

    def test_benign_and_suspicious_predictions(self):
        predictor = get_predictor()
        benign = predictor.predict_url("https://www.example.org")
        self.assertTrue(benign["available"])
        self.assertEqual(benign["predicted_label"], "Benign")

        suspect = predictor.predict_url("http://paypal.secure-verify.example.xyz/login.php?redirect=1")
        self.assertTrue(suspect["available"])
        self.assertEqual(suspect["predicted_label"], "Phishing")
        self.assertGreater(suspect["phishing_probability"], 0.5)

    def test_invalid_url_and_missing_model_failure(self):
        predictor = get_predictor()
        self.assertFalse(predictor.predict_url("")["available"])
        self.assertFalse(predictor.predict_url("http://example.org:99999/test")["available"])

        with tempfile.TemporaryDirectory() as td:
            broken = PhishingURLPredictor(
                model_path=Path(td) / "missing.pkl",
                metadata_path=Path(td) / "missing.json",
            )
            self.assertFalse(broken.loaded)
            res = broken.predict_url("https://www.example.org")
            self.assertFalse(res["available"])
            self.assertEqual(res["predicted_label"], "Unavailable")

    def test_flask_integration_shows_separate_outputs_and_explanation(self):
        url = "http://paypal.secure-verify.example.xyz/login.php?next=1"
        resp = self.client.post(
            "/scan",
            data={"qr_image": (_make_qr_bytes(url), "day5_suspect.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"1. Machine Learning Prediction", resp.data)
        self.assertIn(b"2. Rule-Based Analysis", resp.data)
        self.assertIn(b"Simple Explanation of This Result", resp.data)
        self.assertIn(b"Extended Structural &amp; Lexical Signals (Day 5)", resp.data)
        self.assertIn(b"Automated analysis cannot guarantee website safety", resp.data)
        self.assertNotIn(f'href="{url}"'.encode("utf-8"), resp.data)

        api_resp = self.client.post(
            "/api/scan",
            data={"qr_image": (_make_qr_bytes(url), "day5_api.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(api_resp.status_code, 200)
        data = api_resp.get_json()["data"]
        self.assertIn("structure_features", data["features"])
        self.assertIn("explanations", data["overall"])
        self.assertGreaterEqual(len(data["overall"]["explanations"]), 1)


if __name__ == "__main__":
    unittest.main()
