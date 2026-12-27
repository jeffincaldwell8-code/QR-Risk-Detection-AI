"""Automated tests for Day 4 ML training, saving, loading, prediction, and Flask integration.

Covers:
    - Model training & saving (small synthetic temp dataset — never overwrites models/)
    - Model loading from disk & metadata verification
    - Feature order consistency with model_metadata.json
    - Prediction on benign-style URL and phishing-style URL
    - Invalid / empty / malformed URL handling
    - Missing model file graceful handling
    - Model input feature mismatch detection
    - Full Flask QR scan -> ML prediction + rule-based analysis integration
    - Non-URL QR payload handling (ML skipped cleanly)
"""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import qrcode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as qcrcl_app
from modules.dataset_preprocessor import (
    CATEGORICAL_FEATURE_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
)
from modules.ml_predictor import PhishingURLPredictor, get_predictor
from modules.ml_trainer import (
    FEATURE_COLUMNS,
    MODEL_VERSION,
    build_candidate_pipelines,
    evaluate_pipeline,
    save_model_artifacts,
)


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


class Day4MLPipelineTestCase(unittest.TestCase):
    """Test suite verifying Day 4 ML pipeline and Flask integration."""

    def setUp(self):
        qcrcl_app.app.config["TESTING"] = True
        self.client = qcrcl_app.app.test_client()
        self.upload_dir = Path(qcrcl_app.app.config["UPLOAD_FOLDER"])
        self.existing_uploads = set(self.upload_dir.iterdir())

    def tearDown(self):
        for item in self.upload_dir.iterdir():
            if item not in self.existing_uploads and item.is_file():
                item.unlink(missing_ok=True)

    def test_saved_model_loads_and_matches_feature_order(self):
        from modules.dataset_preprocessor import EXTENDED_NUMERIC_FEATURE_COLUMNS

        predictor = get_predictor(force_reload=True)
        self.assertTrue(predictor.loaded, f"Model failed to load: {predictor.load_error}")
        expected_cols = (
            EXTENDED_NUMERIC_FEATURE_COLUMNS + CATEGORICAL_FEATURE_COLUMNS
            if str(predictor.metadata.get("model_version", "")).startswith("2.")
            else FEATURE_COLUMNS
        )
        self.assertEqual(predictor.feature_names, expected_cols)
        status = predictor.get_status()
        self.assertTrue(status["loaded"])
        self.assertEqual(status["feature_count"], len(expected_cols))
        self.assertIsNotNone(status["model_name"])

    def test_prediction_for_benign_style_homepage_url(self):
        predictor = get_predictor()
        res = predictor.predict_url("https://www.example.org")
        self.assertTrue(res["available"])
        self.assertEqual(res["predicted_class"], 0)
        self.assertEqual(res["predicted_label"], "Benign")
        self.assertIsNotNone(res["phishing_probability"])
        self.assertGreaterEqual(res["phishing_probability"], 0.0)
        self.assertLessEqual(res["phishing_probability"], 1.0)
        self.assertIn("not a guarantee of website safety", res["warning"])

    def test_prediction_for_phishing_style_url(self):
        predictor = get_predictor()
        res = predictor.predict_url("http://paypal.secure-verify.example.xyz/login/update")
        self.assertTrue(res["available"])
        self.assertEqual(res["predicted_class"], 1)
        self.assertEqual(res["predicted_label"], "Phishing")
        self.assertGreater(res["phishing_probability"], 0.5)

    def test_invalid_and_empty_url_handling(self):
        predictor = get_predictor()
        empty_res = predictor.predict_url("")
        self.assertFalse(empty_res["available"])
        self.assertEqual(empty_res["predicted_label"], "Invalid Input")

        bad_port_res = predictor.predict_url("http://example.org:99999/login")
        self.assertFalse(bad_port_res["available"])
        self.assertEqual(bad_port_res["predicted_label"], "Unparseable URL")

    def test_missing_model_file_handled_gracefully(self):
        with tempfile.TemporaryDirectory() as td:
            p = PhishingURLPredictor(
                model_path=Path(td) / "nonexistent.pkl",
                metadata_path=Path(td) / "nonexistent.json",
            )
            self.assertFalse(p.loaded)
            self.assertIn("not found", p.load_error.lower())
            res = p.predict_url("https://www.example.org")
            self.assertFalse(res["available"])
            self.assertEqual(res["predicted_label"], "Unavailable")

    def test_model_input_feature_mismatch_handled_safely(self):
        predictor = get_predictor()
        bad_features = {"is_parseable": True}  # missing expected feature columns? Wait build_feature_row fills defaults unless metadata demands unknown column
        original_names = list(predictor.feature_names)
        try:
            predictor.feature_names = original_names + ["nonexistent_extra_feature"]
            with self.assertRaises(ValueError):
                predictor.build_feature_row({"is_parseable": True, "raw_url": "https://example.org"})
            res = predictor.predict_url("https://www.example.org")
            self.assertFalse(res["available"])
            self.assertEqual(res["predicted_label"], "Inference Error")
        finally:
            predictor.feature_names = original_names

    def test_train_save_and_reload_pipeline_in_temp_dir(self):
        # Build small synthetic dataset strictly inside temp dir to test trainer mechanics.
        rows = []
        for i in range(30):
            row = {col: 0 for col in NUMERIC_FEATURE_COLUMNS}
            row["is_parseable"] = 1
            row["url_length"] = 22 + (i % 5)
            row["domain_length"] = 14 + (i % 4)
            row["uses_https"] = 1
            row["domain_entropy"] = 2.6
            row["scheme"] = "https"
            row["public_suffix"] = "org"
            row["label"] = 0
            rows.append(row)
        for i in range(30):
            row = {col: 0 for col in NUMERIC_FEATURE_COLUMNS}
            row["is_parseable"] = 1
            row["url_length"] = 75 + (i % 10)
            row["domain_length"] = 28 + (i % 6)
            row["uses_https"] = 0
            row["is_ip_address"] = 1
            row["keyword_count"] = 2
            row["domain_entropy"] = 3.9
            row["scheme"] = "http"
            row["public_suffix"] = "xyz"
            row["label"] = 1
            rows.append(row)

        from sklearn.model_selection import train_test_split

        df = pd.DataFrame(rows)
        X_train, X_test, y_train, y_test = train_test_split(
            df[FEATURE_COLUMNS],
            df["label"],
            test_size=0.2,
            random_state=42,
            stratify=df["label"],
        )

        pipe = build_candidate_pipelines(fast_mode=True)["Logistic Regression"]
        pipe.fit(X_train, y_train)
        metrics, _ = evaluate_pipeline("Logistic Regression", pipe, X_test, y_test, 0.01)
        self.assertGreaterEqual(metrics["accuracy"], 0.9)

        with tempfile.TemporaryDirectory() as td:
            meta = {
                "model_version": MODEL_VERSION,
                "selected_model_name": "Logistic Regression",
                "feature_names": FEATURE_COLUMNS,
                "numeric_features": NUMERIC_FEATURE_COLUMNS,
                "categorical_features": CATEGORICAL_FEATURE_COLUMNS,
                "evaluation_metrics": metrics,
            }
            m_path, j_path = save_model_artifacts(pipe, meta, td)
            self.assertTrue(m_path.exists())
            self.assertTrue(j_path.exists())
            reloaded = PhishingURLPredictor(model_path=m_path, metadata_path=j_path)
            self.assertTrue(reloaded.loaded)
            pred = reloaded.predict_url("https://www.example.org")
            self.assertTrue(pred["available"])

    def test_flask_api_scan_includes_ml_and_rules_separately(self):
        url = "https://www.example.org"
        resp = self.client.post(
            "/api/scan",
            data={"qr_image": (_make_qr_bytes(url), "benign.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()["data"]
        self.assertIn("ml_prediction", data)
        self.assertIn("analysis", data)
        self.assertIn("overall", data)
        self.assertTrue(data["ml_prediction"]["available"])
        self.assertEqual(data["ml_prediction"]["predicted_label"], "Benign")
        self.assertFalse(data["analysis"]["is_ai_model"])

    def test_flask_html_scan_displays_ml_and_rule_sections_distinctly(self):
        url = "http://paypal.secure-verify.example.xyz/login/update"
        resp = self.client.post(
            "/scan",
            data={"qr_image": (_make_qr_bytes(url), "suspect.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"1. Machine Learning Prediction", resp.data)
        self.assertIn(b"2. Rule-Based Analysis", resp.data)
        self.assertIn(b"Overall Preliminary Security Assessment", resp.data)
        self.assertIn(b"Estimated Phishing Probability", resp.data)
        self.assertIn(b"not a guarantee of website safety", resp.data)
        self.assertNotIn(f'href="{url}"'.encode("utf-8"), resp.data)

    def test_flask_non_url_qr_skips_ml_cleanly(self):
        payload = "QCRCL Lab Notice — Room 302"
        resp = self.client.post(
            "/api/scan",
            data={"qr_image": (_make_qr_bytes(payload), "plain.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()["data"]
        self.assertFalse(data["ml_prediction"]["available"])
        self.assertEqual(data["ml_prediction"]["predicted_label"], "Not Applicable (Non-URL)")


if __name__ == "__main__":
    unittest.main()
