"""Machine Learning Inference Module for QCRCL (Day 4).

Loads the serialized Day 4 baseline phishing URL model ONCE and exposes safe,
feature-order-verified predictions for Flask and automated tests.

Important:
    - Never retrains the model during QR scanning.
    - Reuses Day 2's ``modules.url_feature_extractor.extract_url_features``.
    - Never presents a rule-based score as an ML probability.
    - Clearly warns that a benign prediction is NOT a guarantee of safety.
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import pandas as pd

from modules.url_feature_extractor import extract_url_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "phishing_url_model.pkl"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

SAFETY_WARNING = (
    "This system provides a preliminary machine learning-based assessment "
    "and is not a guarantee of website safety."
)


class PhishingURLPredictor:
    """Thread-safe wrapper around the saved scikit-learn phishing URL pipeline."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        metadata_path: str | Path = DEFAULT_METADATA_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.pipeline = None
        self.metadata: Dict[str, object] = {}
        self.feature_names: List[str] = []
        self.categorical_features: List[str] = []
        self.numeric_features: List[str] = []
        self.loaded: bool = False
        self.load_error: Optional[str] = None
        self.load()

    def load(self) -> bool:
        """Load the saved model pipeline and metadata JSON from disk."""
        self.loaded = False
        self.load_error = None
        self.pipeline = None

        if not self.model_path.exists():
            self.load_error = f"Model file not found: {self.model_path}"
            return False

        if not self.metadata_path.exists():
            self.load_error = f"Model metadata file not found: {self.metadata_path}"
            return False

        try:
            with open(self.metadata_path, "r", encoding="utf-8") as fh:
                self.metadata = json.load(fh)
            self.pipeline = joblib.load(self.model_path)
            # Single-row inference is faster and avoids joblib parallel warnings with n_jobs=1.
            clf = getattr(self.pipeline, "named_steps", {}).get("classifier")
            if clf is not None and hasattr(clf, "n_jobs"):
                clf.n_jobs = 1
            self.feature_names = list(self.metadata.get("feature_names") or [])
            self.numeric_features = list(self.metadata.get("numeric_features") or [])
            self.categorical_features = list(self.metadata.get("categorical_features") or [])

            if not self.feature_names:
                self.load_error = "Model metadata is missing 'feature_names'."
                return False

            self.loaded = True
            return True
        except Exception as exc:
            self.pipeline = None
            self.load_error = f"Failed to load saved ML model: {exc}"
            return False

    def get_status(self) -> Dict[str, object]:
        """Return honest model availability metadata for Flask health & dashboard."""
        return {
            "loaded": self.loaded,
            "model_name": self.metadata.get("selected_model_name") if self.loaded else None,
            "model_version": self.metadata.get("model_version") if self.loaded else None,
            "training_date": self.metadata.get("saved_at") if self.loaded else None,
            "feature_count": len(self.feature_names) if self.loaded else 0,
            "error": self.load_error,
        }

    def build_feature_row(self, extracted_features: Dict[str, object]) -> pd.DataFrame:
        """Convert Day 2's ``extract_url_features()`` dict into a strictly ordered 1-row DataFrame."""
        if not isinstance(extracted_features, dict) or not extracted_features:
            raise ValueError("Extracted URL features dictionary is empty or invalid.")

        basic = extracted_features.get("basic_features") or {}
        sec = extracted_features.get("security_features") or {}
        dom = extracted_features.get("domain_features") or {}
        struct = extracted_features.get("structure_features") or {}
        brand = dom.get("brand_impersonation") or {}

        raw_map: Dict[str, object] = {
            "is_parseable": int(bool(extracted_features.get("is_parseable", False))),
            "url_length": int(basic.get("url_length", len(str(extracted_features.get("raw_url", ""))))),
            "domain_length": int(basic.get("domain_length", 0)),
            "subdomain_count": int(basic.get("subdomain_count", 0)),
            "dot_count": int(basic.get("dot_count", 0)),
            "hyphen_count": int(basic.get("hyphen_count", 0)),
            "total_hyphen_count": int(basic.get("total_hyphen_count", 0)),
            "digit_count": int(basic.get("digit_count", 0)),
            "domain_digit_count": int(basic.get("domain_digit_count", 0)),
            "special_char_count": int(basic.get("special_char_count", 0)),
            "path_segment_count": int(basic.get("path_segment_count", 0)),
            "query_param_count": int(basic.get("query_param_count", 0)),
            "has_fragment": int(bool(basic.get("has_fragment", False))),
            "uses_https": int(bool(sec.get("uses_https", False))),
            "assumed_scheme": int(bool(sec.get("assumed_scheme", False))),
            "is_ip_address": int(bool(sec.get("is_ip_address", False))),
            "has_at_symbol": int(bool(sec.get("has_at_symbol", False))),
            "at_in_authority": int(bool(sec.get("at_in_authority", False))),
            "has_suspicious_encoding": int(bool(sec.get("has_suspicious_encoding", False))),
            "percent_encoded_count": int(sec.get("percent_encoded_count", 0)),
            "is_punycode": int(bool(sec.get("is_punycode", False))),
            "has_suspicious_domain_pattern": int(bool(sec.get("has_suspicious_domain_pattern", False))),
            "domain_entropy": float(sec.get("domain_entropy", 0.0)),
            "uses_non_standard_port": int(bool(sec.get("uses_non_standard_port", False))),
            "is_shortener": int(bool(sec.get("is_shortener", False))),
            "keyword_count": int(sec.get("keyword_count", 0)),
            "has_double_slash_in_path": int(bool(sec.get("has_double_slash_in_path", False))),
            "has_whitespace_or_control": int(bool(sec.get("has_whitespace_or_control", False))),
            "is_private_or_local": int(bool(dom.get("is_private_or_local", False))),
            "brand_impersonation_detected": int(bool(brand.get("detected", False))),
            # Day 5 extended features (used only when listed in model_metadata.json feature_names).
            "path_length": int(struct.get("path_length", 0)),
            "query_length": int(struct.get("query_length", 0)),
            "url_entropy": float(struct.get("url_entropy", 0.0)),
            "domain_digit_ratio": float(struct.get("domain_digit_ratio", 0.0)),
            "url_special_char_ratio": float(struct.get("url_special_char_ratio", 0.0)),
            "has_suspicious_path_or_query": int(bool(struct.get("has_suspicious_path_or_query", False))),
            "has_suspicious_tld": int(bool(struct.get("has_suspicious_tld", False))),
            "is_institutional_tld": int(bool(struct.get("is_institutional_tld", False))),
            "max_consonant_run": int(struct.get("max_consonant_run", 0)),
            "has_www_prefix": int(bool(struct.get("has_www_prefix", False))),
            "scheme": str(sec.get("scheme") or "unknown"),
            "public_suffix": str(dom.get("public_suffix") or "none"),
        }

        missing = [col for col in self.feature_names if col not in raw_map]
        if missing:
            raise ValueError(f"Model feature mismatch — missing extracted feature(s): {missing}")

        ordered = {col: raw_map[col] for col in self.feature_names}
        return pd.DataFrame([ordered], columns=self.feature_names)

    def predict_url(
        self,
        raw_url: str,
        extracted_features: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        """Predict whether a URL is Benign (0) or Phishing (1) using the saved ML model."""
        if not self.loaded or self.pipeline is None:
            return {
                "available": False,
                "predicted_class": None,
                "predicted_label": "Unavailable",
                "phishing_probability": None,
                "benign_probability": None,
                "ml_risk_level": "info",
                "model_name": None,
                "model_version": None,
                "probability_note": "No trained ML model is loaded.",
                "warning": SAFETY_WARNING,
                "error": self.load_error or "Model is not loaded.",
            }

        url_text = (raw_url or "").strip()
        if not url_text:
            return {
                "available": False,
                "predicted_class": None,
                "predicted_label": "Invalid Input",
                "phishing_probability": None,
                "benign_probability": None,
                "ml_risk_level": "info",
                "model_name": self.metadata.get("selected_model_name"),
                "model_version": self.metadata.get("model_version"),
                "probability_note": "Empty URL cannot be scored by the ML model.",
                "warning": SAFETY_WARNING,
                "error": "URL string is empty.",
            }

        try:
            feats = extracted_features if extracted_features is not None else extract_url_features(url_text)
            if not feats.get("is_parseable", False):
                return {
                    "available": False,
                    "predicted_class": None,
                    "predicted_label": "Unparseable URL",
                    "phishing_probability": None,
                    "benign_probability": None,
                    "ml_risk_level": "moderate",
                    "model_name": self.metadata.get("selected_model_name"),
                    "model_version": self.metadata.get("model_version"),
                    "probability_note": "Malformed URL could not be parsed cleanly for ML inference.",
                    "warning": SAFETY_WARNING,
                    "error": str(feats.get("parse_error") or "URL is not parseable."),
                }

            X_row = self.build_feature_row(feats)
            raw_preds = self.pipeline.predict(X_row)
            if raw_preds is None or len(raw_preds) != 1:
                raise ValueError("Model returned an unexpected prediction shape.")
            pred_class = int(raw_preds[0])
            if pred_class not in (0, 1):
                raise ValueError(f"Model returned an unexpected class label: {pred_class}")

            phishing_prob: Optional[float] = None
            benign_prob: Optional[float] = None
            prob_note = "Model does not expose predict_proba()."

            if hasattr(self.pipeline, "predict_proba"):
                proba_matrix = self.pipeline.predict_proba(X_row)
                if proba_matrix is None or len(proba_matrix) != 1:
                    raise ValueError("Model returned an unexpected probability shape.")
                probs = proba_matrix[0]
                classes = list(getattr(self.pipeline, "classes_", [0, 1]))
                if 1 in classes and 0 in classes:
                    p_val = float(probs[classes.index(1)])
                    b_val = float(probs[classes.index(0)])
                    if not (math.isfinite(p_val) and math.isfinite(b_val)):
                        raise ValueError("Model returned non-finite (NaN/Inf) probability values.")
                    if not (0.0 <= p_val <= 1.0 and 0.0 <= b_val <= 1.0):
                        raise ValueError("Model returned out-of-range probability values outside [0, 1].")
                    phishing_prob = round(p_val, 4)
                    benign_prob = round(b_val, 4)
                    prob_note = (
                        "Estimated phishing probability from the trained URL classifier "
                        "(not separately Platt/isotonic-calibrated; not a guarantee of safety)."
                    )

            if phishing_prob is not None:
                if phishing_prob >= 0.70:
                    ml_level = "high"
                elif phishing_prob >= 0.35:
                    ml_level = "moderate"
                else:
                    ml_level = "low"
            else:
                ml_level = "high" if pred_class == 1 else "low"

            return {
                "available": True,
                "predicted_class": pred_class,
                "predicted_label": "Phishing" if pred_class == 1 else "Benign",
                "phishing_probability": phishing_prob,
                "benign_probability": benign_prob,
                "ml_risk_level": ml_level,
                "model_name": self.metadata.get("selected_model_name"),
                "model_version": self.metadata.get("model_version"),
                "feature_count_used": len(self.feature_names),
                "probability_note": prob_note,
                "warning": SAFETY_WARNING,
                "error": None,
            }
        except Exception as exc:
            return {
                "available": False,
                "predicted_class": None,
                "predicted_label": "Inference Error",
                "phishing_probability": None,
                "benign_probability": None,
                "ml_risk_level": "info",
                "model_name": self.metadata.get("selected_model_name"),
                "model_version": self.metadata.get("model_version"),
                "probability_note": "ML inference could not be completed safely.",
                "warning": SAFETY_WARNING,
                "error": f"Feature or inference error: {exc}",
            }


# Cached singleton instance loaded once per process (reused across all Flask scans).
_PREDICTOR_INSTANCE: Optional[PhishingURLPredictor] = None


def get_predictor(force_reload: bool = False) -> PhishingURLPredictor:
    """Return the cached singleton ``PhishingURLPredictor`` instance."""
    global _PREDICTOR_INSTANCE
    if _PREDICTOR_INSTANCE is None or force_reload:
        _PREDICTOR_INSTANCE = PhishingURLPredictor()
    return _PREDICTOR_INSTANCE
