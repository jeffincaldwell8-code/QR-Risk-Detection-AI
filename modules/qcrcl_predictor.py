"""QCRCL Consistency Model Inference Wrapper (Day 9).

Loads ``models/qcrcl_consistency_model.pkl`` ONCE (separate from the Day 5
phishing URL model!) and predicts context-route consistency for live Flask scans.

Important honesty rules:
    - Keeps consistency prediction strictly SEPARATE from phishing classification.
    - Gracefully returns available=False if the model file is missing or corrupt.
    - Clearly labels predictions as experimental / trained on synthetic data.
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import pandas as pd

from modules.qcrcl_feature_extractor import QCRCL_ALL_FEATURES, extract_qcrcl_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QCRCL_MODEL_PATH = PROJECT_ROOT / "models" / "qcrcl_consistency_model.pkl"
DEFAULT_QCRCL_META_PATH = PROJECT_ROOT / "models" / "qcrcl_model_metadata.json"

EXPERIMENTAL_WARNING = (
    "Experimental QCRCL consistency model trained on a controlled synthetic dataset "
    "(NOT validated on real paired QR-poster/website data). "
    "Consistency prediction is separate from phishing classification."
)


class QCRCLConsistencyPredictor:
    """Cached wrapper around the saved Day 9 QCRCL scikit-learn consistency pipeline."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_QCRCL_MODEL_PATH,
        metadata_path: str | Path = DEFAULT_QCRCL_META_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.pipeline = None
        self.metadata: Dict[str, object] = {}
        self.feature_names: List[str] = []
        self.loaded: bool = False
        self.load_error: Optional[str] = None
        self.load()

    def load(self) -> bool:
        self.loaded = False
        self.load_error = None
        self.pipeline = None

        if not self.model_path.exists():
            self.load_error = f"QCRCL model file not found: {self.model_path}"
            return False
        if not self.metadata_path.exists():
            self.load_error = f"QCRCL metadata file not found: {self.metadata_path}"
            return False

        try:
            with open(self.metadata_path, "r", encoding="utf-8") as fh:
                self.metadata = json.load(fh)
            self.pipeline = joblib.load(self.model_path)
            clf = getattr(self.pipeline, "named_steps", {}).get("classifier")
            if clf is not None and hasattr(clf, "n_jobs"):
                clf.n_jobs = 1
            self.feature_names = list(self.metadata.get("feature_names") or QCRCL_ALL_FEATURES)
            self.loaded = True
            return True
        except Exception as exc:
            self.pipeline = None
            self.load_error = f"Failed to load QCRCL model: {exc}"
            return False

    def get_status(self) -> Dict[str, object]:
        return {
            "loaded": self.loaded,
            "model_name": self.metadata.get("selected_model_name") if self.loaded else None,
            "model_version": self.metadata.get("model_version") if self.loaded else None,
            "is_synthetic_trained": bool(self.metadata.get("trained_on_synthetic", True)) if self.loaded else None,
            "error": self.load_error,
        }

    def predict_consistency(
        self,
        context_data: Dict[str, object],
        context_purpose: Dict[str, object],
        destination_purpose: Dict[str, object],
        website_content: Optional[Dict[str, object]] = None,
        redirect_analysis: Optional[Dict[str, object]] = None,
        url_analysis: Optional[Dict[str, object]] = None,
        domain_intelligence: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        """Predict context-route consistency (1=Consistent, 0=Mismatch) when evidence suffices."""
        if not self.loaded or self.pipeline is None:
            return {
                "available": False,
                "predicted_class": None,
                "predicted_label": "Unavailable",
                "consistent_probability": None,
                "mismatch_probability": None,
                "model_name": None,
                "model_version": None,
                "is_experimental": True,
                "limitation_note": EXPERIMENTAL_WARNING,
                "error": self.load_error or "QCRCL consistency model is not loaded.",
            }

        ctx_avail = bool(context_data.get("context_available"))
        ctx_p = str(context_purpose.get("detected_purpose") or "Unknown purpose")
        dst_p = str(destination_purpose.get("detected_purpose") or "Unknown purpose")

        # Never force a prediction when context is missing or destination purpose is unknown!
        if not ctx_avail or ctx_p == "Unknown purpose" or dst_p == "Unknown purpose":
            return {
                "available": False,
                "predicted_class": None,
                "predicted_label": "Insufficient Evidence",
                "consistent_probability": None,
                "mismatch_probability": None,
                "model_name": self.metadata.get("selected_model_name"),
                "model_version": self.metadata.get("model_version"),
                "is_experimental": True,
                "limitation_note": (
                    "Skipped ML consistency scoring because context text is missing "
                    "or destination purpose is unknown."
                ),
                "error": None,
            }

        web = website_content or {}
        redir = redirect_analysis or {}
        rules = url_analysis or {}
        dom = domain_intelligence or {}

        redirect_inds = []
        if redir.get("hostname_changed"):
            redirect_inds.append("hostname_changed")
        if redir.get("https_downgrade"):
            redirect_inds.append("https_downgrade")
        if redir.get("shortener_redirect_detected"):
            redirect_inds.append("shortener_redirect")

        feat_dict = extract_qcrcl_features(
            context_text=context_data.get("context_text", ""),
            context_purpose=ctx_p,
            destination_title=web.get("website_title", ""),
            destination_text=web.get("meta_description", ""),
            destination_purpose=dst_p,
            website_behavior_indicators=destination_purpose.get("behavior_indicators") or [],
            redirect_indicators=redirect_inds,
            website_content_available=int(bool(destination_purpose.get("website_available"))),
            url_risk_indicator_count=int(rules.get("indicator_count", 0) or 0),
            domain_risk_indicator_count=int(dom.get("indicator_count", 0) or 0),
        )

        try:
            missing = [c for c in self.feature_names if c not in feat_dict]
            if missing:
                raise ValueError(f"QCRCL feature mismatch — missing: {missing}")

            X_row = pd.DataFrame([{c: feat_dict[c] for c in self.feature_names}], columns=self.feature_names)
            raw_preds = self.pipeline.predict(X_row)
            if raw_preds is None or len(raw_preds) != 1:
                raise ValueError("QCRCL model returned an unexpected prediction shape.")
            pred_cls = int(raw_preds[0])
            if pred_cls not in (0, 1):
                raise ValueError(f"QCRCL model returned unexpected class label: {pred_cls}")

            consistent_prob = None
            mismatch_prob = None
            if hasattr(self.pipeline, "predict_proba"):
                proba_matrix = self.pipeline.predict_proba(X_row)
                if proba_matrix is None or len(proba_matrix) != 1:
                    raise ValueError("QCRCL model returned an unexpected probability shape.")
                probs = proba_matrix[0]
                classes = list(getattr(self.pipeline, "classes_", [0, 1]))
                if 1 in classes and 0 in classes:
                    c_val = float(probs[classes.index(1)])
                    m_val = float(probs[classes.index(0)])
                    if not (math.isfinite(c_val) and math.isfinite(m_val)):
                        raise ValueError("QCRCL model returned non-finite (NaN/Inf) probabilities.")
                    if not (0.0 <= c_val <= 1.0 and 0.0 <= m_val <= 1.0):
                        raise ValueError("QCRCL model returned out-of-range probabilities outside [0, 1].")
                    consistent_prob = round(c_val, 4)
                    mismatch_prob = round(m_val, 4)

            return {
                "available": True,
                "predicted_class": pred_cls,
                "predicted_label": "Consistent (Match)" if pred_cls == 1 else "Inconsistent (Mismatch)",
                "consistent_probability": consistent_prob,
                "mismatch_probability": mismatch_prob,
                "model_name": self.metadata.get("selected_model_name"),
                "model_version": self.metadata.get("model_version"),
                "feature_count_used": len(self.feature_names),
                "is_experimental": True,
                "limitation_note": EXPERIMENTAL_WARNING,
                "error": None,
            }
        except Exception as exc:
            return {
                "available": False,
                "predicted_class": None,
                "predicted_label": "Inference Error",
                "consistent_probability": None,
                "mismatch_probability": None,
                "model_name": self.metadata.get("selected_model_name"),
                "model_version": self.metadata.get("model_version"),
                "is_experimental": True,
                "limitation_note": EXPERIMENTAL_WARNING,
                "error": f"QCRCL inference failed: {exc}",
            }


_QCRCL_PREDICTOR: Optional[QCRCLConsistencyPredictor] = None


def get_qcrcl_predictor(force_reload: bool = False) -> QCRCLConsistencyPredictor:
    """Return cached singleton QCRCL consistency predictor."""
    global _QCRCL_PREDICTOR
    if _QCRCL_PREDICTOR is None or force_reload:
        _QCRCL_PREDICTOR = QCRCLConsistencyPredictor()
    return _QCRCL_PREDICTOR
