"""QCRCL — Context-Route Consistency Learning for Explainable QR Code Risk Detection.

Day 1 Foundation Application (Flask Backend).

Features included in Day 1:
    - Secure QR image upload (extension + content validation + size limit)
    - QR decoding using OpenCV (optional pyzbar fallback)
    - Offline URL syntax validation and payload classification
    - Preliminary rule-based indicator checks (NOT a trained AI/ML model)
    - Safe result rendering (never auto-opens or executes decoded payloads)
    - Optional JSON API endpoint (/api/scan) for testing and future expansion
"""

import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

from modules.dataset_analysis import load_summary_json
from modules.domain_intelligence import analyze_domain_intelligence
from modules.ml_predictor import get_predictor
from modules.qr_decoder import decode_qr_image
from modules.redirect_analyzer import analyze_redirects
from modules.risk_analyzer import analyze_preliminary_risk
from modules.url_analyzer import analyze_url_risk
from modules.url_feature_extractor import extract_url_features
from modules.url_validator import validate_qr_content

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
DATASET_SUMMARY_PATH = BASE_DIR / "data" / "processed" / "dataset_summary.json"


def _get_model_status() -> Dict[str, object]:
    """Return cached ML model loading metadata (loads once per process)."""
    return get_predictor().get_status()


def _get_dataset_status() -> Dict[str, object]:
    """Load real processed dataset metadata for the dashboard (no fake stats)."""
    summary = load_summary_json(DATASET_SUMMARY_PATH)
    model_status = _get_model_status()
    ml_label = (
        f"Trained & Loaded ({model_status['model_name']})"
        if model_status["loaded"]
        else "Not Loaded (Run scripts/train_model.py)"
    )

    if not summary:
        return {
            "ready": False,
            "name": "No dataset processed yet",
            "total_samples": 0,
            "benign_samples": 0,
            "phishing_samples": 0,
            "total_features": 0,
            "ml_status": ml_label,
        }

    counts = summary.get("processed_counts") or {}
    feat_info = summary.get("feature_info") or {}
    ds_info = summary.get("dataset_info") or {}
    return {
        "ready": True,
        "name": ds_info.get("name", "Processed Dataset"),
        "total_samples": int(counts.get("total_samples", 0)),
        "benign_samples": int(counts.get("benign_samples", 0)),
        "phishing_samples": int(counts.get("phishing_samples", 0)),
        "total_features": int(feat_info.get("total_features", 0)),
        "ml_status": ml_label,
    }

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp", "gif"}
ALLOWED_PIL_FORMATS = {"PNG", "JPEG", "WEBP", "BMP", "GIF"}
MAX_UPLOAD_MB = 5
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# Strict pattern for generated preview filenames served from /uploads/<name>.
SAFE_STORED_FILENAME_RE = re.compile(r"^[0-9a-f]{32}\.(png|jpg|jpeg|webp|bmp|gif)$")

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("QCRCL_SECRET_KEY", os.urandom(32))
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


# ---------------------------------------------------------------------------
# Security Response Headers
# ---------------------------------------------------------------------------
@app.after_request
def apply_security_headers(response):
    """Attach baseline security headers to every HTTP response."""
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


# ---------------------------------------------------------------------------
# File Validation & Processing Helpers
# ---------------------------------------------------------------------------
def _allowed_extension(filename: str) -> bool:
    """Return True if filename has a supported image extension."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def _verify_image_integrity(file_path: Path) -> bool:
    """Confirm the saved file is genuinely a supported image using Pillow."""
    try:
        with Image.open(file_path) as img:
            img_format = (img.format or "").upper()
            if img_format not in ALLOWED_PIL_FORMATS:
                return False
            img.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def _save_validated_upload(file_storage) -> Tuple[Optional[Path], Optional[str], Optional[str], Optional[str]]:
    """Validate and safely store an uploaded QR image.

    Returns:
        Tuple of (saved_path, stored_filename, original_filename, error_message).
    """
    if file_storage is None or not file_storage.filename:
        return None, None, None, "Please select a QR code image file before scanning."

    original_name = secure_filename(file_storage.filename)
    if not original_name or not _allowed_extension(original_name):
        allowed_list = ", ".join(sorted(ext.upper() for ext in ALLOWED_EXTENSIONS))
        return (
            None,
            None,
            original_name or None,
            f"Unsupported file format. Please upload an image ({allowed_list}).",
        )

    ext = original_name.rsplit(".", 1)[1].lower()
    stored_filename = f"{uuid.uuid4().hex}.{ext}"
    saved_path = UPLOAD_FOLDER / stored_filename

    try:
        file_storage.save(str(saved_path))
    except OSError:
        return None, None, original_name, "Could not save the uploaded file on the server."

    # Reject empty files.
    if saved_path.stat().st_size == 0:
        saved_path.unlink(missing_ok=True)
        return None, None, original_name, "The uploaded file is empty."

    # Verify the file bytes actually represent a supported image format.
    if not _verify_image_integrity(saved_path):
        saved_path.unlink(missing_ok=True)
        return (
            None,
            None,
            original_name,
            "The uploaded file does not appear to be a valid or supported image.",
        )

    return saved_path, stored_filename, original_name, None


def _run_day1_pipeline(
    file_storage,
    check_redirects: bool = False,
) -> Tuple[Optional[Dict[str, object]], Optional[str], int]:
    """Execute the full Day 1–6 QR inspection pipeline.

    Preserves Day 1–5 output keys (``decode``, ``validation``, ``risk``,
    ``features``, ``ml_prediction``, ``analysis``, ``overall``) and adds
    Day 6 keys (``domain_intelligence``, ``redirect_analysis``) without
    double-counting features or changing the Day 5 ML feature schema.
    """
    saved_path, stored_filename, original_name, upload_error = _save_validated_upload(file_storage)
    if upload_error or saved_path is None or stored_filename is None:
        return None, upload_error, 400

    decode_result = decode_qr_image(str(saved_path))
    if not decode_result["success"] or not decode_result["decoded_text"]:
        # Clean up unreadable images so disk space is not wasted.
        saved_path.unlink(missing_ok=True)
        return None, str(decode_result["error"] or "Could not read a QR code from this image."), 422

    decoded_text = str(decode_result["decoded_text"])
    validation_result = validate_qr_content(decoded_text)
    risk_result = analyze_preliminary_risk(validation_result)

    # Day 2: Extract URL features and run rule-based risk scoring for URL/malformed-URL payloads.
    url_features = None
    ml_prediction = None
    content_type = str(validation_result.get("content_type", ""))
    is_url_candidate = bool(validation_result.get("is_http_https", False) or content_type == "malformed_url")

    if is_url_candidate:
        target_for_features = str(validation_result.get("raw_content", decoded_text))
        url_features = extract_url_features(target_for_features)
        # Day 4: Run cached baseline ML classifier alongside rule-based analysis.
        predictor = get_predictor()
        ml_prediction = predictor.predict_url(target_for_features, extracted_features=url_features)
    else:
        ml_prediction = {
            "available": False,
            "predicted_class": None,
            "predicted_label": "Not Applicable (Non-URL)",
            "phishing_probability": None,
            "benign_probability": None,
            "ml_risk_level": "info",
            "model_name": _get_model_status().get("model_name"),
            "model_version": _get_model_status().get("model_version"),
            "probability_note": "ML URL classifier only evaluates HTTP/HTTPS URLs.",
            "warning": "This system provides a preliminary machine learning-based assessment and is not a guarantee of website safety.",
            "error": None,
        }

    analysis_result = analyze_url_risk(validation_result, url_features)

    # Day 6: Domain intelligence (offline) + optional SSRF-safe redirect analysis.
    if is_url_candidate:
        target_url = str(validation_result.get("normalized_url") or validation_result.get("raw_content", decoded_text))
        domain_intel = analyze_domain_intelligence(target_url, extracted_features=url_features)
        redirect_info = analyze_redirects(target_url, enabled=check_redirects)
    else:
        domain_intel = analyze_domain_intelligence("", extracted_features=None)
        redirect_info = analyze_redirects("", enabled=False)

    # Overall preliminary security assessment clearly combining (not double-counting) ML + Rules + Runtime Redirects.
    if ml_prediction.get("available") and analysis_result.get("is_url_scored"):
        ml_lvl = str(ml_prediction.get("ml_risk_level", "low"))
        rule_lvl = str(analysis_result.get("risk_level", "low"))
        severity_rank = {"info": 0, "low": 1, "moderate": 2, "high": 3, "critical": 4}
        highest_rank = max(severity_rank.get(ml_lvl, 0), severity_rank.get(rule_lvl, 0))
        # Only genuinely NEW runtime redirect signals can elevate overall concern here.
        if redirect_info.get("https_downgrade"):
            highest_rank = max(highest_rank, 3)
        elif redirect_info.get("excessive_redirects") or redirect_info.get("status") == "blocked_for_safety":
            highest_rank = max(highest_rank, 2)
        if highest_rank >= 4 or (ml_lvl == "high" and rule_lvl == "high"):
            overall_label = "High / Critical Preliminary Alert"
            overall_level = "critical" if highest_rank >= 4 else "high"
        elif highest_rank == 3:
            overall_label = "High Preliminary Alert"
            overall_level = "high"
        elif highest_rank == 2:
            overall_label = "Moderate Preliminary Caution"
            overall_level = "moderate"
        else:
            overall_label = "Low Preliminary Risk"
            overall_level = "low"
        overall_note = (
            f"Combined preliminary status taking the higher concern across the ML prediction "
            f"({ml_prediction['predicted_label']}), rule-based analysis ({analysis_result['classification']}), "
            f"and runtime redirect status ({redirect_info['status_label']}). "
            f"Domain intelligence indicators are reported separately to avoid double-counting."
        )
    else:
        overall_label = str(analysis_result.get("classification", "Informational"))
        overall_level = str(analysis_result.get("risk_level", "info"))
        overall_note = "Derived from offline content classification and rule-based checks (ML URL classifier not applicable or unavailable)."

    # Build plain-language explanation combining ML verdict + top suspicious indicators (kept distinct).
    explanation_points = []
    if ml_prediction.get("available"):
        prob_val = ml_prediction.get("phishing_probability")
        if ml_prediction.get("predicted_label") == "Phishing":
            explanation_points.append(
                f"The trained ML model classified this URL as Phishing "
                + (f"(model score: {prob_val * 100:.1f}%, not a guaranteed real-world probability)." if prob_val is not None else ".")
            )
        else:
            explanation_points.append(
                f"The trained ML model classified this URL as Benign "
                + (f"(model phishing score: {prob_val * 100:.1f}%, not a guarantee of safety)." if prob_val is not None else ".")
            )

    if analysis_result.get("indicators"):
        for top_ind in analysis_result["indicators"][:3]:
            explanation_points.append(f"{top_ind['name']}: {top_ind['explanation']}")

    if redirect_info.get("https_downgrade"):
        explanation_points.append("Redirect Alert: Detected an HTTPS-to-HTTP downgrade along the redirect chain.")
    elif redirect_info.get("shortener_redirect_detected"):
        explanation_points.append(
            f"Redirect Alert: Shortener '{redirect_info['original_hostname']}' redirected to '{redirect_info['final_hostname']}'."
        )
    elif not explanation_points:
        explanation_points.append(str(analysis_result.get("reasons", ["No suspicious offline indicators detected."])[0]))

    overall_assessment = {
        "label": overall_label,
        "level": overall_level,
        "note": overall_note,
        "explanations": explanation_points,
        "warning": (
            "Automated analysis cannot guarantee website safety. "
            "This system provides a preliminary machine learning-based and rule-based assessment only."
        ),
    }

    file_size_kb = round(saved_path.stat().st_size / 1024, 1)
    scan_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    payload: Dict[str, object] = {
        "scan_id": stored_filename.split(".", 1)[0][:12].upper(),
        "timestamp": scan_timestamp,
        "file_info": {
            "original_name": original_name,
            "stored_filename": stored_filename,
            "preview_url": url_for("serve_upload", filename=stored_filename),
            "size_kb": file_size_kb,
            "image_size": decode_result["image_size"],
        },
        "decode": decode_result,
        "validation": validation_result,
        "risk": risk_result,
        "features": url_features,
        "ml_prediction": ml_prediction,
        "analysis": analysis_result,
        "domain_intelligence": domain_intel,
        "redirect_analysis": redirect_info,
        "overall": overall_assessment,
    }
    return payload, None, 200


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    """Render the QCRCL upload and overview dashboard."""
    return render_template(
        "index.html",
        max_upload_mb=MAX_UPLOAD_MB,
        allowed_extensions=sorted(ext.upper() for ext in ALLOWED_EXTENSIONS),
        dataset_status=_get_dataset_status(),
        error_message=None,
    )


@app.route("/scan", methods=["POST"])
def scan():
    """Handle QR image upload form submission and render the preliminary result page."""
    file_storage = request.files.get("qr_image")
    check_redirects = request.form.get("check_redirects", "").lower() in ("1", "true", "on", "yes")
    result, error_message, status_code = _run_day1_pipeline(
        file_storage, check_redirects=check_redirects
    )

    if error_message or result is None:
        return (
            render_template(
                "index.html",
                max_upload_mb=MAX_UPLOAD_MB,
                allowed_extensions=sorted(ext.upper() for ext in ALLOWED_EXTENSIONS),
                dataset_status=_get_dataset_status(),
                error_message=error_message,
            ),
            status_code,
        )

    return render_template("result.html", result=result)


@app.route("/result", methods=["GET"])
def result_redirect():
    """Redirect direct GET visits to /result back to the scanner homepage."""
    return redirect(url_for("index"))


@app.route("/api/scan", methods=["POST"])
def api_scan():
    """JSON API endpoint running the full Day 1–6 pipeline for testing and integration."""
    file_storage = request.files.get("qr_image")
    check_redirects = request.form.get("check_redirects", "").lower() in ("1", "true", "on", "yes")
    result, error_message, status_code = _run_day1_pipeline(
        file_storage, check_redirects=check_redirects
    )
    if error_message or result is None:
        return jsonify({"success": False, "error": error_message}), status_code
    return jsonify({"success": True, "data": result}), 200


@app.route("/uploads/<filename>", methods=["GET"])
def serve_upload(filename: str):
    """Serve only server-generated safe preview image filenames from uploads/."""
    if not SAFE_STORED_FILENAME_RE.match(filename):
        return jsonify({"error": "Invalid file reference."}), 404
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/health", methods=["GET"])
def health():
    """Simple health check endpoint reporting actual ML model & dataset status."""
    model_status = _get_model_status()
    return jsonify(
        {
            "status": "ok",
            "project": "QCRCL",
            "phase": "Day 6 — Domain Intelligence & Safe Redirect Analysis",
            "ai_model_loaded": bool(model_status["loaded"]),
            "ml_model_name": model_status["model_name"],
            "ml_model_version": model_status["model_version"],
            "dataset_ready": _get_dataset_status()["ready"],
        }
    )


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------
@app.errorhandler(413)
def file_too_large(_error):
    """Return a clear message when an uploaded file exceeds MAX_CONTENT_LENGTH."""
    message = f"File is too large. Maximum allowed upload size is {MAX_UPLOAD_MB} MB."
    if request.path.startswith("/api/"):
        return jsonify({"success": False, "error": message}), 413
    return (
        render_template(
            "index.html",
            max_upload_mb=MAX_UPLOAD_MB,
            allowed_extensions=sorted(ext.upper() for ext in ALLOWED_EXTENSIONS),
            dataset_status=_get_dataset_status(),
            error_message=message,
        ),
        413,
    )


@app.errorhandler(404)
def not_found(_error):
    """Handle unknown routes gracefully."""
    if request.path.startswith("/api/"):
        return jsonify({"success": False, "error": "Endpoint not found."}), 404
    return (
        render_template(
            "index.html",
            max_upload_mb=MAX_UPLOAD_MB,
            allowed_extensions=sorted(ext.upper() for ext in ALLOWED_EXTENSIONS),
            dataset_status=_get_dataset_status(),
            error_message="The page you requested was not found. Use the scanner below.",
        ),
        404,
    )


@app.errorhandler(500)
def server_error(_error):
    """Handle unexpected server errors without leaking stack traces."""
    message = "An unexpected error occurred while processing the QR image. Please try again."
    if request.path.startswith("/api/"):
        return jsonify({"success": False, "error": message}), 500
    return (
        render_template(
            "index.html",
            max_upload_mb=MAX_UPLOAD_MB,
            allowed_extensions=sorted(ext.upper() for ext in ALLOWED_EXTENSIONS),
            dataset_status=_get_dataset_status(),
            error_message=message,
        ),
        500,
    )


if __name__ == "__main__":
    # Debug mode is controlled by environment variable; default False for safer local runs.
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="127.0.0.1", port=5000, debug=debug_mode)
