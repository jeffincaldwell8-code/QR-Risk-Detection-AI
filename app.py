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

import json
import os
import re
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

from modules.context_purpose_analyzer import classify_context_purpose
from modules.context_route_consistency import analyze_context_route_consistency
from modules.dataset_analysis import load_summary_json
from modules.destination_purpose_analyzer import analyze_destination_purpose
from modules.domain_intelligence import analyze_domain_intelligence
from modules.ml_predictor import get_predictor
from modules.qcrcl_explanation import build_qcrcl_explanations
from modules.qcrcl_predictor import get_qcrcl_predictor
from modules.qr_context_extractor import extract_qr_context
from modules.qr_decoder import decode_qr_image
from modules.redirect_analyzer import analyze_redirects
from modules.report_generator import (
    build_sanitized_report,
    generate_json_report_bytes,
    generate_pdf_report_bytes,
)
from modules.risk_analyzer import analyze_preliminary_risk
from modules.risk_explainer import build_unified_risk_intelligence
from modules.risk_explanation import build_risk_explanation
from modules.url_analyzer import analyze_url_risk
from modules.url_feature_extractor import extract_url_features
from modules.url_validator import validate_qr_content
from modules.website_content_analyzer import analyze_website_content

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
DATASET_SUMMARY_PATH = BASE_DIR / "data" / "processed" / "dataset_summary.json"
VALIDATION_SUMMARY_PATH = BASE_DIR / "reports" / "day11_validation_summary.json"


def _get_validation_summary() -> Optional[Dict[str, object]]:
    """Load real Day 11 development benchmark metrics if generated.

    Strictly represents offline development/benchmark tests — NEVER individual
    user QR scan results.
    """
    if not VALIDATION_SUMMARY_PATH.exists():
        return None
    try:
        with open(VALIDATION_SUMMARY_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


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
MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_DIMENSION = 8_000
MAX_MANUAL_CONTEXT_CHARS = 1000
MAX_REPORT_PAYLOAD_BYTES = 512 * 1024
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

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
    """Attach hardened security headers to every HTTP response (Day 11)."""
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-XSS-Protection"] = "0"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; "
        "font-src 'self'; "
        "object-src 'none'; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self'"
    )
    if request.path.startswith("/api/") or request.path in ("/scan", "/health"):
        response.headers["Cache-Control"] = "no-store, max-age=0"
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


def _verify_image_integrity(file_path: Path) -> Tuple[bool, Optional[str]]:
    """Confirm the saved file is genuinely a supported, safely sized image via Pillow."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(file_path) as img:
                img_format = (img.format or "").upper()
                if img_format not in ALLOWED_PIL_FORMATS:
                    return False, "The uploaded file does not appear to be a valid or supported image."
                width, height = img.size
                if (
                    width <= 0
                    or height <= 0
                    or width > MAX_IMAGE_DIMENSION
                    or height > MAX_IMAGE_DIMENSION
                    or (width * height) > MAX_IMAGE_PIXELS
                ):
                    return (
                        False,
                        "The uploaded image exceeds safe dimension or pixel limits and was rejected.",
                    )
                img.verify()
        return True, None
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        return False, "The uploaded image exceeds safe pixel limits and was rejected for safety."
    except (UnidentifiedImageError, OSError, ValueError):
        return False, "The uploaded file does not appear to be a valid or supported image."


def _sanitize_manual_context(raw_context: str) -> str:
    """Strip unsafe control characters and cap manual context text length."""
    text = (raw_context or "").strip()
    cleaned = "".join(ch for ch in text if ch in ("\n", "\t") or (ord(ch) >= 32 and ord(ch) != 127))
    return cleaned[:MAX_MANUAL_CONTEXT_CHARS]


def _save_validated_upload(file_storage) -> Tuple[Optional[Path], Optional[str], Optional[str], Optional[str]]:
    """Validate and safely store an uploaded QR image.

    Returns:
        Tuple of (saved_path, stored_filename, original_filename, error_message).
    """
    if file_storage is None or not file_storage.filename:
        return None, None, None, "Please select a QR code image file before scanning."

    if "\x00" in str(file_storage.filename):
        return None, None, None, "Invalid filename containing disallowed characters."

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

    # Defense-in-depth containment check against path traversal.
    try:
        if saved_path.resolve().parent != UPLOAD_FOLDER.resolve():
            return None, None, original_name, "Upload path validation failed."
    except OSError:
        return None, None, original_name, "Could not validate the upload destination."

    try:
        file_storage.save(str(saved_path))
    except OSError:
        return None, None, original_name, "Could not save the uploaded file on the server."

    # Reject empty files.
    if saved_path.stat().st_size == 0:
        saved_path.unlink(missing_ok=True)
        return None, None, original_name, "The uploaded file is empty."

    # Verify the file bytes actually represent a supported image format & safe pixel size.
    is_valid_img, img_err = _verify_image_integrity(saved_path)
    if not is_valid_img:
        saved_path.unlink(missing_ok=True)
        return (
            None,
            None,
            original_name,
            img_err or "The uploaded file does not appear to be a valid or supported image.",
        )

    return saved_path, stored_filename, original_name, None


def _run_day1_pipeline(
    file_storage,
    check_redirects: bool = False,
    check_website_content: bool = False,
    manual_context: str = "",
) -> Tuple[Optional[Dict[str, object]], Optional[str], int]:
    """Execute the full Day 1–8 QR inspection pipeline.

    Keeps the new Day 8 QCRCL context-route consistency output strictly separate
    from the existing Day 4/5 ML phishing model and Day 2 rule-based score.
    """
    manual_context = _sanitize_manual_context(manual_context)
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
        # Day 4/5: Run cached ML classifier defensively alongside rule-based analysis.
        try:
            predictor = get_predictor()
            ml_prediction = predictor.predict_url(target_for_features, extracted_features=url_features)
        except Exception:
            ml_prediction = {
                "available": False,
                "predicted_class": None,
                "predicted_label": "Unavailable",
                "phishing_probability": None,
                "benign_probability": None,
                "ml_risk_level": "info",
                "model_name": None,
                "model_version": None,
                "probability_note": "ML inference encountered an unexpected error; other checks continued.",
                "warning": "This system provides a preliminary machine learning-based assessment and is not a guarantee of website safety.",
                "error": "ML predictor unavailable for this scan.",
            }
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
        try:
            redirect_info = analyze_redirects(target_url, enabled=check_redirects)
        except Exception:
            redirect_info = analyze_redirects("", enabled=False)
            redirect_info["status"] = "error"
            redirect_info["status_label"] = "Analysis unavailable or blocked for safety"
            redirect_info["summary"] = "Redirect analysis encountered an unexpected error and was safely skipped."
            redirect_info["error"] = "Redirect analyzer error."
        # Day 7: Optional safe website HTML content inspection (SSRF-guarded, no JS/forms).
        dom_feats = domain_intel.get("domain_features") or {}
        domain_suspicious = (
            str(domain_intel.get("domain_risk_level")) in ("moderate", "high")
            or str(analysis_result.get("risk_level")) in ("moderate", "high", "critical")
        )
        hostname_unusual = bool(
            dom_feats.get("is_ip_address")
            or dom_feats.get("is_punycode")
            or dom_feats.get("brand_impersonation_detected")
            or dom_feats.get("has_suspicious_tld")
            or dom_feats.get("is_shortener")
        )
        redirected_suspicious = bool(
            redirect_info.get("https_downgrade")
            or redirect_info.get("shortener_redirect_detected")
            or redirect_info.get("excessive_redirects")
        )
        inspect_target = str(redirect_info.get("final_url") or target_url)
        try:
            website_content = analyze_website_content(
                inspect_target,
                enabled=check_website_content,
                domain_suspicious=domain_suspicious,
                hostname_unusual=hostname_unusual,
                redirected_suspicious=redirected_suspicious,
            )
        except Exception:
            website_content = analyze_website_content("", enabled=False)
            website_content["analysis_status"] = "Website content analysis unavailable."
            website_content["status_code"] = "error"
            website_content["error"] = "Website content analyzer encountered an unexpected error."
    else:
        domain_intel = analyze_domain_intelligence("", extracted_features=None)
        redirect_info = analyze_redirects("", enabled=False)
        website_content = analyze_website_content("", enabled=False)

    # Day 8: QCRCL Context-Route Consistency Analysis Foundation (separate from ML model).
    try:
        qr_context = extract_qr_context(image_path=saved_path, manual_context=manual_context)
    except Exception:
        qr_context = {
            "context_text": "",
            "purpose_keywords": [],
            "context_entities": [],
            "context_type": "unavailable",
            "context_source": "none",
            "context_available": False,
            "ocr_available": False,
            "extraction_status": "Context extraction encountered an unexpected error and was skipped.",
        }
    context_purpose = classify_context_purpose(qr_context)
    if is_url_candidate:
        dest_url = str(redirect_info.get("final_url") or validation_result.get("normalized_url") or decoded_text)
        destination_purpose = analyze_destination_purpose(
            url=dest_url,
            domain_intelligence=domain_intel,
            redirect_analysis=redirect_info,
            website_content=website_content,
        )
    else:
        destination_purpose = {
            "detected_purpose": "Unknown purpose",
            "relevant_keywords": [],
            "evidence_sources": [],
            "behavior_indicators": [],
            "final_hostname": "",
            "website_available": False,
            "match_strength": "none",
            "raw_match_score": 0.0,
            "is_ambiguous": False,
            "status": "insufficient_evidence",
            "candidate_purposes": [],
            "note": "Non-URL QR payload; destination purpose analysis applies to HTTP/HTTPS destinations.",
        }
    qcrcl_consistency = analyze_context_route_consistency(
        context_data=qr_context,
        context_purpose=context_purpose,
        destination_purpose=destination_purpose,
    )
    qcrcl_explanation = build_qcrcl_explanations(
        context_data=qr_context,
        context_purpose=context_purpose,
        destination_purpose=destination_purpose,
        consistency=qcrcl_consistency,
    )
    # Day 9: Experimental QCRCL ML consistency model (kept separate from Day 5 phishing model).
    try:
        qcrcl_ml = get_qcrcl_predictor().predict_consistency(
            context_data=qr_context,
            context_purpose=context_purpose,
            destination_purpose=destination_purpose,
            website_content=website_content,
            redirect_analysis=redirect_info,
            url_analysis=analysis_result,
            domain_intelligence=domain_intel,
        )
    except Exception:
        qcrcl_ml = {
            "available": False,
            "predicted_class": None,
            "predicted_label": "Unavailable",
            "consistent_probability": None,
            "mismatch_probability": None,
            "model_name": None,
            "model_version": None,
            "is_experimental": True,
            "limitation_note": "QCRCL consistency model encountered an unexpected error and was skipped.",
            "error": "QCRCL predictor error.",
        }

    # Day 7: Explainable Risk Assessment Engine (deduplicated evidence across all modules).
    explanation_report = build_risk_explanation(
        validation=validation_result,
        ml_prediction=ml_prediction,
        url_analysis=analysis_result,
        domain_intelligence=domain_intel,
        redirect_analysis=redirect_info,
        website_content=website_content,
    )

    qcrcl_bundle = {
        "context": qr_context,
        "context_purpose": context_purpose,
        "destination_purpose": destination_purpose,
        "consistency": qcrcl_consistency,
        "ml_consistency": qcrcl_ml,
        "explanation": qcrcl_explanation,
    }

    # Day 10: Unified Explainable Risk Intelligence (non-averaging, non-double-counting).
    risk_intelligence = build_unified_risk_intelligence(
        validation=validation_result,
        url_analysis=analysis_result,
        ml_prediction=ml_prediction,
        domain_intelligence=domain_intel,
        redirect_analysis=redirect_info,
        website_content=website_content,
        qcrcl=qcrcl_bundle,
        url_features=url_features,
    )

    overall_assessment = {
        "label": risk_intelligence["main_risk_classification"],
        "level": risk_intelligence["risk_level"],
        "note": risk_intelligence["aggregation_methodology"],
        "explanations": explanation_report["explanations"],
        "warning": explanation_report["safety_warning"],
    }

    file_size_kb = round(saved_path.stat().st_size / 1024, 1)
    scan_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    # Day 11: Real per-scan module execution status (strictly for this QR scan).
    redir_st = str(redirect_info.get("status") or "disabled")
    web_st = str(website_content.get("status_code") or "disabled")
    qcrcl_st = str(qcrcl_consistency.get("analysis_status") or "context_unavailable")
    module_execution_status = [
        {"stage": "1. Upload & Image Validation", "status": "completed", "detail": f"{file_size_kb} KB validated"},
        {"stage": "2. QR Code Decoding", "status": "completed", "detail": str(decode_result.get("decoder_used") or "OpenCV")},
        {"stage": "3. URL Feature Extraction", "status": "completed" if is_url_candidate else "not_applicable", "detail": "42 offline features" if is_url_candidate else "Non-URL payload"},
        {"stage": "4. Rule-Based URL Analysis", "status": "completed" if is_url_candidate else "not_applicable", "detail": str(analysis_result.get("classification"))},
        {"stage": "5. Baseline ML Classifier", "status": "completed" if ml_prediction.get("available") else ("not_applicable" if not is_url_candidate else "unavailable"), "detail": str(ml_prediction.get("predicted_label"))},
        {"stage": "6. Domain Intelligence", "status": "completed" if domain_intel.get("domain_analysis_status") == "completed" else "not_applicable", "detail": str(domain_intel.get("domain_risk_level") or "info").upper()},
        {"stage": "7. Redirect Analysis", "status": "skipped" if redir_st == "disabled" else ("blocked" if redir_st == "blocked_for_safety" else ("completed" if redir_st in ("completed", "no_redirect") else "unavailable")), "detail": str(redirect_info.get("status_label"))},
        {"stage": "8. Website Content Analysis", "status": "skipped" if web_st == "disabled" else ("completed" if web_st == "completed" else "unavailable"), "detail": str(website_content.get("analysis_status"))},
        {"stage": "9. QCRCL Context-Route", "status": "completed" if qcrcl_st == "completed" else "unavailable", "detail": str(qcrcl_consistency.get("consistency_status"))},
        {"stage": "10. Explainable Risk Synthesis", "status": "completed", "detail": str(risk_intelligence.get("main_risk_classification"))},
    ]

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
        "website_content": website_content,
        "explanation_report": explanation_report,
        "qcrcl": qcrcl_bundle,
        "risk_intelligence": risk_intelligence,
        "module_execution_status": module_execution_status,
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
        validation_summary=_get_validation_summary(),
        error_message=None,
    )


@app.route("/scan", methods=["POST"])
def scan():
    """Handle QR image upload form submission and render the preliminary result page."""
    file_storage = request.files.get("qr_image")
    check_redirects = request.form.get("check_redirects", "").lower() in ("1", "true", "on", "yes")
    check_website = request.form.get("check_website_content", "").lower() in ("1", "true", "on", "yes")
    manual_context = request.form.get("manual_context", "").strip()
    result, error_message, status_code = _run_day1_pipeline(
        file_storage,
        check_redirects=check_redirects,
        check_website_content=check_website,
        manual_context=manual_context,
    )

    if error_message or result is None:
        return (
            render_template(
                "index.html",
                max_upload_mb=MAX_UPLOAD_MB,
                allowed_extensions=sorted(ext.upper() for ext in ALLOWED_EXTENSIONS),
                dataset_status=_get_dataset_status(),
                validation_summary=_get_validation_summary(),
                error_message=error_message,
            ),
            status_code,
        )

    return render_template(
        "result.html",
        result=result,
        validation_summary=_get_validation_summary(),
    )


@app.route("/result", methods=["GET"])
def result_redirect():
    """Redirect direct GET visits to /result back to the scanner homepage."""
    return redirect(url_for("index"))


@app.route("/api/scan", methods=["POST"])
def api_scan():
    """JSON API endpoint running the full Day 1–7 pipeline for testing and integration."""
    file_storage = request.files.get("qr_image")
    check_redirects = request.form.get("check_redirects", "").lower() in ("1", "true", "on", "yes")
    check_website = request.form.get("check_website_content", "").lower() in ("1", "true", "on", "yes")
    manual_context = request.form.get("manual_context", "").strip()
    result, error_message, status_code = _run_day1_pipeline(
        file_storage,
        check_redirects=check_redirects,
        check_website_content=check_website,
        manual_context=manual_context,
    )
    if error_message or result is None:
        return jsonify({"success": False, "error": error_message}), status_code
    return jsonify({"success": True, "data": result}), 200


@app.route("/api/report/<fmt>", methods=["POST"])
def download_report(fmt: str):
    """Generate and download a sanitized JSON or PDF QR security assessment report."""
    fmt_lower = (fmt or "").lower()
    if fmt_lower not in ("json", "pdf"):
        return jsonify({"success": False, "error": "Unsupported report format. Use 'json' or 'pdf'."}), 400

    if request.content_length and request.content_length > MAX_REPORT_PAYLOAD_BYTES:
        return jsonify({"success": False, "error": "Report payload exceeds the allowed size limit."}), 413

    raw_payload = None
    if request.is_json:
        raw_payload = request.get_json(silent=True)
    else:
        form_json = request.form.get("report_payload", "")
        if len(form_json.encode("utf-8", errors="ignore")) > MAX_REPORT_PAYLOAD_BYTES:
            return jsonify({"success": False, "error": "Report payload exceeds the allowed size limit."}), 413
        if form_json:
            try:
                raw_payload = json.loads(form_json)
            except ValueError:
                raw_payload = None

    if not isinstance(raw_payload, dict) or not raw_payload:
        return jsonify({"success": False, "error": "Invalid or missing scan report payload."}), 400

    try:
        sanitized = build_sanitized_report(raw_payload)
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "", str(sanitized.get("scan_id", "report")))[:20] or "report"

        if fmt_lower == "json":
            body = generate_json_report_bytes(sanitized)
            return Response(
                body,
                mimetype="application/json",
                headers={"Content-Disposition": f'attachment; filename="qcrcl_report_{safe_id}.json"'},
            )

        pdf_bytes = generate_pdf_report_bytes(sanitized)
        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="qcrcl_report_{safe_id}.pdf"'},
        )
    except Exception:
        return jsonify({"success": False, "error": "Could not generate report file safely."}), 500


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
    qcrcl_status = get_qcrcl_predictor().get_status()
    return jsonify(
        {
            "status": "ok",
            "project": "QCRCL",
            "phase": "Day 11 — End-to-End Security Validation and Adversarial QR Robustness",
            "ai_model_loaded": bool(model_status["loaded"]),
            "ml_model_name": model_status["model_name"],
            "ml_model_version": model_status["model_version"],
            "qcrcl_model_loaded": bool(qcrcl_status["loaded"]),
            "qcrcl_model_name": qcrcl_status["model_name"],
            "qcrcl_model_version": qcrcl_status["model_version"],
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
