"""Safe Downloadable Security Assessment Report Generator (Day 10).

Produces sanitized JSON and real PDF reports (via PyMuPDF / ``fitz``) containing:
    - Scan identifier & date
    - QR destination (plain text only)
    - Unified risk classification & separate module scores
    - Module-level findings
    - QCRCL context-route explanation
    - Recommended user actions
    - Limitations & missing evidence

Security note:
    Never includes secrets, API keys, credentials, local filesystem paths,
    or personal information.
"""

import json
import textwrap
from typing import Dict, List

import pymupdf


def _clean_text(value: object, max_len: int = 2000) -> str:
    """Strip unsafe control characters/null bytes and cap string length."""
    text = "" if value is None else str(value)
    cleaned = "".join(ch for ch in text if ch in ("\n", "\t") or (ord(ch) >= 32 and ord(ch) != 127))
    return cleaned[:max_len]


def build_sanitized_report(scan_result: Dict[str, object]) -> Dict[str, object]:
    """Extract only safe, user-facing report fields from a full scan result dict."""
    val = scan_result.get("validation") or {}
    ml = scan_result.get("ml_prediction") or {}
    rules = scan_result.get("analysis") or {}
    dom = scan_result.get("domain_intelligence") or {}
    redir = scan_result.get("redirect_analysis") or {}
    web = scan_result.get("website_content") or {}
    qcrcl = scan_result.get("qcrcl") or {}
    uni = scan_result.get("risk_intelligence") or {}

    return {
        "report_type": "QCRCL QR Security Assessment Report (Day 11 Validated)",
        "scan_id": _clean_text(scan_result.get("scan_id", "UNKNOWN"), 40),
        "scan_date": _clean_text(scan_result.get("timestamp", ""), 64),
        "qr_destination": _clean_text(val.get("raw_content", ""), 2048),
        "content_type": _clean_text(val.get("content_type_label", ""), 80),
        "risk_classification": _clean_text(uni.get("main_risk_classification") or (scan_result.get("overall") or {}).get("label", "Unknown"), 80),
        "risk_level": _clean_text(uni.get("risk_level") or (scan_result.get("overall") or {}).get("level", "info"), 32),
        "available_scores": {
            "unified_risk_score_0_100": uni.get("unified_risk_score"),
            "rule_based_url_score_0_100": rules.get("risk_score"),
            "baseline_ml_phishing_probability_uncalibrated": ml.get("phishing_probability"),
            "qcrcl_rule_consistency_score_100_is_match": (qcrcl.get("consistency") or {}).get("consistency_score"),
            "qcrcl_ml_match_probability_experimental": (qcrcl.get("ml_consistency") or {}).get("consistent_probability"),
        },
        "aggregation_methodology": str(uni.get("aggregation_methodology", "")),
        "module_findings": {
            "url_and_rules": {
                "classification": rules.get("classification"),
                "risk_score": rules.get("risk_score"),
                "indicator_count": rules.get("indicator_count", 0),
            },
            "baseline_ml": {
                "available": ml.get("available", False),
                "model_name": ml.get("model_name"),
                "predicted_label": ml.get("predicted_label"),
                "phishing_probability": ml.get("phishing_probability"),
            },
            "domain_intelligence": {
                "status": dom.get("domain_analysis_status"),
                "domain": dom.get("domain"),
                "normalized_hostname": dom.get("normalized_hostname"),
                "domain_risk_level": dom.get("domain_risk_level"),
                "indicator_count": dom.get("indicator_count", 0),
            },
            "redirect_analysis": {
                "status": redir.get("status_label"),
                "redirect_count": redir.get("redirect_count", 0),
                "original_hostname": redir.get("original_hostname"),
                "final_hostname": redir.get("final_hostname"),
                "hostname_changed": redir.get("hostname_changed", False),
                "https_downgrade": redir.get("https_downgrade", False),
            },
            "website_content": {
                "analysis_status": web.get("analysis_status"),
                "website_title": web.get("website_title", ""),
                "total_links": web.get("total_links", 0),
                "external_links": web.get("external_links", 0),
                "form_count": web.get("form_count", 0),
                "password_fields": web.get("password_fields", 0),
            },
            "qcrcl_consistency": {
                "context_source": (qcrcl.get("context") or {}).get("context_source"),
                "context_purpose": (qcrcl.get("context_purpose") or {}).get("detected_purpose"),
                "destination_purpose": (qcrcl.get("destination_purpose") or {}).get("detected_purpose"),
                "rule_consistency_status": (qcrcl.get("consistency") or {}).get("consistency_status"),
                "rule_consistency_score": (qcrcl.get("consistency") or {}).get("consistency_score"),
                "ml_consistency_label": (qcrcl.get("ml_consistency") or {}).get("predicted_label"),
            },
        },
        "qcrcl_explanation": str(uni.get("context_route_explanation", "")),
        "suspicious_indicators": list(uni.get("suspicious_indicators") or []),
        "positive_safety_indicators": list(uni.get("positive_safety_indicators") or []),
        "recommended_actions": list(uni.get("recommended_actions") or []),
        "missing_or_inconclusive": list(uni.get("missing_or_inconclusive") or []),
        "limitations": list(uni.get("limitations") or []),
    }


def generate_json_report_bytes(sanitized_report: Dict[str, object]) -> bytes:
    """Serialize sanitized report dictionary to pretty UTF-8 JSON bytes."""
    return json.dumps(sanitized_report, indent=2, ensure_ascii=False).encode("utf-8")


def generate_pdf_report_bytes(sanitized_report: Dict[str, object]) -> bytes:
    """Render a clean, readable A4 PDF report using PyMuPDF (fitz)."""
    doc = pymupdf.open()
    page_w, page_h = 595, 842  # A4 points
    margin_x = 42
    max_y = page_h - 48
    wrap_width = 92

    page = doc.new_page(width=page_w, height=page_h)
    y = 42

    def new_page_if_needed(needed: float = 28) -> None:
        nonlocal page, y
        if y + needed > max_y:
            page = doc.new_page(width=page_w, height=page_h)
            y = 42

    def draw_heading(text: str) -> None:
        nonlocal y
        new_page_if_needed(34)
        y += 8
        page.draw_rect(pymupdf.Rect(margin_x, y, page_w - margin_x, y + 19), color=None, fill=(0.08, 0.14, 0.25))
        page.insert_text((margin_x + 7, y + 13.5), text, fontsize=10.5, fontname="helv", color=(0.13, 0.83, 0.93))
        y += 28

    def draw_wrapped(text: str, prefix: str = "", color=(0.15, 0.18, 0.24), size: float = 9.0) -> None:
        nonlocal y
        safe_txt = str(text or "").encode("latin-1", errors="replace").decode("latin-1")
        lines = textwrap.wrap(f"{prefix}{safe_txt}", width=wrap_width) or [""]
        for line in lines:
            new_page_if_needed(14)
            page.insert_text((margin_x + 4, y), line, fontsize=size, fontname="helv", color=color)
            y += 12.8

    # Top Banner
    page.draw_rect(pymupdf.Rect(0, 0, page_w, 72), color=None, fill=(0.04, 0.08, 0.15))
    page.insert_text((margin_x, 30), "QCRCL — QR Security Assessment Report", fontsize=16, fontname="helv", color=(0.95, 0.97, 1.0))
    page.insert_text(
        (margin_x, 51),
        f"Scan ID: {sanitized_report.get('scan_id')}   |   Date: {sanitized_report.get('scan_date')}   |   Day 10 Explainable Dashboard",
        fontsize=8.8,
        fontname="helv",
        color=(0.55, 0.72, 0.86),
    )
    y = 92

    # Summary Block
    risk_lbl = str(sanitized_report.get("risk_classification", "Unknown"))
    risk_lvl = str(sanitized_report.get("risk_level", "info")).lower()
    badge_color = {
        "low": (0.06, 0.58, 0.42),
        "moderate": (0.80, 0.52, 0.04),
        "high": (0.82, 0.18, 0.30),
        "critical": (0.72, 0.08, 0.08),
    }.get(risk_lvl, (0.20, 0.45, 0.72))
    page.draw_rect(pymupdf.Rect(margin_x, y - 4, page_w - margin_x, y + 40), color=badge_color, fill=(0.95, 0.97, 0.99), width=1.4)
    page.insert_text((margin_x + 10, y + 14), f"Overall Classification: {risk_lbl}", fontsize=12, fontname="helv", color=badge_color)
    scores = sanitized_report.get("available_scores") or {}
    page.insert_text(
        (margin_x + 10, y + 30),
        f"Unified Score: {scores.get('unified_risk_score_0_100')} / 100   |   Rule Score: {scores.get('rule_based_url_score_0_100')} / 100   |   "
        f"ML Phishing Score: {scores.get('baseline_ml_phishing_probability_uncalibrated')}   |   QCRCL Consistency: {scores.get('qcrcl_rule_consistency_score_100_is_match')} / 100",
        fontsize=8.0,
        fontname="helv",
        color=(0.20, 0.25, 0.32),
    )
    y += 54

    draw_heading("1. QR Destination (Inert Plain Text)")
    draw_wrapped(str(sanitized_report.get("qr_destination", "")), color=(0.05, 0.22, 0.45), size=9.0)
    draw_wrapped(f"Content Type: {sanitized_report.get('content_type', '')}")

    draw_heading("2. Module-Level Findings")
    mf = sanitized_report.get("module_findings") or {}
    for key, val in mf.items():
        summary_str = ", ".join(f"{k}={v}" for k, v in (val or {}).items())
        draw_wrapped(summary_str, prefix=f"- {key.replace('_', ' ').title()}: ")

    draw_heading("3. QCRCL Context-Route Explanation")
    draw_wrapped(str(sanitized_report.get("qcrcl_explanation", "")))

    draw_heading("4. Suspicious Indicators")
    susp = sanitized_report.get("suspicious_indicators") or []
    if susp:
        for item in susp:
            draw_wrapped(f"[{str(item.get('severity', '')).upper()}] {item.get('name')}: {item.get('detail')}", prefix="- ")
    else:
        draw_wrapped("No suspicious indicators were triggered by the active modules.")

    draw_heading("5. Positive Safety Indicators")
    pos: List[str] = list(sanitized_report.get("positive_safety_indicators") or [])
    if pos:
        for p in pos:
            draw_wrapped(p, prefix="+ ")
    else:
        draw_wrapped("None recorded.")

    draw_heading("6. Recommended User Actions")
    for act in sanitized_report.get("recommended_actions") or []:
        draw_wrapped(act, prefix="- ")

    draw_heading("7. Missing / Inconclusive Evidence & Limitations")
    for m in sanitized_report.get("missing_or_inconclusive") or []:
        draw_wrapped(m, prefix="[Missing] ")
    for lim in sanitized_report.get("limitations") or []:
        draw_wrapped(lim, prefix="* ", color=(0.35, 0.38, 0.44), size=8.3)

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes
