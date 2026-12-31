"""QCRCL Feature Engineering Module (Day 9).

Extracts strictly LABEL-FREE machine learning features representing the
relationship between a QR code's surrounding context and its destination.

Guarantees:
    - Consistent feature names and stable ordering
    - Missing value handling (safe numeric/string defaults)
    - Zero target label leakage (never reads context_destination_match,
      mismatch_type, or phishing_label!)
    - Shared between offline dataset training (scripts/train_qcrcl_model.py)
      and live Flask inference (modules/qcrcl_predictor.py)
"""

import re
from typing import Dict, List, Set

from modules.context_route_consistency import (
    COMPATIBLE_PAIRS,
    HIGH_CONFLICT_PAIRS,
    _norm_purpose,
)

# Stable, ordered QCRCL feature schema (NEVER includes ground-truth labels).
QCRCL_NUMERIC_FEATURES: List[str] = [
    "purpose_exact_match",
    "purpose_compatible",
    "purpose_high_conflict",
    "purpose_divergent",
    "keyword_overlap_ratio",
    "shared_keyword_count",
    "action_behavior_aligned",
    "banking_ctx_and_dst",
    "event_ctx_and_dst",
    "registration_ctx_and_dst",
    "education_ctx_and_dst",
    "sensitive_form_present",
    "password_field_present",
    "payment_request_present",
    "external_form_action",
    "context_available",
    "destination_purpose_unknown",
    "website_content_available",
    "redirect_hostname_changed",
    "https_downgrade",
    "url_risk_indicator_count",
    "domain_risk_indicator_count",
]

QCRCL_CATEGORICAL_FEATURES: List[str] = [
    "context_purpose",
    "destination_purpose",
    "purpose_pair_type",
]

QCRCL_ALL_FEATURES: List[str] = QCRCL_NUMERIC_FEATURES + QCRCL_CATEGORICAL_FEATURES

_STOPWORDS: Set[str] = {
    "the", "and", "for", "with", "your", "here", "this", "that", "from",
    "scan", "view", "page", "click", "into", "are", "our", "all", "now",
    "via", "before", "below", "more", "about", "access", "available",
}


def _content_tokens(text: str) -> Set[str]:
    words = re.findall(r"[a-z]{3,}", (text or "").lower())
    return {w for w in words if w not in _STOPWORDS}


def _parse_flag_set(value: object) -> Set[str]:
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        return {str(v).strip().lower() for v in value if str(v).strip()}
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return set()
    return {part.strip().lower() for part in text.split(";") if part.strip()}


def extract_qcrcl_features(
    context_text: object = "",
    context_purpose: object = "Unknown purpose",
    destination_title: object = "",
    destination_text: object = "",
    destination_purpose: object = "Unknown purpose",
    website_behavior_indicators: object = "",
    redirect_indicators: object = "",
    website_content_available: object = 0,
    url_risk_indicator_count: object = 0,
    domain_risk_indicator_count: object = 0,
) -> Dict[str, object]:
    """Compute a single ordered QCRCL feature dict strictly without ground-truth labels."""
    ctx_txt = "" if context_text is None or str(context_text) == "nan" else str(context_text).strip()
    dst_title = "" if destination_title is None or str(destination_title) == "nan" else str(destination_title).strip()
    dst_txt = "" if destination_text is None or str(destination_text) == "nan" else str(destination_text).strip()

    ctx_p_raw = str(context_purpose or "Unknown purpose").strip()
    dst_p_raw = str(destination_purpose or "Unknown purpose").strip()
    if ctx_p_raw.lower() == "nan" or not ctx_p_raw:
        ctx_p_raw = "Unknown purpose"
    if dst_p_raw.lower() == "nan" or not dst_p_raw:
        dst_p_raw = "Unknown purpose"

    ctx_n = _norm_purpose(ctx_p_raw)
    dst_n = _norm_purpose(dst_p_raw)

    behavior_set = _parse_flag_set(website_behavior_indicators)
    redirect_set = _parse_flag_set(redirect_indicators)

    # Purpose relationship indicators
    exact_match = int(ctx_n != "unknown" and dst_n != "unknown" and ctx_n == dst_n)
    compatible = int(ctx_n != "unknown" and dst_n != "unknown" and (ctx_n, dst_n) in COMPATIBLE_PAIRS)
    high_conflict = int(ctx_n != "unknown" and dst_n != "unknown" and (ctx_n, dst_n) in HIGH_CONFLICT_PAIRS)
    divergent = int(
        ctx_n != "unknown"
        and dst_n != "unknown"
        and not exact_match
        and not compatible
        and not high_conflict
    )

    if ctx_n == "unknown" or dst_n == "unknown":
        pair_type = "unknown"
    elif exact_match:
        pair_type = "exact_match"
    elif compatible:
        pair_type = "compatible"
    elif high_conflict:
        pair_type = "high_conflict"
    else:
        pair_type = "divergent"

    # Keyword overlap between context text and destination title/text
    ctx_tokens = _content_tokens(ctx_txt)
    dst_tokens = _content_tokens(f"{dst_title} {dst_txt}")
    shared = ctx_tokens.intersection(dst_tokens)
    overlap_ratio = (
        round(len(shared) / max(min(len(ctx_tokens), len(dst_tokens)), 1), 4)
        if ctx_tokens and dst_tokens
        else 0.0
    )

    password_present = int("password_field" in behavior_set)
    payment_present = int("payment_content" in behavior_set)
    ext_form = int("external_form_action" in behavior_set)
    sensitive_form = int(password_present or payment_present or ext_form)

    sensitive_expected = ctx_n in ("banking", "payment", "login", "shopping")
    unexpected_sensitive = (
        (password_present and not sensitive_expected and dst_n not in ("education", "healthcare"))
        or (payment_present and not sensitive_expected and ctx_n != "registration")
        or bool(ext_form)
    )
    action_aligned = int(not unexpected_sensitive and ctx_n != "unknown" and dst_n != "unknown")

    web_avail = int(bool(int(website_content_available)) if str(website_content_available).isdigit() else bool(website_content_available))

    try:
        url_risk_cnt = int(float(url_risk_indicator_count or 0))
    except (ValueError, TypeError):
        url_risk_cnt = 0

    try:
        dom_risk_cnt = int(float(domain_risk_indicator_count or 0))
    except (ValueError, TypeError):
        dom_risk_cnt = 0

    return {
        "purpose_exact_match": exact_match,
        "purpose_compatible": compatible,
        "purpose_high_conflict": high_conflict,
        "purpose_divergent": divergent,
        "keyword_overlap_ratio": float(overlap_ratio),
        "shared_keyword_count": int(len(shared)),
        "action_behavior_aligned": action_aligned,
        "banking_ctx_and_dst": int(ctx_n == "banking" and dst_n == "banking"),
        "event_ctx_and_dst": int(ctx_n == "event_info" and dst_n in ("event_info", "registration")),
        "registration_ctx_and_dst": int(ctx_n == "registration" and dst_n in ("registration", "event_info")),
        "education_ctx_and_dst": int(ctx_n == "education" and dst_n in ("education", "login", "registration")),
        "sensitive_form_present": sensitive_form,
        "password_field_present": password_present,
        "payment_request_present": payment_present,
        "external_form_action": ext_form,
        "context_available": int(bool(ctx_txt)),
        "destination_purpose_unknown": int(dst_n == "unknown"),
        "website_content_available": web_avail,
        "redirect_hostname_changed": int("hostname_changed" in redirect_set),
        "https_downgrade": int("https_downgrade" in redirect_set),
        "url_risk_indicator_count": url_risk_cnt,
        "domain_risk_indicator_count": dom_risk_cnt,
        "context_purpose": ctx_p_raw,
        "destination_purpose": dst_p_raw,
        "purpose_pair_type": pair_type,
    }
