"""Preliminary URL Risk Analyzer Module (Day 1 Placeholder).

IMPORTANT:
    This module is a simple, rule-based Day 1 placeholder ONLY.
    It does NOT use a trained AI or machine learning model, does NOT inspect
    destination websites, and does NOT output accuracy or probability claims.

    In later development phases of QCRCL, this module will be extended with:
        - Trained ML/AI URL phishing classifiers
        - Destination website content inspection
        - Domain identity & redirect chain analysis
        - OCR surrounding-context extraction
        - Context-Route Consistency Learning (QCRCL) & explainable scoring
"""

from typing import Dict, List

# Static list of widely used URL shortening services (opaque final destinations).
KNOWN_SHORTENERS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "cutt.ly",
    "rb.gy",
    "rebrand.ly",
    "shorturl.at",
    "tiny.cc",
    "bitly.com",
    "s.id",
}

# Keywords commonly abused in phishing URLs (only a basic Day 1 indicator).
SENSITIVE_KEYWORDS = [
    "login",
    "signin",
    "sign-in",
    "verify",
    "password",
    "reset",
    "update",
    "account",
    "secure",
    "bank",
    "banking",
    "wallet",
    "kyc",
    "otp",
    "refund",
    "claim",
    "reward",
    "payment",
]

ENGINE_LABEL = "Day 1 Rule-Based Placeholder (No AI Model Active)"
DISCLAIMER_TEXT = (
    "This result uses basic static placeholder rules for Day 1 testing only. "
    "It is NOT a trained AI/ML model and cannot confirm whether a QR code is "
    "safe or malicious. Never open unfamiliar links blindly."
)


def _indicator(
    name: str,
    triggered: bool,
    severity: str,
    detail: str,
) -> Dict[str, object]:
    """Build a single transparent heuristic indicator dictionary.

    Args:
        name: Human-readable rule name.
        triggered: True if this rule raised a flag.
        severity: 'high', 'medium', 'low', or 'info'.
        detail: Plain-English explanation of what was checked.
    """
    return {
        "name": name,
        "triggered": triggered,
        "severity": severity,
        "status_label": "Flagged" if triggered else "Clear",
        "detail": detail,
    }


def _extract_registered_hint(hostname: str) -> str:
    """Return the normalized lowercase hostname for simple shortener lookup."""
    host = (hostname or "").lower().strip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


def analyze_preliminary_risk(validation: Dict[str, object]) -> Dict[str, object]:
    """Run basic placeholder indicator checks on validated QR content.

    Args:
        validation: Output dictionary returned by ``validate_qr_content()``.

    Returns:
        Dictionary containing preliminary status, exact count of triggered
        heuristic rules, individual indicator explanations, and clear Day 1
        disclaimers.
    """
    content_type = str(validation.get("content_type", "plain_text"))
    raw_content = str(validation.get("raw_content", ""))
    components = validation.get("components") or {}
    meta = validation.get("extra_metadata") or {}

    indicators: List[Dict[str, object]] = []

    # Future phase placeholders (strictly inactive in Day 1).
    future_modules = [
        {"name": "ML/AI URL Phishing Classifier", "status": "Planned (Not Active)"},
        {"name": "Redirect Chain Inspection", "status": "Planned (Not Active)"},
        {"name": "Destination Webpage Analysis", "status": "Planned (Not Active)"},
        {"name": "Domain Identity & Reputation", "status": "Planned (Not Active)"},
        {"name": "OCR Surrounding Context Extraction", "status": "Planned (Not Active)"},
        {"name": "Context-Route Consistency Learning (QCRCL)", "status": "Planned (Not Active)"},
    ]

    # Case 1: Potentially dangerous executable/script schemes.
    if content_type == "unsafe_scheme":
        scheme = str(components.get("scheme", "unknown"))
        indicators.append(
            _indicator(
                "Unsafe / Executable URI Scheme",
                True,
                "high",
                f"Scheme '{scheme}:' can execute code or load local content instead of a normal web page.",
            )
        )
        return {
            "engine_label": ENGINE_LABEL,
            "is_ai_model": False,
            "preliminary_status": "High Preliminary Warning",
            "status_level": "high",
            "flags_triggered": 1,
            "total_checks": 1,
            "high_flags": 1,
            "medium_flags": 0,
            "low_flags": 0,
            "summary": (
                "The decoded QR content uses a potentially unsafe URI scheme. "
                "Do not open or execute this payload."
            ),
            "indicators": indicators,
            "disclaimer": DISCLAIMER_TEXT,
            "future_modules": future_modules,
        }

    # Case 2: Non-URL content (plain text, Wi-Fi, UPI, phone, email, SMS, other URI).
    if not validation.get("is_http_https", False):
        if content_type == "upi":
            indicators.append(
                _indicator(
                    "Payment URI Notice",
                    True,
                    "medium",
                    "UPI payment QR detected. Verify the exact payee name and amount before paying.",
                )
            )
            return {
                "engine_label": ENGINE_LABEL,
                "is_ai_model": False,
                "preliminary_status": "Caution — Payment QR",
                "status_level": "medium",
                "flags_triggered": 1,
                "total_checks": 1,
                "high_flags": 0,
                "medium_flags": 1,
                "low_flags": 0,
                "summary": (
                    "Payment QR code detected. Confirm merchant identity manually; "
                    "automated merchant verification is not implemented in Day 1."
                ),
                "indicators": indicators,
                "disclaimer": DISCLAIMER_TEXT,
                "future_modules": future_modules,
            }

        if content_type in ("other_uri", "malformed_url"):
            indicators.append(
                _indicator(
                    "Unusual or Malformed Format",
                    True,
                    "medium",
                    "Content does not match a clean HTTP/HTTPS URL or recognized standard QR type.",
                )
            )
            return {
                "engine_label": ENGINE_LABEL,
                "is_ai_model": False,
                "preliminary_status": "Caution — Review Required",
                "status_level": "medium",
                "flags_triggered": 1,
                "total_checks": 1,
                "high_flags": 0,
                "medium_flags": 1,
                "low_flags": 0,
                "summary": "Unusual URI or malformed URL format detected. Review the raw text carefully.",
                "indicators": indicators,
                "disclaimer": DISCLAIMER_TEXT,
                "future_modules": future_modules,
            }

        if content_type == "wifi":
            encryption = str(meta.get("encryption") or "").lower()
            is_open = encryption == "nopass"
            indicators.append(
                _indicator(
                    "Open Wi-Fi Network",
                    is_open,
                    "medium",
                    (
                        "This Wi-Fi QR specifies no password encryption."
                        if is_open
                        else "Wi-Fi QR specifies encrypted authentication."
                    ),
                )
            )
            return {
                "engine_label": ENGINE_LABEL,
                "is_ai_model": False,
                "preliminary_status": "Caution — Open Wi-Fi" if is_open else "Informational (Non-URL)",
                "status_level": "medium" if is_open else "info",
                "flags_triggered": 1 if is_open else 0,
                "total_checks": 1,
                "high_flags": 0,
                "medium_flags": 1 if is_open else 0,
                "low_flags": 0,
                "summary": (
                    "Wi-Fi QR detected. Only join networks you trust."
                    if is_open
                    else "Wi-Fi configuration QR detected. Basic Day 1 checks focus primarily on URLs."
                ),
                "indicators": indicators,
                "disclaimer": DISCLAIMER_TEXT,
                "future_modules": future_modules,
            }

        indicators.append(
            _indicator(
                "Non-URL Content Check",
                False,
                "info",
                f"Payload classified as '{validation.get('content_type_label', content_type)}'. No HTTP/HTTPS URL rules applied.",
            )
        )
        return {
            "engine_label": ENGINE_LABEL,
            "is_ai_model": False,
            "preliminary_status": "Informational (Non-URL)",
            "status_level": "info",
            "flags_triggered": 0,
            "total_checks": 1,
            "high_flags": 0,
            "medium_flags": 0,
            "low_flags": 0,
            "summary": "This QR code does not contain a web URL. Basic URL placeholder indicators were skipped.",
            "indicators": indicators,
            "disclaimer": DISCLAIMER_TEXT,
            "future_modules": future_modules,
        }

    # Case 3: HTTP/HTTPS URL (valid or partially malformed).
    scheme = str(components.get("scheme", "")).lower()
    hostname = str(components.get("hostname", "")).lower()
    port_str = str(components.get("port", "default"))
    path_and_query = (
        f"{components.get('path', '')} {components.get('query', '')}"
    ).lower()

    is_valid_url = bool(validation.get("is_valid_url", False))
    is_ip = meta.get("is_ip_host") == "Yes"
    has_userinfo = meta.get("has_userinfo") == "Yes"
    is_punycode = meta.get("is_punycode") == "Yes"
    subdomain_count = int(meta.get("subdomain_count", "0") or "0")

    # 1. URL Syntax Validity
    indicators.append(
        _indicator(
            "URL Syntax Validity",
            not is_valid_url,
            "high",
            (
                "URL passed offline syntax validation."
                if is_valid_url
                else "URL failed one or more syntax checks (malformed host, whitespace, or invalid format)."
            ),
        )
    )

    # 2. HTTPS Protocol Check
    indicators.append(
        _indicator(
            "Unencrypted HTTP Protocol",
            scheme != "https",
            "medium",
            (
                "URL specifies HTTPS."
                if scheme == "https"
                else "URL uses plain HTTP (or lacks an explicit scheme). HTTP traffic is not encrypted."
            ),
        )
    )

    # 3. Embedded '@' Userinfo Trick
    indicators.append(
        _indicator(
            "Embedded '@' Authority Trick",
            has_userinfo,
            "high",
            (
                "URL contains '@' in the authority section, commonly used to disguise the real host."
                if has_userinfo
                else "No '@' userinfo trick found in the URL authority."
            ),
        )
    )

    # 4. Raw IP Address Host
    indicators.append(
        _indicator(
            "Raw IP Address Destination",
            is_ip,
            "medium",
            (
                "Destination points to a numeric IP address instead of a recognizable domain name."
                if is_ip
                else "Destination uses a standard domain name."
            ),
        )
    )

    # 5. Punycode / Look-Alike IDN
    indicators.append(
        _indicator(
            "Punycode / IDN Check",
            is_punycode,
            "medium",
            (
                "Domain contains 'xn--' punycode encoding; inspect carefully for look-alike characters."
                if is_punycode
                else "No punycode ('xn--') labels detected in the domain."
            ),
        )
    )

    # 6. URL Shortener Service
    normalized_host = _extract_registered_hint(hostname)
    is_shortener = normalized_host in KNOWN_SHORTENERS
    indicators.append(
        _indicator(
            "URL Shortener Service",
            is_shortener,
            "medium",
            (
                f"'{hostname}' is a known URL shortener that hides the final destination until followed."
                if is_shortener
                else "Domain is not on the basic Day 1 URL shortener list."
            ),
        )
    )

    # 7. Non-Standard Port
    has_unusual_port = port_str not in ("default", "80", "443", "")
    indicators.append(
        _indicator(
            "Non-Standard Port",
            has_unusual_port,
            "low",
            (
                f"URL specifies non-standard port '{port_str}'."
                if has_unusual_port
                else "URL uses a standard web port (80/443 or default)."
            ),
        )
    )

    # 8. Excessive Subdomains
    many_subdomains = subdomain_count >= 3
    indicators.append(
        _indicator(
            "Excessive Subdomain Depth",
            many_subdomains,
            "low",
            (
                f"Hostname has {subdomain_count} subdomain levels, which can obscure the base domain."
                if many_subdomains
                else f"Subdomain count ({subdomain_count}) is within typical range."
            ),
        )
    )

    # 9. Unusual URL Length
    url_len = len(raw_content)
    too_long = url_len > 120
    indicators.append(
        _indicator(
            "Long URL Length",
            too_long,
            "low",
            (
                f"URL length is {url_len} characters (threshold: 120). Long URLs can hide parameters or domains."
                if too_long
                else f"URL length ({url_len} characters) is below the 120-character heuristic threshold."
            ),
        )
    )

    # 10. Sensitive Keyword Presence
    matched_keywords = [kw for kw in SENSITIVE_KEYWORDS if kw in path_and_query or kw in hostname]
    indicators.append(
        _indicator(
            "Sensitive Keyword Indicator",
            len(matched_keywords) > 0,
            "low",
            (
                f"Matched keyword(s): {', '.join(matched_keywords[:6])}. Note: legitimate sites may also use these words."
                if matched_keywords
                else "No sensitive keywords from the Day 1 placeholder list were matched."
            ),
        )
    )

    # Count triggered flags by severity (exact rule counts, NOT AI scores).
    high_flags = sum(1 for item in indicators if item["triggered"] and item["severity"] == "high")
    medium_flags = sum(1 for item in indicators if item["triggered"] and item["severity"] == "medium")
    low_flags = sum(1 for item in indicators if item["triggered"] and item["severity"] == "low")
    flags_triggered = high_flags + medium_flags + low_flags
    total_checks = len(indicators)

    if high_flags > 0:
        preliminary_status = "High Preliminary Warning"
        status_level = "high"
        summary = (
            f"{flags_triggered} of {total_checks} basic Day 1 indicator(s) triggered, "
            f"including {high_flags} high-priority warning(s). Do not visit this URL without verification."
        )
    elif medium_flags > 0 or low_flags >= 2:
        preliminary_status = "Caution — Review Required"
        status_level = "medium"
        summary = (
            f"{flags_triggered} of {total_checks} basic Day 1 indicator(s) triggered. "
            "Carefully verify the domain before deciding whether to trust it."
        )
    elif low_flags == 1:
        preliminary_status = "Minor Indicator Noted"
        status_level = "low"
        summary = (
            f"1 of {total_checks} basic Day 1 indicator triggered. "
            "This alone does not indicate phishing, and AI analysis is not active yet."
        )
    else:
        preliminary_status = "No Basic Flags Detected"
        status_level = "low"
        summary = (
            f"0 of {total_checks} basic Day 1 placeholder rules triggered. "
            "Note: This does NOT guarantee the URL is safe because no AI/ML or live inspection is active yet."
        )

    return {
        "engine_label": ENGINE_LABEL,
        "is_ai_model": False,
        "preliminary_status": preliminary_status,
        "status_level": status_level,
        "flags_triggered": flags_triggered,
        "total_checks": total_checks,
        "high_flags": high_flags,
        "medium_flags": medium_flags,
        "low_flags": low_flags,
        "summary": summary,
        "indicators": indicators,
        "disclaimer": DISCLAIMER_TEXT,
        "future_modules": future_modules,
    }
