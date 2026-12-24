"""Preliminary Rule-Based URL Risk Analyzer Module (Day 2).

Uses extracted URL features from ``modules/url_feature_extractor.py`` to compute
a transparent, rule-based preliminary risk score (0–100) and classification.

IMPORTANT DISCLAIMER:
    - This is NOT the final QCRCL AI/ML model.
    - Thresholds (0–29, 30–59, 60–79, 80–100) are PROVISIONAL and have NOT been
      scientifically validated on a benchmark dataset.
    - A Low Risk score does NOT mean a URL is guaranteed safe.
"""

from typing import Dict, List

ENGINE_LABEL = "Day 2 Rule-Based URL Analyzer (Provisional — Not Trained AI)"

THRESHOLDS_NOTE = (
    "Provisional rule-based thresholds: 0–29 Low Risk, 30–59 Moderate Risk, "
    "60–79 High Risk, 80–100 Critical Risk. Not scientifically validated."
)

DISCLAIMER_TEXT = (
    "Preliminary offline heuristic assessment only. It is NOT the final QCRCL AI "
    "model and does NOT inspect live websites, SSL certificates, redirect chains, "
    "or surrounding QR context. Absence of suspicious features does NOT guarantee safety."
)


def _classify_score(score: int) -> Dict[str, str]:
    """Map a 0–100 provisional score to a risk label and UI severity token."""
    if score >= 80:
        return {"classification": "Critical Risk", "level": "critical"}
    if score >= 60:
        return {"classification": "High Risk", "level": "high"}
    if score >= 30:
        return {"classification": "Moderate Risk", "level": "moderate"}
    return {"classification": "Low Risk", "level": "low"}


def _indicator(
    name: str,
    category: str,
    points: int,
    severity: str,
    explanation: str,
) -> Dict[str, object]:
    """Build a single explainable risk indicator entry."""
    return {
        "name": name,
        "category": category,
        "points": points,
        "severity": severity,
        "explanation": explanation,
    }


def _build_confidence_info(
    score: int,
    is_shortener: bool,
    is_valid_url: bool,
    indicator_count: int,
    content_type: str,
) -> Dict[str, str]:
    """Provide honest rule-based uncertainty/confidence guidance (never fake ML %)."""
    if content_type == "unsafe_scheme":
        return {
            "level": "Moderate (Static Scheme Check)",
            "reason": (
                "Executable/local URI schemes are inherently risky inside QR codes, "
                "though final impact depends on the scanning device/app."
            ),
        }
    if content_type not in ("url", "malformed_url"):
        return {
            "level": "Not Applicable (Non-URL)",
            "reason": (
                "URL risk scoring rules apply primarily to HTTP/HTTPS destinations. "
                "Context verification is deferred to future QCRCL phases."
            ),
        }
    if not is_valid_url:
        return {
            "level": "Low Certainty (Malformed URL)",
            "reason": (
                "The URL could not be cleanly validated as a standard web address, "
                "so structural checks are incomplete."
            ),
        }
    if is_shortener:
        return {
            "level": "Uncertain (Hidden Destination)",
            "reason": (
                "Shortened URLs conceal the final landing domain. Without redirect "
                "inspection (planned for a later phase), actual risk cannot be confirmed."
            ),
        }
    if score >= 60 and indicator_count >= 3:
        return {
            "level": "Moderate Signal Agreement (Rules Only)",
            "reason": (
                f"{indicator_count} independent heuristic indicators triggered together. "
                "Still requires future ML/context validation to avoid false positives."
            ),
        }
    if score == 0 or indicator_count == 0:
        return {
            "level": "Low Certainty (Offline Syntax Only)",
            "reason": (
                "No suspicious syntax features were detected offline, which does NOT prove "
                "the site is benign. Live domain reputation and QCRCL context checks are not active."
            ),
        }
    return {
        "level": "Low–Moderate (Preliminary Heuristics)",
        "reason": (
            "Score is derived solely from static offline URL rules. Legitimate services "
            "can trigger some indicators (e.g., HTTP, long query strings, or '/login')."
        ),
    }


def analyze_url_risk(
    validation: Dict[str, object],
    features: Dict[str, object] | None = None,
) -> Dict[str, object]:
    """Perform preliminary rule-based risk analysis on decoded QR content.

    Args:
        validation: Output dictionary from ``modules.url_validator.validate_qr_content()``.
        features: Output dictionary from ``modules.url_feature_extractor.extract_url_features()``
            (used for URL and malformed-URL payloads).

    Returns:
        Dictionary containing:
            - engine_label (str)
            - is_ai_model (bool): always False in Day 2
            - is_url_scored (bool)
            - risk_score (int | None): 0..100 for URL/unsafe payloads, None for benign non-URLs
            - classification (str)
            - risk_level (str): 'low' | 'moderate' | 'high' | 'critical' | 'info'
            - indicators (List[dict]): detected indicators with score contributions and reasons
            - reasons (List[str]): concise summary bullets for UI display
            - confidence (dict): honest uncertainty/confidence note
            - thresholds_note (str)
            - disclaimer (str)
            - future_modules (List[dict])
    """
    content_type = str(validation.get("content_type", "plain_text"))
    is_valid_url = bool(validation.get("is_valid_url", False))

    future_modules = [
        {"name": "Trained ML/AI Phishing Classifier", "status": "Planned (Not Active)"},
        {"name": "Redirect Chain Inspection", "status": "Planned (Not Active)"},
        {"name": "Destination Website Identity & Behavior", "status": "Planned (Not Active)"},
        {"name": "OCR & QR Visual Context Extraction", "status": "Planned (Not Active)"},
        {"name": "Artificial Mismatch Sample Generation", "status": "Planned (Not Active)"},
        {"name": "Context-Route Consistency Learning (QCRCL)", "status": "Planned (Not Active)"},
    ]

    # Case 1: Potentially dangerous executable / local URI schemes.
    if content_type == "unsafe_scheme":
        scheme = str((validation.get("components") or {}).get("scheme", "unknown"))
        indicators = [
            _indicator(
                "Unsafe / Executable URI Scheme",
                "Protocol Security",
                85,
                "critical",
                f"The QR code uses '{scheme}:', which can execute scripts or access local resources instead of opening a standard web page.",
            )
        ]
        cls_info = _classify_score(85)
        return {
            "engine_label": ENGINE_LABEL,
            "is_ai_model": False,
            "is_url_scored": True,
            "risk_score": 85,
            "classification": cls_info["classification"],
            "risk_level": cls_info["level"],
            "indicators": indicators,
            "indicator_count": 1,
            "reasons": [indicators[0]["explanation"]],
            "confidence": _build_confidence_info(85, False, False, 1, content_type),
            "thresholds_note": THRESHOLDS_NOTE,
            "disclaimer": DISCLAIMER_TEXT,
            "future_modules": future_modules,
        }

    # Case 2: Non-URL content (plain text, UPI, Wi-Fi, mailto, tel, sms, other URI).
    if not validation.get("is_http_https", False) and content_type != "malformed_url":
        indicators: List[Dict[str, object]] = []
        if content_type == "upi":
            score = 35
            cls_info = _classify_score(score)
            indicators.append(
                _indicator(
                    "UPI Payment Request",
                    "Payment Awareness",
                    score,
                    "moderate",
                    "Payment QR codes carry financial risk if tampered with. Always confirm the merchant name and amount before paying.",
                )
            )
            return {
                "engine_label": ENGINE_LABEL,
                "is_ai_model": False,
                "is_url_scored": False,
                "risk_score": None,
                "classification": "Informational — Payment QR",
                "risk_level": "moderate",
                "indicators": indicators,
                "indicator_count": 1,
                "reasons": [indicators[0]["explanation"]],
                "confidence": _build_confidence_info(0, False, False, 1, content_type),
                "thresholds_note": THRESHOLDS_NOTE,
                "disclaimer": DISCLAIMER_TEXT,
                "future_modules": future_modules,
            }

        if content_type == "wifi":
            meta = validation.get("extra_metadata") or {}
            is_open = str(meta.get("encryption") or "").lower() == "nopass"
            if is_open:
                indicators.append(
                    _indicator(
                        "Unencrypted Wi-Fi QR",
                        "Network Security",
                        30,
                        "moderate",
                        "This Wi-Fi QR code specifies no password encryption ('nopass'). Traffic on open networks may be intercepted.",
                    )
                )
            return {
                "engine_label": ENGINE_LABEL,
                "is_ai_model": False,
                "is_url_scored": False,
                "risk_score": None,
                "classification": "Caution — Open Wi-Fi" if is_open else "Informational (Non-URL)",
                "risk_level": "moderate" if is_open else "info",
                "indicators": indicators,
                "indicator_count": len(indicators),
                "reasons": (
                    [indicators[0]["explanation"]]
                    if is_open
                    else ["Decoded content is a Wi-Fi configuration payload, not an HTTP/HTTPS URL."]
                ),
                "confidence": _build_confidence_info(0, False, False, len(indicators), content_type),
                "thresholds_note": THRESHOLDS_NOTE,
                "disclaimer": DISCLAIMER_TEXT,
                "future_modules": future_modules,
            }

        if content_type == "other_uri":
            indicators.append(
                _indicator(
                    "Non-Standard URI Scheme",
                    "Protocol Security",
                    35,
                    "moderate",
                    "Decoded payload uses a non-HTTP/HTTPS URI scheme that may launch external apps or unexpected handlers.",
                )
            )
            return {
                "engine_label": ENGINE_LABEL,
                "is_ai_model": False,
                "is_url_scored": False,
                "risk_score": None,
                "classification": "Caution — Other URI",
                "risk_level": "moderate",
                "indicators": indicators,
                "indicator_count": 1,
                "reasons": [indicators[0]["explanation"]],
                "confidence": _build_confidence_info(0, False, False, 1, content_type),
                "thresholds_note": THRESHOLDS_NOTE,
                "disclaimer": DISCLAIMER_TEXT,
                "future_modules": future_modules,
            }

        # Plain text, email, phone, sms, empty.
        return {
            "engine_label": ENGINE_LABEL,
            "is_ai_model": False,
            "is_url_scored": False,
            "risk_score": None,
            "classification": "Informational (Non-URL)",
            "risk_level": "info",
            "indicators": [],
            "indicator_count": 0,
            "reasons": [
                f"Decoded content was classified as '{validation.get('content_type_label', content_type)}', so URL risk scoring was skipped."
            ],
            "confidence": _build_confidence_info(0, False, False, 0, content_type),
            "thresholds_note": THRESHOLDS_NOTE,
            "disclaimer": DISCLAIMER_TEXT,
            "future_modules": future_modules,
        }

    # Case 3: HTTP/HTTPS URL or malformed URL-like string.
    feat = features or {}
    basic = feat.get("basic_features") or {}
    sec = feat.get("security_features") or {}
    dom = feat.get("domain_features") or {}

    indicators = []
    score = 0

    def add_flag(name: str, category: str, points: int, severity: str, explanation: str) -> None:
        nonlocal score
        score += points
        indicators.append(_indicator(name, category, points, severity, explanation))

    # 1. Malformed / Invalid URL Syntax
    if not is_valid_url or not feat.get("is_parseable", False):
        add_flag(
            "Invalid or Malformed URL Syntax",
            "URL Structure",
            25,
            "high",
            str(
                feat.get("parse_error")
                or "URL failed offline syntax validation (invalid host, port, or unexpected characters)."
            ),
        )

    # 2. Protocol (HTTP vs HTTPS) — intentionally modest weight so HTTP alone stays Low Risk.
    if sec.get("assumed_scheme"):
        add_flag(
            "Missing Explicit Scheme",
            "Protocol Security",
            12,
            "low",
            "No http:// or https:// scheme was specified. Analyzed conservatively as unencrypted HTTP.",
        )
    elif not sec.get("uses_https", False):
        add_flag(
            "Unencrypted HTTP Protocol",
            "Protocol Security",
            12,
            "low",
            "URL uses HTTP instead of HTTPS. HTTP does not encrypt data in transit, though some legitimate/internal sites still use it.",
        )

    # 3. IP Address Destination
    if sec.get("is_ip_address"):
        ip_ver = sec.get("ip_version") or "IP"
        add_flag(
            "IP Address-Based Destination",
            "Destination Host",
            22,
            "moderate",
            f"URL points directly to a raw {ip_ver} address rather than a registered domain name, making identity verification harder.",
        )

    # 4. Embedded '@' Symbol (URL authority obfuscation)
    if sec.get("at_in_authority"):
        add_flag(
            "Embedded '@' Authority Trick",
            "URL Obfuscation",
            28,
            "high",
            "URL contains '@' inside the host authority section. Browsers ignore everything before '@', disguising the actual destination.",
        )
    elif sec.get("has_at_symbol"):
        add_flag(
            "'@' Symbol in URL",
            "URL Obfuscation",
            6,
            "low",
            "URL contains an '@' character in its path or query. This can be benign (e.g., emails or usernames) but warrants awareness.",
        )

    # 5. Brand Impersonation Heuristics
    brand_info = dom.get("brand_impersonation") or {}
    if brand_info.get("detected"):
        for match in brand_info.get("suspected_brands") or []:
            mtype = match.get("match_type")
            if mtype in ("homoglyph_substitution", "typosquatting_similarity"):
                pts, sev = 32, "high"
            elif mtype in ("subdomain_brand_abuse", "compound_domain"):
                pts, sev = 28, "high"
            else:
                pts, sev = 10, "low"
            add_flag(
                f"Possible Brand Impersonation ({str(match.get('brand', '')).title()})",
                "Domain Impersonation",
                pts,
                sev,
                str(match.get("detail", "Possible brand impersonation pattern detected.")),
            )

    # 6. Punycode / IDN Homograph Risk
    if sec.get("is_punycode"):
        add_flag(
            "Punycode / Internationalized Domain",
            "Domain Impersonation",
            20,
            "moderate",
            "Hostname contains 'xn--' punycode encoding, which can be used to register visually similar look-alike domains.",
        )

    # 7. Suspicious URL Encoding / Obfuscation
    if sec.get("has_suspicious_encoding"):
        enc_details = sec.get("encoding_details") or []
        add_flag(
            "Suspicious URL Encoding",
            "URL Obfuscation",
            18,
            "moderate",
            " ".join(str(d) for d in enc_details) or "Unusual percent-encoding sequences detected.",
        )

    # 8. Double slash inside path
    if sec.get("has_double_slash_in_path"):
        add_flag(
            "Double Slash in Path ('//')",
            "URL Obfuscation",
            10,
            "low",
            "Path contains repeated slashes ('//'), which is occasionally used in open-redirect or obfuscation tricks.",
        )

    # 9. Whitespace or control characters
    if sec.get("has_whitespace_or_control"):
        add_flag(
            "Whitespace or Control Characters",
            "URL Obfuscation",
            15,
            "moderate",
            "URL includes hidden control or whitespace characters that can confuse parsers or users.",
        )

    # 10. URL Shortener Service
    if sec.get("is_shortener"):
        add_flag(
            "URL Shortener Service",
            "Hidden Destination",
            15,
            "moderate",
            f"'{dom.get('registered_domain')}' is a known URL shortener. The final target domain is hidden until followed.",
        )

    # 11. Suspicious Domain Patterns (entropy, length, digit ratio, hyphens)
    if sec.get("has_suspicious_domain_pattern"):
        notes = sec.get("domain_pattern_notes") or []
        pts = 12 if len(notes) == 1 else 18
        add_flag(
            "Complex or Unusual Domain Pattern",
            "Domain Structure",
            pts,
            "moderate" if len(notes) >= 2 else "low",
            " ".join(str(n) for n in notes),
        )

    # 12. Non-Standard Port — modest weight alone so legitimate dev/alt ports stay Low Risk.
    if sec.get("uses_non_standard_port"):
        add_flag(
            "Non-Standard Port",
            "Network Structure",
            12,
            "low",
            f"URL targets port {sec.get('port')} instead of standard web ports (80/443).",
        )

    # 13. Excessive Subdomains — modest weight alone so legitimate enterprise subdomains stay Low Risk.
    sub_count = int(basic.get("subdomain_count", 0) or 0)
    if sub_count >= 4:
        add_flag(
            "Excessive Subdomains",
            "URL Structure",
            12,
            "low",
            f"Hostname contains {sub_count} subdomain levels. While legitimate organizations sometimes use deep subdomains, attackers also abuse them to hide the registered domain.",
        )
    elif sub_count == 3:
        add_flag(
            "Multiple Subdomain Levels",
            "URL Structure",
            6,
            "low",
            f"Hostname contains {sub_count} subdomain levels. Not inherently malicious, but verify the registered domain '{dom.get('registered_domain')}'.",
        )

    # 14. Excessively Long URL — modest weight alone.
    url_len = int(basic.get("url_length", 0) or 0)
    if url_len > 200:
        add_flag(
            "Extremely Long URL",
            "URL Structure",
            14,
            "moderate",
            f"URL length is {url_len} characters (threshold: 200). Very long URLs can obscure the true destination or carry excessive tracking/payload parameters.",
        )
    elif url_len > 120:
        add_flag(
            "Long URL",
            "URL Structure",
            8,
            "low",
            f"URL length is {url_len} characters (threshold: 120). Inspect parameters carefully if unexpected.",
        )

    # 15. Suspicious Credential / Payment Keywords
    keywords = sec.get("suspicious_keywords") or []
    kw_count = len(keywords)
    if kw_count >= 3:
        add_flag(
            "Multiple Credential/Payment Keywords",
            "Content Keywords",
            20,
            "moderate",
            f"Matched {kw_count} sensitive keywords ({', '.join(keywords[:6])}). Often seen on phishing pages when combined with other anomalies.",
        )
    elif kw_count == 2:
        add_flag(
            "Credential/Payment Keywords",
            "Content Keywords",
            14,
            "low",
            f"Matched keywords: {', '.join(keywords)}. Legitimate portals also use these words, so interpret alongside domain cues.",
        )
    elif kw_count == 1:
        add_flag(
            "Sensitive Keyword Present",
            "Content Keywords",
            8,
            "low",
            f"Matched keyword '{keywords[0]}'. A single keyword alone is common on legitimate websites.",
        )

    # Cap total provisional score to [0, 100].
    final_score = max(0, min(100, score))
    cls_info = _classify_score(final_score)

    reasons = [str(ind["explanation"]) for ind in indicators]
    if not reasons:
        reasons = [
            "No suspicious offline URL features were triggered. This does NOT guarantee the destination is safe."
        ]

    # Sort indicators by contribution descending so top drivers appear first.
    indicators.sort(key=lambda x: int(x["points"]), reverse=True)

    return {
        "engine_label": ENGINE_LABEL,
        "is_ai_model": False,
        "is_url_scored": True,
        "risk_score": final_score,
        "classification": cls_info["classification"],
        "risk_level": cls_info["level"],
        "indicators": indicators,
        "indicator_count": len(indicators),
        "reasons": reasons,
        "confidence": _build_confidence_info(
            score=final_score,
            is_shortener=bool(sec.get("is_shortener", False)),
            is_valid_url=is_valid_url,
            indicator_count=len(indicators),
            content_type=content_type,
        ),
        "thresholds_note": THRESHOLDS_NOTE,
        "disclaimer": DISCLAIMER_TEXT,
        "future_modules": future_modules,
    }
