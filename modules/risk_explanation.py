"""Explainable Risk Assessment Engine (Day 7).

Aggregates evidence from:
    1. Baseline ML Prediction (Day 4/5)
    2. Rule-Based URL Analysis (Day 2)
    3. Domain Intelligence (Day 6)
    4. Safe Redirect Analysis (Day 6)
    5. Safe Website Content Analysis (Day 7)

Produces deduplicated, plain-language explanations where EVERY statement maps
to an actual detected signal — without double-counting duplicate indicators
or presenting uncalibrated ML scores as guaranteed probabilities.

Note:
    This is an evidence-based Day 7 aggregation engine, NOT the final QCRCL
    Context-Route Consistency Learning novelty.
"""

from typing import Dict, List, Optional, Set

SAFETY_WARNING = (
    "Automated analysis cannot guarantee website safety. "
    "Do not enter credentials or sensitive information into suspicious websites."
)

# Canonical key map prevents double-counting the same underlying indicator across modules.
_CANONICAL_KEY_RULES = (
    ("ip address", "ip_host"),
    ("ip-based", "ip_host"),
    ("shortener", "url_shortener"),
    ("shortening service", "url_shortener"),
    ("punycode", "punycode"),
    ("embedded '@'", "at_authority"),
    ("brand impersonation", "brand_impersonation"),
    ("brand naming", "brand_impersonation"),
    ("unencrypted http", "non_https"),
    ("non-https", "non_https"),
    ("missing explicit scheme", "non_https"),
    ("unusually long hostname", "long_hostname"),
    ("excessive subdomains", "many_subdomains"),
    ("multiple subdomain", "many_subdomains"),
    ("excessive hyphens", "many_hyphens"),
    ("non-standard port", "non_standard_port"),
    ("suspicious url encoding", "suspicious_encoding"),
    ("double slash", "double_slash"),
    ("whitespace or control", "whitespace_control"),
    ("commonly abused tld", "suspicious_tld"),
    ("unusual path or query", "unusual_path_query"),
    ("complex or unusual domain", "complex_domain"),
    ("consonant-heavy", "complex_domain"),
    ("high digit ratio", "high_digits"),
)


def _canonical_key(name: str) -> str:
    lower = (name or "").strip().lower()
    for token, key in _CANONICAL_KEY_RULES:
        if token in lower:
            return key
    return re_key(lower)


def re_key(text: str) -> str:
    return "_".join(text.replace("'", "").replace("-", " ").split())[:48]


def _add_indicator(
    bucket: List[Dict[str, str]],
    seen_keys: Set[str],
    name: str,
    source: str,
    severity: str,
    explanation: str,
) -> None:
    """Append an indicator only once per canonical key (prevents double-counting)."""
    key = _canonical_key(name)
    if key in seen_keys:
        return
    seen_keys.add(key)
    bucket.append(
        {
            "key": key,
            "name": name,
            "source": source,
            "severity": severity,
            "explanation": explanation,
        }
    )


def build_risk_explanation(
    validation: Dict[str, object],
    ml_prediction: Optional[Dict[str, object]] = None,
    url_analysis: Optional[Dict[str, object]] = None,
    domain_intelligence: Optional[Dict[str, object]] = None,
    redirect_analysis: Optional[Dict[str, object]] = None,
    website_content: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Generate a deduplicated, evidence-based explainable risk assessment report."""
    ml = ml_prediction or {}
    rules = url_analysis or {}
    dom = domain_intelligence or {}
    redir = redirect_analysis or {}
    web = website_content or {}

    detected: List[Dict[str, str]] = []
    seen_keys: Set[str] = set()
    explanations: List[str] = []

    # 1. ML Prediction summary (kept strictly distinct from rule-based score).
    ml_avail = bool(ml.get("available"))
    ml_label = str(ml.get("predicted_label") or "Unavailable")
    ml_prob = ml.get("phishing_probability")
    if ml_avail:
        if ml_label == "Phishing":
            prob_text = (
                f" (model score: {ml_prob * 100:.1f}%, uncalibrated — not a guaranteed probability)"
                if isinstance(ml_prob, (int, float))
                else ""
            )
            explanations.append(f"The trained baseline ML model predicted Phishing{prob_text}.")
        else:
            prob_text = (
                f" (model phishing score: {ml_prob * 100:.1f}%, not a guarantee of safety)"
                if isinstance(ml_prob, (int, float))
                else ""
            )
            explanations.append(f"The trained baseline ML model predicted Benign{prob_text}.")

    # 2. Rule-Based URL indicators (Day 2)
    for ind in rules.get("indicators") or []:
        _add_indicator(
            detected,
            seen_keys,
            name=str(ind.get("name", "URL Indicator")),
            source="Rule-Based URL Analysis",
            severity=str(ind.get("severity", "low")),
            explanation=str(ind.get("explanation", "")),
        )

    # 3. Domain Intelligence indicators (Day 6 — deduplicated against rule-based keys!)
    for ind in dom.get("suspicious_indicators") or []:
        _add_indicator(
            detected,
            seen_keys,
            name=str(ind.get("name", "Domain Indicator")),
            source="Domain Intelligence",
            severity=str(ind.get("severity", "low")),
            explanation=str(ind.get("detail", "")),
        )

    # 4. Redirect Analysis indicators (Day 6 — runtime findings)
    if redir.get("enabled"):
        if redir.get("https_downgrade"):
            _add_indicator(
                detected,
                seen_keys,
                name="HTTPS-to-HTTP Downgrade",
                source="Redirect Analysis",
                severity="high",
                explanation="The redirect chain downgraded encryption from HTTPS to plain HTTP.",
            )
        if redir.get("hostname_changed"):
            _add_indicator(
                detected,
                seen_keys,
                name="Hostname Changed During Redirect",
                source="Redirect Analysis",
                severity="moderate",
                explanation=(
                    f"The URL redirects to a different hostname "
                    f"('{redir.get('original_hostname')}' → '{redir.get('final_hostname')}')."
                ),
            )
        if redir.get("redirect_count", 0) >= 2:
            _add_indicator(
                detected,
                seen_keys,
                name="Multiple Redirect Hops",
                source="Redirect Analysis",
                severity="moderate" if redir.get("excessive_redirects") else "low",
                explanation=f"The redirect chain contains {redir.get('redirect_count')} hops.",
            )
        if redir.get("status") == "blocked_for_safety":
            _add_indicator(
                detected,
                seen_keys,
                name="Unsafe Redirect Target Blocked",
                source="Redirect Analysis",
                severity="high",
                explanation=str(redir.get("error") or "A redirect target was blocked for safety."),
            )
        elif redir.get("status") in ("timeout", "unreachable"):
            explanations.append(
                f"Redirect inspection could not reach the destination ({redir.get('status')}). "
                "An unreachable website is not automatically considered malicious."
            )

    # 5. Website Content Analysis indicators (Day 7)
    web_status_code = str(web.get("status_code") or "disabled")
    if web_status_code == "completed":
        for ind in web.get("suspicious_indicators") or []:
            _add_indicator(
                detected,
                seen_keys,
                name=str(ind.get("name", "Website Content Indicator")),
                source="Website Content Analysis",
                severity=str(ind.get("severity", "info")),
                explanation=str(ind.get("detail", "")),
            )
    elif web_status_code not in ("disabled", ""):
        explanations.append("Website content analysis was unavailable.")

    # Convert deduplicated detected indicators into crisp, evidence-based explanations.
    for item in detected:
        exp_text = item["explanation"].strip()
        if exp_text and exp_text not in explanations:
            explanations.append(exp_text)

    if not explanations:
        explanations.append(
            str(validation.get("summary") or "No suspicious indicators were detected offline.")
        )

    # Compute final risk category cleanly without double-counting duplicate lexical indicators.
    severity_rank = {"info": 0, "low": 1, "moderate": 2, "high": 3, "critical": 4}

    if rules.get("is_url_scored"):
        ml_level = str(ml.get("ml_risk_level", "info")) if ml_avail else "info"
        rule_level = str(rules.get("risk_level", "low"))
        highest = max(severity_rank.get(ml_level, 0), severity_rank.get(rule_level, 1))

        # Only genuinely NEW runtime threats from redirect or HTML inspection elevate overall concern.
        if redir.get("https_downgrade") or redir.get("status") == "blocked_for_safety":
            highest = max(highest, 3)
        elif redir.get("excessive_redirects"):
            highest = max(highest, 2)

        for ind in web.get("suspicious_indicators") or []:
            if ind.get("severity") == "high":
                highest = max(highest, 3)
            elif ind.get("severity") == "moderate":
                highest = max(highest, 2)

        if highest >= 4:
            final_label, final_level = "Critical Preliminary Alert", "critical"
        elif highest == 3:
            final_label, final_level = "High Preliminary Alert", "high"
        elif highest == 2:
            final_label, final_level = "Moderate Preliminary Caution", "moderate"
        else:
            final_label, final_level = "Low Preliminary Risk", "low"

        overall_note = (
            f"Evidence-based preliminary category combining separate signals: "
            f"ML={ml_label}, Rules={rules.get('classification')}, "
            f"Redirects={redir.get('status_label', 'Not Run')}, "
            f"Website={web.get('analysis_status', 'Not Run')}. "
            f"Duplicate lexical indicators were merged to prevent double-counting."
        )
    else:
        final_label = str(rules.get("classification", "Informational (Non-URL)"))
        final_level = str(rules.get("risk_level", "info"))
        overall_note = (
            "Non-URL QR payload assessed using offline content classification and rule-based checks."
        )

    return {
        "final_risk_category": final_label,
        "final_risk_level": final_level,
        "overall_note": overall_note,
        "detected_indicators": detected,
        "indicator_count": len(detected),
        "explanations": explanations,
        "ml_summary": {
            "available": ml_avail,
            "predicted_label": ml_label,
            "phishing_probability": ml_prob,
            "note": ml.get("probability_note", "No ML prediction available."),
        },
        "rule_summary": {
            "risk_score": rules.get("risk_score"),
            "classification": rules.get("classification"),
        },
        "domain_summary": {
            "status": dom.get("domain_analysis_status"),
            "domain": dom.get("domain"),
            "indicator_count": dom.get("indicator_count", 0),
        },
        "redirect_summary": {
            "status": redir.get("status"),
            "status_label": redir.get("status_label"),
            "redirect_count": redir.get("redirect_count", 0),
            "hostname_changed": bool(redir.get("hostname_changed", False)),
            "https_downgrade": bool(redir.get("https_downgrade", False)),
        },
        "website_summary": {
            "analysis_status": web.get("analysis_status", "Not Run"),
            "status_code": web_status_code,
            "website_title": web.get("website_title", ""),
            "form_count": web.get("form_count", 0),
            "password_fields": web.get("password_fields", 0),
        },
        "safety_warning": SAFETY_WARNING,
    }
