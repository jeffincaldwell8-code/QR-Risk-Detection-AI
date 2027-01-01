"""Unified Explainable Risk Intelligence Engine (Day 10).

Synthesizes findings from all existing QCRCL Day 1–9 modules WITHOUT rebuilding
them, blindly averaging incompatible scores, or double-counting duplicate signals:

    1. URL & Rule-Based Analysis (Day 2)
    2. Baseline ML Phishing Prediction (Day 4/5)
    3. Domain Intelligence & Redirect Analysis (Day 6)
    4. Safe Website HTML Content Analysis (Day 7)
    5. QCRCL Context-Route Consistency Analysis & ML Model (Day 8/9)

Aggregation approach (documented, non-averaging):
    - Each module's raw output is preserved independently under ``module_findings``.
    - ``unified_risk_score`` (0–100, provisional evidence-tiered synthesis — NOT a
      calibrated ML probability) starts from the offline rule-based URL score and
      applies bounded, non-overlapping adjustments only for genuinely distinct
      signals from ML, runtime redirects, HTML content, and QCRCL consistency.
    - Context-route mismatch NEVER equates to confirmed phishing by itself.
    - Missing or unavailable module results are surfaced explicitly under
      ``missing_or_inconclusive`` rather than assumed safe.
"""

from typing import Dict, List, Optional, Set

from modules.qcrcl_feature_extractor import extract_qcrcl_features

SYSTEM_LIMITATIONS = [
    "This system cannot detect every malicious or compromised QR code.",
    "Uncalibrated ML scores are model outputs, not guaranteed real-world phishing probabilities.",
    "A context-route mismatch is a suspicious indicator requiring review, not proof of phishing.",
    "A Low Risk result or missing module finding does not guarantee that a destination is safe.",
]

AGGREGATION_METHODOLOGY = (
    "Non-averaging, deduplicated evidence synthesis: starts from the Day 2 rule-based "
    "URL score (0–100) and adds bounded adjustments only for distinct non-overlapping "
    "signals: ML phishing verdict (+15 caution adjustment, not doubled with URL rules), "
    "runtime redirect hazards (HTTPS downgrade +18, blocked unsafe hop +15, excessive hops +10), "
    "contextual HTML risks (external form action +18, password on suspicious host +15, "
    "urgent payment wording +10), and QCRCL mismatch (+16 when rule & ML agree on mismatch, "
    "+10 for single-signal mismatch). Score is capped at 100 and is provisional."
)

# Canonical key normalization prevents double-counting equivalent findings across modules.
_CANONICAL_KEYS = (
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
    ("https-to-http downgrade", "https_downgrade"),
    ("hostname changed", "hostname_changed"),
)


def _canon(name: str) -> str:
    low = (name or "").strip().lower()
    for token, key in _CANONICAL_KEYS:
        if token in low:
            return key
    return "_".join(low.replace("'", "").replace("-", " ").split())[:48]


def _classify_unified_score(score: int) -> Dict[str, str]:
    if score >= 80:
        return {"label": "Critical Risk", "level": "critical"}
    if score >= 60:
        return {"label": "High Risk", "level": "high"}
    if score >= 30:
        return {"label": "Moderate Risk", "level": "moderate"}
    return {"label": "Low Risk", "level": "low"}


def _recommended_actions(
    level: str,
    is_url: bool,
    has_mismatch: bool,
    has_password_risk: bool,
    has_missing: bool,
) -> List[str]:
    actions: List[str] = []
    if not is_url:
        actions.append("Inspect the decoded plain-text payload manually before acting on it.")
        if level in ("high", "critical"):
            actions.append("Do NOT execute or open unsafe URI schemes such as 'javascript:' or 'data:'.")
        elif level == "moderate":
            actions.append("Verify the exact payee/merchant details or network name before proceeding.")
        return actions

    if level == "critical":
        actions.append("Do NOT open this destination or scan it on a trusted device.")
        actions.append("Report the QR code to the venue administrator or IT security team.")
    elif level == "high":
        actions.append("Avoid visiting this link unless you independently verify the exact official URL.")
        actions.append("Do NOT enter passwords, OTPs, banking details, or personal information.")
    elif level == "moderate":
        actions.append("Double-check the registered domain spelling carefully before proceeding.")
        actions.append("Type the official website URL manually instead of relying on the QR code.")
    else:
        actions.append("Verify the destination URL matches the expected organization before interacting.")
        actions.append("Remain cautious — automated checks cannot guarantee a site is free of threats.")

    if has_mismatch:
        actions.append("Confirm with the poster issuer why the QR destination does not match its advertised purpose.")
    if has_password_risk:
        actions.append("Never submit login credentials on a destination reached via an unverified QR code.")
    if has_missing:
        actions.append("Some checks were skipped or unavailable; enable optional checks only if safe to do so.")
    return actions


def _extract_influencing_qcrcl_features(
    context_data: Dict[str, object],
    context_purpose: Dict[str, object],
    destination_purpose: Dict[str, object],
    website_content: Dict[str, object],
    redirect_analysis: Dict[str, object],
    url_analysis: Dict[str, object],
    domain_intelligence: Dict[str, object],
) -> List[Dict[str, object]]:
    """Surface real QCRCL feature values that drove the consistency result."""
    if not context_data.get("context_available"):
        return []

    redirect_inds: List[str] = []
    if redirect_analysis.get("hostname_changed"):
        redirect_inds.append("hostname_changed")
    if redirect_analysis.get("https_downgrade"):
        redirect_inds.append("https_downgrade")
    if redirect_analysis.get("shortener_redirect_detected"):
        redirect_inds.append("shortener_redirect")

    feats = extract_qcrcl_features(
        context_text=context_data.get("context_text", ""),
        context_purpose=context_purpose.get("detected_purpose", "Unknown purpose"),
        destination_title=website_content.get("website_title", ""),
        destination_text=website_content.get("meta_description", ""),
        destination_purpose=destination_purpose.get("detected_purpose", "Unknown purpose"),
        website_behavior_indicators=destination_purpose.get("behavior_indicators") or [],
        redirect_indicators=redirect_inds,
        website_content_available=int(bool(destination_purpose.get("website_available"))),
        url_risk_indicator_count=int(url_analysis.get("indicator_count", 0) or 0),
        domain_risk_indicator_count=int(domain_intelligence.get("indicator_count", 0) or 0),
    )

    items = [
        {"feature": "purpose_pair_type", "value": feats["purpose_pair_type"], "impact": "primary"},
        {"feature": "purpose_exact_match", "value": bool(feats["purpose_exact_match"]), "impact": "positive" if feats["purpose_exact_match"] else "neutral"},
        {"feature": "purpose_high_conflict", "value": bool(feats["purpose_high_conflict"]), "impact": "negative" if feats["purpose_high_conflict"] else "neutral"},
        {"feature": "keyword_overlap_ratio", "value": feats["keyword_overlap_ratio"], "impact": "positive" if feats["keyword_overlap_ratio"] >= 0.3 else "neutral"},
        {"feature": "action_behavior_aligned", "value": bool(feats["action_behavior_aligned"]), "impact": "positive" if feats["action_behavior_aligned"] else "negative"},
        {"feature": "password_field_present", "value": bool(feats["password_field_present"]), "impact": "context" if feats["password_field_present"] else "neutral"},
        {"feature": "payment_request_present", "value": bool(feats["payment_request_present"]), "impact": "context" if feats["payment_request_present"] else "neutral"},
        {"feature": "external_form_action", "value": bool(feats["external_form_action"]), "impact": "negative" if feats["external_form_action"] else "neutral"},
        {"feature": "redirect_hostname_changed", "value": bool(feats["redirect_hostname_changed"]), "impact": "context" if feats["redirect_hostname_changed"] else "neutral"},
        {"feature": "https_downgrade", "value": bool(feats["https_downgrade"]), "impact": "negative" if feats["https_downgrade"] else "neutral"},
        {"feature": "website_content_available", "value": bool(feats["website_content_available"]), "impact": "evidence" if feats["website_content_available"] else "missing"},
    ]
    return items


def build_unified_risk_intelligence(
    validation: Optional[Dict[str, object]] = None,
    url_analysis: Optional[Dict[str, object]] = None,
    ml_prediction: Optional[Dict[str, object]] = None,
    domain_intelligence: Optional[Dict[str, object]] = None,
    redirect_analysis: Optional[Dict[str, object]] = None,
    website_content: Optional[Dict[str, object]] = None,
    qcrcl: Optional[Dict[str, object]] = None,
    url_features: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Generate the complete Day 10 explainable risk intelligence report."""
    val = validation or {}
    rules = url_analysis or {}
    ml = ml_prediction or {}
    dom = domain_intelligence or {}
    redir = redirect_analysis or {}
    web = website_content or {}
    q_bundle = qcrcl or {}
    feats = url_features or {}

    q_ctx = q_bundle.get("context") or {}
    q_cp = q_bundle.get("context_purpose") or {}
    q_dp = q_bundle.get("destination_purpose") or {}
    q_rule = q_bundle.get("consistency") or {}
    q_ml = q_bundle.get("ml_consistency") or {}
    q_exp = q_bundle.get("explanation") or {}

    is_url_scored = bool(rules.get("is_url_scored", False))
    content_type = str(val.get("content_type", "unknown"))

    suspicious: List[Dict[str, str]] = []
    seen_keys: Set[str] = set()
    positives: List[str] = []
    missing: List[str] = []
    evidence_summary: List[str] = []

    def add_susp(name: str, source: str, severity: str, detail: str) -> None:
        key = _canon(name)
        if key in seen_keys:
            return
        seen_keys.add(key)
        suspicious.append(
            {"key": key, "name": name, "source": source, "severity": severity, "detail": detail}
        )

    # ------------------------------------------------------------------
    # 1. URL & Rule-Based Findings
    # ------------------------------------------------------------------
    for ind in rules.get("indicators") or []:
        add_susp(
            str(ind.get("name", "URL Indicator")),
            "URL Rules",
            str(ind.get("severity", "low")),
            str(ind.get("explanation", "")),
        )

    if val.get("is_valid_url"):
        positives.append("Decoded destination passed offline URL syntax validation.")
    if (feats.get("security_features") or {}).get("uses_https"):
        positives.append("URL uses the HTTPS transport scheme (note: HTTPS alone does not prove legitimacy).")
    if feats.get("security_features") and not feats["security_features"].get("is_ip_address"):
        positives.append("Destination uses a domain name rather than a raw IP address.")
    if feats.get("domain_features") and not (feats["domain_features"].get("brand_impersonation") or {}).get("detected"):
        positives.append("No brand impersonation pattern matched the curated static list.")

    # ------------------------------------------------------------------
    # 2. Baseline ML Prediction (kept strictly separate — uncalibrated!)
    # ------------------------------------------------------------------
    ml_available = bool(ml.get("available"))
    ml_label = str(ml.get("predicted_label") or "Unavailable")
    ml_prob = ml.get("phishing_probability")
    if not ml_available:
        if content_type in ("url", "malformed_url"):
            missing.append(f"Baseline ML phishing prediction unavailable ({ml.get('error') or ml_label}).")
    elif ml_label == "Phishing":
        p_txt = f" (uncalibrated model score: {ml_prob * 100:.1f}%)" if isinstance(ml_prob, (int, float)) else ""
        evidence_summary.append(f"Baseline ML model flagged the URL as Phishing{p_txt}.")
    else:
        p_txt = f" (uncalibrated phishing score: {ml_prob * 100:.1f}%)" if isinstance(ml_prob, (int, float)) else ""
        evidence_summary.append(f"Baseline ML model classified the URL as Benign{p_txt}.")

    # ------------------------------------------------------------------
    # 3. Domain Intelligence & Redirect Analysis
    # ------------------------------------------------------------------
    if dom.get("domain_analysis_status") == "completed":
        for ind in dom.get("suspicious_indicators") or []:
            add_susp(
                str(ind.get("name", "Domain Signal")),
                "Domain Intelligence",
                str(ind.get("severity", "low")),
                str(ind.get("detail", "")),
            )
    elif is_url_scored:
        missing.append("Domain intelligence could not analyze a valid hostname.")

    redir_status = str(redir.get("status") or "disabled")
    if redir_status == "disabled":
        missing.append("Redirect analysis was not run (opt-in offline mode).")
    elif redir_status in ("timeout", "unreachable", "error"):
        missing.append(f"Redirect analysis inconclusive ({redir.get('status_label', redir_status)}).")
    elif redir_status == "no_redirect":
        positives.append("No HTTP redirects were detected when probing the destination.")
    elif redir_status == "blocked_for_safety":
        add_susp(
            "Unsafe Redirect Target Blocked",
            "Redirect Analysis",
            "high",
            str(redir.get("error") or "A redirect destination was blocked for safety."),
        )
    if redir.get("enabled"):
        for ind in redir.get("indicators") or []:
            add_susp(
                str(ind.get("name", "Redirect Signal")),
                "Redirect Analysis",
                str(ind.get("severity", "low")),
                str(ind.get("detail", "")),
            )

    # ------------------------------------------------------------------
    # 4. Website Content Analysis
    # ------------------------------------------------------------------
    web_code = str(web.get("status_code") or "disabled")
    if web_code == "disabled":
        missing.append("Website HTML content inspection was not run (opt-in offline mode).")
    elif web_code != "completed":
        missing.append(f"Website content analysis unavailable ({web_code}).")
    else:
        ext_forms = int(web.get("external_form_actions", 0) or 0)
        if int(web.get("form_count", 0) or 0) > 0 and ext_forms == 0:
            positives.append("Observed HTML form(s) submit to the same registered domain.")
        for ind in web.get("suspicious_indicators") or []:
            sev = str(ind.get("severity", "info"))
            if sev in ("low", "moderate", "high", "critical"):
                add_susp(
                    str(ind.get("name", "Website Signal")),
                    "Website Content",
                    sev,
                    str(ind.get("detail", "")),
                )

    # ------------------------------------------------------------------
    # 5. QCRCL Context-Route Consistency
    # ------------------------------------------------------------------
    q_rule_status = str(q_rule.get("consistency_status") or "Context Unavailable")
    q_rule_score = q_rule.get("consistency_score")
    q_ml_avail = bool(q_ml.get("available"))
    q_ml_label = str(q_ml.get("predicted_label") or "Unavailable")

    if not q_ctx.get("context_available"):
        missing.append("QR surrounding context text was unavailable (QR-only image or Tesseract OCR not installed).")
    if q_rule_status == "Insufficient Evidence":
        missing.append("QCRCL comparison inconclusive due to unknown destination purpose or ambiguous context.")
    elif q_rule_status == "Likely Context-Route Match":
        positives.append("QCRCL context-route analysis found the advertised purpose and destination appear consistent.")
    elif q_rule_status == "Potential Context-Route Mismatch":
        add_susp(
            "Potential Context-Route Mismatch",
            "QCRCL Consistency",
            "moderate",
            "Advertised QR context and observed destination purpose appear inconsistent (suspicious indicator, not proof of phishing).",
        )

    if not q_ml_avail and q_ctx.get("context_available"):
        missing.append(f"QCRCL ML consistency model did not score ({q_ml_label}).")

    influencing_features = _extract_influencing_qcrcl_features(
        q_ctx, q_cp, q_dp, web, redir, rules, dom
    )

    # ------------------------------------------------------------------
    # Unified Evidence-Tiered Risk Score (Non-Averaging, Non-Double-Counting)
    # ------------------------------------------------------------------
    score_adjustments: List[Dict[str, object]] = []
    if is_url_scored and rules.get("risk_score") is not None:
        base_score = int(rules["risk_score"])
        score_adjustments.append({"reason": "Rule-based URL score (base)", "points": base_score})
        total = base_score

        if ml_available and ml_label == "Phishing":
            total += 15
            score_adjustments.append({"reason": "Baseline ML Phishing prediction (bounded)", "points": 15})

        if redir.get("https_downgrade"):
            total += 18
            score_adjustments.append({"reason": "HTTPS-to-HTTP redirect downgrade", "points": 18})
        elif redir.get("status") == "blocked_for_safety":
            total += 15
            score_adjustments.append({"reason": "Unsafe redirect target blocked", "points": 15})
        elif redir.get("excessive_redirects"):
            total += 10
            score_adjustments.append({"reason": "Excessive redirect chain", "points": 10})

        web_inds = web.get("suspicious_indicators") or []
        has_ext_form = any("external form" in str(i.get("name", "")).lower() for i in web_inds)
        has_susp_pwd = any("password form on suspicious" in str(i.get("name", "")).lower() for i in web_inds)
        has_urg_pay = any("payment wording with risk" in str(i.get("name", "")).lower() for i in web_inds)
        if has_ext_form:
            total += 18
            score_adjustments.append({"reason": "External HTML form submission target", "points": 18})
        if has_susp_pwd:
            total += 15
            score_adjustments.append({"reason": "Password field on suspicious/unusual destination", "points": 15})
        if has_urg_pay:
            total += 10
            score_adjustments.append({"reason": "Payment wording combined with risk context", "points": 10})

        rule_mismatch = q_rule_status == "Potential Context-Route Mismatch"
        ml_mismatch = q_ml_avail and q_ml.get("predicted_class") == 0
        if rule_mismatch and ml_mismatch:
            total += 16
            score_adjustments.append({"reason": "QCRCL rule + ML agree on mismatch", "points": 16})
        elif rule_mismatch or ml_mismatch:
            total += 10
            score_adjustments.append({"reason": "Single-signal QCRCL mismatch (requires review)", "points": 10})

        unified_score: Optional[int] = max(0, min(100, total))
        cls_info = _classify_unified_score(unified_score)
        main_classification = cls_info["label"]
        risk_level = cls_info["level"]
    else:
        unified_score = None
        main_classification = str(rules.get("classification", "Informational (Non-URL)"))
        risk_level = str(rules.get("risk_level", "info"))
        has_susp_pwd = False
        rule_mismatch = False
        ml_mismatch = False

    # Build top evidence summary lines (strictly factual).
    if suspicious:
        evidence_summary.append(
            f"Identified {len(suspicious)} unique suspicious/cautionary indicator(s) after deduplication."
        )
    else:
        evidence_summary.append("No suspicious indicators were triggered by the active modules.")

    if q_rule_status not in ("Context Unavailable", "Insufficient Evidence"):
        evidence_summary.append(
            f"QCRCL consistency result: {q_rule_status}"
            + (f" (score {q_rule_score}/100, 100=Match)." if q_rule_score is not None else ".")
        )
    if missing:
        evidence_summary.append(f"{len(missing)} module check(s) were skipped, unavailable, or inconclusive.")

    # Visual breakdown by category (strictly real counts — Observed vs Model vs Missing).
    url_obs = len(rules.get("indicators") or [])
    dom_obs = len(dom.get("suspicious_indicators") or []) if dom.get("domain_analysis_status") == "completed" else 0
    redir_obs = len(redir.get("indicators") or []) if redir.get("enabled") else 0
    web_obs = (
        sum(1 for i in (web.get("suspicious_indicators") or []) if i.get("severity") != "info")
        if web_code == "completed"
        else 0
    )
    ctx_obs = (
        1
        if q_rule_status == "Potential Context-Route Mismatch"
        else (1 if q_rule_status == "Partial / Review Recommended" else 0)
    )

    evidence_breakdown = [
        {
            "category": "URL Indicators",
            "observed_flags": url_obs,
            "evidence_type": "Observed Evidence",
            "status": "Checked" if is_url_scored else "Not Applicable",
            "missing": not is_url_scored,
        },
        {
            "category": "Domain Indicators",
            "observed_flags": dom_obs,
            "evidence_type": "Observed Evidence",
            "status": "Checked" if dom.get("domain_analysis_status") == "completed" else "Unavailable",
            "missing": dom.get("domain_analysis_status") != "completed",
        },
        {
            "category": "Redirect Indicators",
            "observed_flags": redir_obs,
            "evidence_type": "Observed Evidence",
            "status": redir.get("status_label", "Not Run"),
            "missing": redir_status in ("disabled", "timeout", "unreachable", "error"),
        },
        {
            "category": "Website Content Indicators",
            "observed_flags": web_obs,
            "evidence_type": "Observed Evidence",
            "status": web.get("analysis_status", "Not Run"),
            "missing": web_code != "completed",
        },
        {
            "category": "Context Consistency Indicators",
            "observed_flags": ctx_obs,
            "evidence_type": "Rule + Experimental ML",
            "status": q_rule_status,
            "missing": q_rule_status in ("Context Unavailable", "Insufficient Evidence"),
        },
    ]

    # 5 separate module summaries
    module_findings = {
        "url_and_rules": {
            "title": "1. URL & Rule-Based Analysis",
            "status": str(rules.get("classification", "N/A")),
            "score": rules.get("risk_score"),
            "score_label": "0–100 provisional rule score",
            "indicator_count": url_obs,
        },
        "baseline_ml": {
            "title": "2. Baseline ML Prediction",
            "status": ml_label,
            "model_name": ml.get("model_name"),
            "phishing_probability": ml_prob,
            "available": ml_available,
            "note": "Uncalibrated model score — NOT a guaranteed probability.",
        },
        "domain_and_redirect": {
            "title": "3. Domain & Redirect Intelligence",
            "domain_status": dom.get("domain_analysis_status", "not_applicable"),
            "domain_risk": dom.get("domain_risk_level", "info"),
            "redirect_status": redir.get("status_label", "Not Run"),
            "redirect_count": int(redir.get("redirect_count", 0) or 0),
            "https_downgrade": bool(redir.get("https_downgrade", False)),
            "hostname_changed": bool(redir.get("hostname_changed", False)),
        },
        "website_content": {
            "title": "4. Website Content Analysis",
            "status": web.get("analysis_status", "Not Run"),
            "status_code": web_code,
            "title_text": web.get("website_title", ""),
            "form_count": int(web.get("form_count", 0) or 0),
            "password_fields": int(web.get("password_fields", 0) or 0),
        },
        "qcrcl_consistency": {
            "title": "5. QCRCL Consistency Analysis",
            "rule_status": q_rule_status,
            "rule_score": q_rule_score,
            "ml_label": q_ml_label,
            "ml_available": q_ml_avail,
            "experimental": True,
        },
    }

    ctx_route_exp = " ".join(q_exp.get("explanations") or []) or str(
        q_rule.get("disclaimer") or "Context-route consistency could not be evaluated."
    )

    actions = _recommended_actions(
        level=risk_level,
        is_url=is_url_scored,
        has_mismatch=bool(rule_mismatch or ml_mismatch),
        has_password_risk=bool(has_susp_pwd),
        has_missing=bool(missing),
    )

    return {
        "main_risk_classification": main_classification,
        "risk_level": risk_level,
        "unified_risk_score": unified_score,
        "score_adjustments": score_adjustments,
        "aggregation_methodology": AGGREGATION_METHODOLOGY,
        "evidence_summary": evidence_summary,
        "positive_safety_indicators": positives,
        "suspicious_indicators": suspicious,
        "missing_or_inconclusive": missing,
        "qcrcl_influencing_features": influencing_features,
        "context_route_explanation": ctx_route_exp,
        "recommended_actions": actions,
        "evidence_breakdown": evidence_breakdown,
        "module_findings": module_findings,
        "limitations": SYSTEM_LIMITATIONS,
    }
