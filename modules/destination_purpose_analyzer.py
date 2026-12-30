"""Destination Purpose Analysis Module (Day 8 — QCRCL Foundation).

Infers the apparent purpose of a QR destination strictly from available Day 6
and Day 7 evidence (website HTML content when inspected, URL path hints,
redirects, forms, and content indicators).

Important rules:
    - Never assumes a domain name alone proves website purpose.
    - Never classifies an inaccessible website as malicious.
    - Never automatically equates login forms or payment content with phishing.
    - Kept strictly separate from the Day 4/5 ML phishing prediction.
"""

import re
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlsplit

DEST_PURPOSE_RULES: Dict[str, List[Tuple[str, int]]] = {
    "Registration": [
        ("register", 3),
        ("registration", 3),
        ("sign up", 3),
        ("signup", 3),
        ("enroll", 3),
        ("rsvp", 3),
        ("apply now", 3),
        ("application form", 3),
        ("join event", 3),
    ],
    "Event information": [
        ("event schedule", 4),
        ("event details", 4),
        ("agenda", 3),
        ("schedule", 2),
        ("speakers", 2),
        ("venue", 2),
        ("conference", 2),
        ("workshop", 2),
        ("seminar", 2),
        ("webinar", 2),
        ("hackathon", 2),
        ("symposium", 2),
        ("event", 2),
    ],
    "Education": [
        ("course materials", 4),
        ("lecture notes", 4),
        ("syllabus", 3),
        ("university", 2),
        ("college", 2),
        ("student", 2),
        ("courses", 2),
        ("course", 2),
        ("library", 2),
        ("assignment", 2),
        ("timetable", 2),
        ("grades", 2),
        ("campus", 1),
    ],
    "Banking": [
        ("netbanking", 4),
        ("bank login", 4),
        ("bank account", 4),
        ("online banking", 4),
        ("account statement", 4),
        ("banking", 3),
        ("kyc", 3),
        ("ifsc", 3),
        ("credit card", 3),
        ("debit card", 3),
        ("bank", 2),
    ],
    "Payment": [
        ("checkout", 3),
        ("pay now", 4),
        ("make payment", 4),
        ("billing", 3),
        ("invoice", 3),
        ("upi", 3),
        ("payment", 3),
        ("donate", 2),
        ("wallet", 2),
        ("cvv", 4),
        ("card number", 4),
    ],
    "Shopping": [
        ("add to cart", 4),
        ("shopping cart", 4),
        ("shop", 2),
        ("product", 2),
        ("store", 2),
        ("order", 2),
        ("catalog", 2),
        ("discount", 2),
        ("menu", 2),
    ],
    "Login or authentication": [
        ("sign in", 3),
        ("signin", 3),
        ("log in", 3),
        ("login", 3),
        ("password", 2),
        ("credentials", 3),
        ("authenticate", 3),
        ("two-factor", 3),
        ("otp", 2),
        ("sso", 2),
    ],
    "Social media": [
        ("follow us", 3),
        ("profile", 1),
        ("instagram", 3),
        ("facebook", 3),
        ("linkedin", 3),
        ("youtube", 3),
        ("twitter", 3),
        ("whatsapp", 3),
        ("telegram", 3),
    ],
    "General information": [
        ("about us", 2),
        ("contact us", 2),
        ("overview", 1),
        ("documentation", 2),
        ("guide", 1),
        ("help", 1),
        ("welcome", 1),
    ],
}


def analyze_destination_purpose(
    url: str,
    domain_intelligence: Optional[Dict[str, object]] = None,
    redirect_analysis: Optional[Dict[str, object]] = None,
    website_content: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Infer apparent destination purpose from real Day 6/7 evidence only."""
    redir = redirect_analysis or {}
    web = website_content or {}
    dom = domain_intelligence or {}

    final_url = str(redir.get("final_url") or url or "").strip()
    final_host = str(redir.get("final_hostname") or dom.get("normalized_hostname") or "").lower()

    try:
        path_text = (urlsplit(final_url).path or "").lower()
    except ValueError:
        path_text = ""
    path_words = re.sub(r"[/_\-.]+", " ", path_text).strip()

    web_available = str(web.get("status_code") or "") == "completed"
    title = str(web.get("website_title") or "") if web_available else ""
    meta_desc = str(web.get("meta_description") or "") if web_available else ""
    login_kws = list(web.get("login_keywords") or []) if web_available else []
    payment_kws = list(web.get("payment_keywords") or []) if web_available else []
    password_fields = int(web.get("password_fields", 0) or 0) if web_available else 0
    form_count = int(web.get("form_count", 0) or 0) if web_available else 0
    ext_form_actions = int(web.get("external_form_actions", 0) or 0) if web_available else 0

    # Record objective behavior indicators (never auto-labeling as phishing!).
    behavior_indicators: List[str] = []
    if password_fields > 0:
        behavior_indicators.append("password_field")
    if login_kws:
        behavior_indicators.append("login_content")
    if payment_kws:
        behavior_indicators.append("payment_content")
    if form_count > 0:
        behavior_indicators.append("html_form")
    if ext_form_actions > 0:
        behavior_indicators.append("external_form_action")
    if redir.get("https_downgrade"):
        behavior_indicators.append("https_downgrade")
    if redir.get("hostname_changed"):
        behavior_indicators.append("hostname_changed")
    if redir.get("shortener_redirect_detected"):
        behavior_indicators.append("shortener_redirect")

    # Build weighted evidence text sources WITHOUT using raw domain name alone as proof.
    evidence_sources: List[str] = []
    weighted_texts: List[Tuple[str, float]] = []

    if web_available:
        if title:
            weighted_texts.append((title.lower(), 1.5))
            evidence_sources.append("website_title")
        if meta_desc:
            weighted_texts.append((meta_desc.lower(), 1.2))
            evidence_sources.append("meta_description")
        if login_kws:
            weighted_texts.append((" ".join(login_kws).lower(), 1.0))
            evidence_sources.append("login_keywords")
        if payment_kws:
            weighted_texts.append((" ".join(payment_kws).lower(), 1.0))
            evidence_sources.append("payment_keywords")

    # URL path provides lighter supporting evidence only.
    if path_words:
        weighted_texts.append((path_words, 0.8))
        evidence_sources.append("url_path")

    # If website content is unavailable and no URL path cues exist, honestly return Unknown.
    if not weighted_texts:
        return {
            "detected_purpose": "Unknown purpose",
            "relevant_keywords": [],
            "evidence_sources": evidence_sources,
            "behavior_indicators": behavior_indicators,
            "final_hostname": final_host,
            "website_available": web_available,
            "match_strength": "none",
            "raw_match_score": 0.0,
            "is_ambiguous": False,
            "status": "insufficient_evidence",
            "candidate_purposes": [],
            "note": (
                "Website content could not be inspected and no clear URL path cues exist. "
                "Destination purpose remains unknown (inaccessible pages are NOT assumed malicious)."
            ),
        }

    scored: List[Tuple[str, float, List[str]]] = []
    for category, weighted_terms in DEST_PURPOSE_RULES.items():
        score = 0.0
        hits: List[str] = []
        for term, base_weight in weighted_terms:
            pattern = rf"\b{re.escape(term)}\b"
            matched_here = False
            for src_text, src_mult in weighted_texts:
                if re.search(pattern, src_text):
                    score += base_weight * src_mult
                    matched_here = True
            if matched_here and term not in hits:
                hits.append(term)
        # Boost Banking/Login slightly when HTML literally contains a password field + matching wording.
        if category == "Login or authentication" and password_fields > 0 and web_available:
            score += 2.5
            if "password_field" not in hits:
                hits.append("password_field")
        if score > 0:
            scored.append((category, round(score, 2), hits))

    if not scored:
        status_val = "insufficient_evidence" if not web_available else "unknown"
        return {
            "detected_purpose": "Unknown purpose",
            "relevant_keywords": [],
            "evidence_sources": evidence_sources,
            "behavior_indicators": behavior_indicators,
            "final_hostname": final_host,
            "website_available": web_available,
            "match_strength": "none",
            "raw_match_score": 0.0,
            "is_ambiguous": False,
            "status": status_val,
            "candidate_purposes": [],
            "note": (
                "Available evidence did not clearly match a destination purpose category."
                if web_available
                else "Website content was unavailable and URL path cues were insufficient to identify purpose."
            ),
        }

    scored.sort(key=lambda item: item[1], reverse=True)
    top_cat, top_score, top_hits = scored[0]

    # Prefer specific purpose (e.g., Banking over generic Login) when Banking cues are also strong.
    if top_cat == "Login or authentication":
        for cat, sc, hits in scored[1:]:
            if cat == "Banking" and sc >= top_score * 0.7:
                top_cat, top_score, top_hits = cat, sc, hits
                break

    if not web_available and top_score < 2.0:
        return {
            "detected_purpose": "Unknown purpose",
            "relevant_keywords": top_hits[:6],
            "evidence_sources": evidence_sources,
            "behavior_indicators": behavior_indicators,
            "final_hostname": final_host,
            "website_available": False,
            "match_strength": "weak",
            "raw_match_score": top_score,
            "is_ambiguous": False,
            "status": "insufficient_evidence",
            "candidate_purposes": [{"purpose": c, "score": s} for c, s, _ in scored[:3]],
            "note": (
                "Website content was unavailable; only weak URL path hints existed, "
                "so destination purpose remains unknown."
            ),
        }

    is_ambiguous = False
    if len(scored) >= 2:
        sec_cat, sec_score, _ = scored[1]
        if sec_cat != "General information" and sec_score >= top_score * 0.85 and sec_score >= 3.0:
            if {top_cat, sec_cat} not in ({"Event information", "Registration"}, {"Banking", "Login or authentication"}):
                is_ambiguous = True

    if top_score >= 7.0:
        strength = "strong"
    elif top_score >= 3.5:
        strength = "moderate"
    else:
        strength = "weak"

    note = (
        f"Destination purpose inferred from {', '.join(sorted(set(evidence_sources)))} "
        f"(rule-based strength='{strength}', NOT an ML prediction)."
    )
    if not web_available:
        note += " Note: Website HTML was unavailable, so this relies on limited URL path evidence only."

    return {
        "detected_purpose": top_cat,
        "relevant_keywords": top_hits[:8],
        "evidence_sources": sorted(set(evidence_sources)),
        "behavior_indicators": behavior_indicators,
        "final_hostname": final_host,
        "website_available": web_available,
        "match_strength": strength,
        "raw_match_score": top_score,
        "is_ambiguous": is_ambiguous,
        "status": "ambiguous" if is_ambiguous else "classified",
        "candidate_purposes": [{"purpose": c, "score": s, "keywords": k[:5]} for c, s, k in scored[:3]],
        "note": note,
    }
