"""Context Purpose Classification Module (Day 8 — QCRCL Foundation).

Classifies the apparent intended purpose advertised by a QR code's surrounding
context using an explainable keyword/phrase rule-based baseline.

No paid language models required. Rule-based match strength is NEVER presented
as a scientifically calibrated probability.
"""

import re
from typing import Dict, List, Tuple

# Ordered category definitions with (term_or_phrase, weight).
# Multi-word phrases carry higher weight than generic single words.
CONTEXT_PURPOSE_RULES: Dict[str, List[Tuple[str, int]]] = {
    "Event registration": [
        ("register for event", 4),
        ("event registration", 4),
        ("register for a college event", 4),
        ("scan to register", 4),
        ("register now", 3),
        ("sign up for", 3),
        ("rsvp", 3),
        ("registration form", 3),
        ("enroll now", 3),
        ("register", 2),
        ("registration", 2),
        ("hackathon", 1),
        ("workshop", 1),
        ("seminar", 1),
        ("conference", 1),
        ("event", 1),
    ],
    "Event information": [
        ("event schedule", 4),
        ("event details", 4),
        ("view the event", 4),
        ("conference agenda", 4),
        ("program schedule", 3),
        ("venue details", 3),
        ("speaker list", 3),
        ("agenda", 2),
        ("schedule", 2),
        ("timetable", 2),
        ("fest", 2),
        ("symposium", 2),
        ("webinar", 2),
        ("meetup", 2),
        ("event", 2),
    ],
    "Education": [
        ("course materials", 4),
        ("lecture notes", 4),
        ("study material", 4),
        ("college portal", 3),
        ("student portal", 3),
        ("download syllabus", 3),
        ("university", 2),
        ("college", 2),
        ("syllabus", 2),
        ("assignment", 2),
        ("classroom", 2),
        ("library", 2),
        ("course", 2),
        ("lecture", 2),
        ("exam", 2),
        ("faculty", 2),
        ("campus", 1),
    ],
    "Banking": [
        ("bank login", 4),
        ("netbanking", 4),
        ("bank account", 4),
        ("account statement", 4),
        ("kyc verification", 4),
        ("update kyc", 4),
        ("banking", 3),
        ("bank", 2),
        ("ifsc", 3),
        ("credit card", 3),
        ("debit card", 3),
        ("loan", 2),
        ("kyc", 3),
    ],
    "Payment": [
        ("scan to pay", 4),
        ("pay now", 4),
        ("make payment", 4),
        ("upi payment", 4),
        ("pay bill", 3),
        ("pay fee", 3),
        ("fee payment", 3),
        ("payment", 3),
        ("upi", 3),
        ("gpay", 3),
        ("phonepe", 3),
        ("paytm", 3),
        ("invoice", 2),
        ("checkout", 2),
        ("donate", 2),
        ("donation", 2),
        ("receipt", 2),
        ("pay", 1),
    ],
    "Shopping": [
        ("shop now", 4),
        ("order now", 4),
        ("view menu", 3),
        ("product catalog", 3),
        ("buy now", 3),
        ("discount offer", 3),
        ("special offer", 2),
        ("coupon", 2),
        ("store", 2),
        ("shop", 2),
        ("product", 2),
        ("sale", 2),
        ("cart", 2),
        ("menu", 2),
        ("catalog", 2),
    ],
    "Login or authentication": [
        ("sign in to your account", 4),
        ("log in to", 4),
        ("verify your account", 4),
        ("account login", 4),
        ("two-factor", 3),
        ("enter password", 3),
        ("login", 3),
        ("log in", 3),
        ("sign in", 3),
        ("signin", 3),
        ("authenticate", 3),
        ("password", 2),
        ("credentials", 2),
        ("otp", 2),
        ("sso", 2),
    ],
    "Social media": [
        ("follow us", 4),
        ("join our group", 3),
        ("subscribe to", 3),
        ("instagram", 3),
        ("facebook", 3),
        ("linkedin", 3),
        ("youtube", 3),
        ("twitter", 3),
        ("whatsapp", 3),
        ("telegram", 3),
        ("social media", 3),
    ],
    "Healthcare": [
        ("book appointment", 4),
        ("medical report", 4),
        ("patient portal", 4),
        ("hospital", 3),
        ("clinic", 3),
        ("doctor", 3),
        ("prescription", 3),
        ("pharmacy", 3),
        ("appointment", 2),
        ("healthcare", 3),
        ("medical", 2),
        ("health", 2),
    ],
    "General information": [
        ("learn more", 2),
        ("more information", 2),
        ("visit our website", 2),
        ("contact us", 2),
        ("about us", 2),
        ("brochure", 2),
        ("details", 1),
        ("guide", 1),
        ("info", 1),
        ("website", 1),
    ],
}


def _extract_supporting_phrase(text: str, term: str) -> str:
    """Return a short snippet surrounding the matched term from the real text."""
    match = re.search(rf"\b{re.escape(term)}\b", text, re.IGNORECASE)
    if not match:
        return term
    start = max(0, match.start() - 24)
    end = min(len(text), match.end() + 28)
    snippet = text[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(text):
        snippet = snippet + "..."
    return snippet


def classify_context_purpose(context_data: Dict[str, object]) -> Dict[str, object]:
    """Classify apparent intended purpose from extracted QR context.

    Returns:
        Dictionary with detected_purpose, relevant_keywords, supporting_phrases,
        match_strength (NOT a calibrated probability), is_ambiguous, status,
        candidate_purposes, and explanatory note.
    """
    if not context_data or not context_data.get("context_available"):
        return {
            "detected_purpose": "Unknown purpose",
            "relevant_keywords": [],
            "supporting_phrases": [],
            "match_strength": "none",
            "raw_match_score": 0,
            "is_ambiguous": False,
            "status": "unknown",
            "candidate_purposes": [],
            "note": (
                "No surrounding QR context was available, so intended purpose cannot be inferred."
            ),
        }

    text = str(context_data.get("context_text") or "").strip()
    text_lower = text.lower()
    if not text_lower:
        return {
            "detected_purpose": "Unknown purpose",
            "relevant_keywords": [],
            "supporting_phrases": [],
            "match_strength": "none",
            "raw_match_score": 0,
            "is_ambiguous": False,
            "status": "unknown",
            "candidate_purposes": [],
            "note": "Context text was empty.",
        }

    scored: List[Tuple[str, int, List[str]]] = []
    for category, weighted_terms in CONTEXT_PURPOSE_RULES.items():
        score = 0
        hits: List[str] = []
        for term, weight in weighted_terms:
            if re.search(rf"\b{re.escape(term)}\b", text_lower):
                score += weight
                hits.append(term)
        if score > 0:
            scored.append((category, score, hits))

    if not scored:
        return {
            "detected_purpose": "Unknown purpose",
            "relevant_keywords": [],
            "supporting_phrases": [text[:120]],
            "match_strength": "none",
            "raw_match_score": 0,
            "is_ambiguous": False,
            "status": "unknown",
            "candidate_purposes": [],
            "note": (
                "Extracted text did not match any known purpose keywords. Rule-based classification remains unknown."
            ),
        }

    scored.sort(key=lambda item: item[1], reverse=True)
    top_category, top_score, top_hits = scored[0]

    # Prefer specific registration/event intent over generic 'General information' when tied.
    if len(scored) >= 2 and scored[1][1] == top_score and top_category == "General information":
        top_category, top_score, top_hits = scored[1]

    is_ambiguous = False
    if len(scored) >= 2:
        second_cat, second_score, _ = scored[1]
        if second_cat != "General information" and second_score >= max(top_score - 1, 2):
            # Event registration & Event information often share 'event'; do not mark trivially ambiguous if one has explicit registration.
            pair = {top_category, second_cat}
            if pair != {"Event registration", "Event information"}:
                is_ambiguous = True

    if top_score >= 6:
        strength = "strong"
    elif top_score >= 3:
        strength = "moderate"
    else:
        strength = "weak"

    phrases: List[str] = []
    for hit in top_hits[:3]:
        snip = _extract_supporting_phrase(text, hit)
        if snip not in phrases:
            phrases.append(snip)

    candidates = [
        {"purpose": cat, "score": sc, "keywords": kws[:5]}
        for cat, sc, kws in scored[:3]
    ]

    return {
        "detected_purpose": top_category,
        "relevant_keywords": top_hits[:8],
        "supporting_phrases": phrases,
        "match_strength": strength,
        "raw_match_score": top_score,
        "is_ambiguous": is_ambiguous,
        "status": "ambiguous" if is_ambiguous else "classified",
        "candidate_purposes": candidates,
        "note": (
            f"Rule-based context match strength is '{strength}' (score={top_score}). "
            "This is NOT a scientifically calibrated probability."
        ),
    }
