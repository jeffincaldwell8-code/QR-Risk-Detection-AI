"""Context-Route Consistency Analyzer (Day 8 — Core QCRCL Foundation).

Compares the QR code's surrounding context and inferred intended purpose against
the actual destination purpose and observed behavior indicators.

UNAMBIGUOUS SCORING DIRECTION:
    consistency_score range is 0–100:
        100 = Strong Consistency (Likely Context-Route Match)
          0 = Strong Inconsistency (Potential Context-Route Mismatch)
       None = Insufficient Evidence (cannot score reliably)

IMPORTANT:
    A context-route mismatch is a suspicious indicator requiring review —
    NOT automatic proof of phishing. This Day 8 foundation is a transparent,
    configurable rule-based baseline and is NOT yet scientifically validated.
"""

from typing import Dict, List, Optional, Set, Tuple

SCORE_DIRECTION = (
    "0–100 scale: 100 = Strong Consistency (Match), 0 = Strong Inconsistency (Mismatch). "
    "None = Insufficient Evidence."
)

# Configurable transparent scoring weights (must sum to 100).
DEFAULT_WEIGHTS: Dict[str, int] = {
    "purpose_alignment": 40,
    "action_behavior_alignment": 25,
    "keyword_overlap": 20,
    "content_presence": 15,
}

# Normalize closely related context vs destination category names.
def _norm_purpose(purpose: str) -> str:
    p = (purpose or "").strip().lower()
    if p in ("event registration", "registration"):
        return "registration"
    if p in ("event information", "event"):
        return "event_info"
    if p in ("login or authentication", "login"):
        return "login"
    if p == "education":
        return "education"
    if p == "banking":
        return "banking"
    if p == "payment":
        return "payment"
    if p == "shopping":
        return "shopping"
    if p == "social media":
        return "social_media"
    if p == "healthcare":
        return "healthcare"
    if p == "general information":
        return "general_info"
    return "unknown"


# Compatible purpose pairs that should NOT trigger false mismatch warnings.
COMPATIBLE_PAIRS: Set[Tuple[str, str]] = {
    ("event_info", "registration"),
    ("registration", "event_info"),
    ("event_info", "education"),
    ("education", "event_info"),
    ("education", "login"),          # Campus/LMS portals commonly require sign-in
    ("education", "registration"),   # Course/event enrollment
    ("registration", "education"),
    ("shopping", "payment"),         # Checkout pages
    ("payment", "shopping"),
    ("banking", "payment"),
    ("payment", "banking"),
    ("banking", "login"),            # Online banking sign-in
    ("login", "banking"),
    ("healthcare", "login"),         # Patient portal sign-in
    ("healthcare", "registration"),  # Appointment booking
    ("general_info", "event_info"),
    ("general_info", "education"),
    ("general_info", "shopping"),
    ("general_info", "healthcare"),
    ("general_info", "social_media"),
}

# Strongly conflicting pairs that warrant clear mismatch review.
HIGH_CONFLICT_PAIRS: Set[Tuple[str, str]] = {
    ("event_info", "banking"),
    ("registration", "banking"),
    ("education", "banking"),
    ("social_media", "banking"),
    ("healthcare", "banking"),
    ("event_info", "payment"),
    ("general_info", "banking"),
    ("general_info", "payment"),
    ("social_media", "payment"),
}


def analyze_context_route_consistency(
    context_data: Dict[str, object],
    context_purpose: Dict[str, object],
    destination_purpose: Dict[str, object],
    weights: Optional[Dict[str, int]] = None,
) -> Dict[str, object]:
    """Compare QR context, intended purpose, destination purpose, and behavior.

    Returns a structured dict with unambiguous 0–100 consistency_score
    (100 = strong match, 0 = strong mismatch, None = insufficient evidence).
    """
    cfg = dict(DEFAULT_WEIGHTS)
    if weights:
        cfg.update(weights)

    ctx_available = bool(context_data.get("context_available"))
    ctx_label = str(context_purpose.get("detected_purpose") or "Unknown purpose")
    dst_label = str(destination_purpose.get("detected_purpose") or "Unknown purpose")
    web_available = bool(destination_purpose.get("website_available"))

    ctx_norm = _norm_purpose(ctx_label)
    dst_norm = _norm_purpose(dst_label)
    behavior = set(destination_purpose.get("behavior_indicators") or [])

    matching_indicators: List[str] = []
    mismatch_indicators: List[str] = []
    evidence: List[str] = []

    if ctx_available:
        evidence.append(f"Context source: {context_data.get('context_source', 'unknown')} ({ctx_label}).")
    if destination_purpose.get("evidence_sources"):
        evidence.append(
            f"Destination evidence sources: {', '.join(destination_purpose['evidence_sources'])} ({dst_label})."
        )

    # Case A: Context is unavailable -> cannot perform meaningful consistency comparison.
    if not ctx_available:
        return {
            "context_purpose": ctx_label,
            "destination_purpose": dst_label,
            "consistency_status": "Context Unavailable",
            "consistency_score": None,
            "score_direction": SCORE_DIRECTION,
            "mismatch_indicators": [],
            "matching_indicators": [],
            "evidence": evidence or ["No surrounding contextual text was available in the uploaded image."],
            "score_breakdown": {},
            "weights_used": cfg,
            "analysis_status": "context_unavailable",
            "disclaimer": "Insufficient contextual evidence — mismatch cannot be evaluated without surrounding context.",
        }

    # Case B: Context exists, but destination purpose is unknown / inaccessible.
    if dst_norm == "unknown":
        return {
            "context_purpose": ctx_label,
            "destination_purpose": dst_label,
            "consistency_status": "Insufficient Evidence",
            "consistency_score": None,
            "score_direction": SCORE_DIRECTION,
            "mismatch_indicators": [],
            "matching_indicators": [],
            "evidence": evidence + ["Destination purpose could not be determined from available evidence."],
            "score_breakdown": {},
            "weights_used": cfg,
            "analysis_status": "insufficient_evidence",
            "disclaimer": (
                "An inaccessible or unknown destination is NOT classified as a mismatch or phishing."
            ),
        }

    # Case C: Context purpose itself is unknown.
    if ctx_norm == "unknown":
        return {
            "context_purpose": ctx_label,
            "destination_purpose": dst_label,
            "consistency_status": "Insufficient Evidence",
            "consistency_score": None,
            "score_direction": SCORE_DIRECTION,
            "mismatch_indicators": [],
            "matching_indicators": [],
            "evidence": evidence + ["Intended purpose from the surrounding context could not be identified."],
            "score_breakdown": {},
            "weights_used": cfg,
            "analysis_status": "insufficient_evidence",
            "disclaimer": "Context wording was too ambiguous to establish an advertised purpose.",
        }

    # 1. Purpose Alignment (0 .. cfg['purpose_alignment'])
    if ctx_norm == dst_norm:
        purpose_pts = cfg["purpose_alignment"]
        matching_indicators.append(
            f"Context purpose ('{ctx_label}') directly matches destination purpose ('{dst_label}')."
        )
    elif (ctx_norm, dst_norm) in COMPATIBLE_PAIRS:
        purpose_pts = round(cfg["purpose_alignment"] * 0.78)
        matching_indicators.append(
            f"Context purpose ('{ctx_label}') is compatible with destination purpose ('{dst_label}')."
        )
    elif (ctx_norm, dst_norm) in HIGH_CONFLICT_PAIRS:
        purpose_pts = 0
        mismatch_indicators.append(
            f"Strong purpose conflict: context advertises '{ctx_label}', while destination appears to be '{dst_label}'."
        )
    else:
        purpose_pts = round(cfg["purpose_alignment"] * 0.25)
        mismatch_indicators.append(
            f"Purpose divergence: context suggests '{ctx_label}', while destination suggests '{dst_label}'."
        )

    # 2. Advertised Action vs Destination Behavior (0 .. cfg['action_behavior_alignment'])
    behavior_pts = cfg["action_behavior_alignment"]
    sensitive_expected = ctx_norm in ("banking", "payment", "login", "shopping")

    if not sensitive_expected and "password_field" in behavior and dst_norm not in ("education", "healthcare"):
        behavior_pts -= round(cfg["action_behavior_alignment"] * 0.65)
        mismatch_indicators.append(
            "Destination requests a password field even though the advertised context does not clearly expect authentication."
        )
    elif not sensitive_expected and "payment_content" in behavior and ctx_norm not in ("registration",):
        behavior_pts -= round(cfg["action_behavior_alignment"] * 0.55)
        mismatch_indicators.append(
            "Destination displays payment-related content unexpected from the advertised context."
        )

    if "external_form_action" in behavior:
        behavior_pts -= round(cfg["action_behavior_alignment"] * 0.45)
        mismatch_indicators.append(
            "Destination form submits data to a different registered domain."
        )

    if "https_downgrade" in behavior:
        behavior_pts -= round(cfg["action_behavior_alignment"] * 0.35)
        mismatch_indicators.append(
            "Redirect chain downgraded transport encryption from HTTPS to plain HTTP."
        )

    if behavior_pts == cfg["action_behavior_alignment"] and web_available:
        matching_indicators.append("Observed destination behavior raises no unexpected sensitive-action conflict.")
    behavior_pts = max(0, behavior_pts)

    # 3. Keyword Overlap (0 .. cfg['keyword_overlap'])
    ctx_kws = {k.lower() for k in (context_purpose.get("relevant_keywords") or [])}
    dst_kws = {k.lower() for k in (destination_purpose.get("relevant_keywords") or [])}
    # Include simple single-word tokens from multi-word phrases for fairer overlap.
    ctx_tokens = {tok for kw in ctx_kws for tok in kw.split() if len(tok) >= 3}
    dst_tokens = {tok for kw in dst_kws for tok in kw.split() if len(tok) >= 3}
    shared_tokens = sorted(ctx_tokens.intersection(dst_tokens))

    if ctx_tokens and dst_tokens:
        overlap_ratio = len(shared_tokens) / max(min(len(ctx_tokens), len(dst_tokens)), 1)
        keyword_pts = round(cfg["keyword_overlap"] * min(1.0, overlap_ratio))
        if shared_tokens:
            matching_indicators.append(
                f"Shared purpose keywords between context and destination: {', '.join(shared_tokens[:6])}."
            )
        else:
            mismatch_indicators.append("No direct purpose-keyword overlap between context and destination.")
    else:
        keyword_pts = round(cfg["keyword_overlap"] * 0.5)

    # 4. Content Evidence Strength (0 .. cfg['content_presence'])
    if web_available:
        content_pts = cfg["content_presence"]
        matching_indicators.append("Actual website HTML content was available to corroborate the destination purpose.")
    else:
        content_pts = round(cfg["content_presence"] * 0.4)
        evidence.append("Website HTML was unavailable; comparison relies on partial URL evidence.")

    total_score = max(0, min(100, purpose_pts + behavior_pts + keyword_pts + content_pts))

    if total_score >= 70 and not ((ctx_norm, dst_norm) in HIGH_CONFLICT_PAIRS):
        status = "Likely Context-Route Match"
    elif total_score >= 45:
        status = "Partial / Review Recommended"
    else:
        status = "Potential Context-Route Mismatch"

    return {
        "context_purpose": ctx_label,
        "destination_purpose": dst_label,
        "consistency_status": status,
        "consistency_score": total_score,
        "score_direction": SCORE_DIRECTION,
        "mismatch_indicators": mismatch_indicators,
        "matching_indicators": matching_indicators,
        "evidence": evidence,
        "score_breakdown": {
            "purpose_alignment": purpose_pts,
            "action_behavior_alignment": behavior_pts,
            "keyword_overlap": keyword_pts,
            "content_presence": content_pts,
        },
        "weights_used": cfg,
        "analysis_status": "completed",
        "disclaimer": (
            "A mismatch score is a suspicious indicator requiring review — NOT automatic proof of phishing. "
            "This Day 8 heuristic baseline is not yet scientifically validated."
        ),
    }
