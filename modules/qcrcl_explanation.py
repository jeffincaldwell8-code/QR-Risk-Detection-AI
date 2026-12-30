"""QCRCL Evidence-Based Explanation Engine (Day 8 Foundation).

Converts actual outputs from:
    - qr_context_extractor
    - context_purpose_analyzer
    - destination_purpose_analyzer
    - context_route_consistency

into clear, human-readable explanations grounded strictly in observed signals.
Never invents context, destination behavior, or scientific validation claims.
"""

from typing import Dict, List


def build_qcrcl_explanations(
    context_data: Dict[str, object],
    context_purpose: Dict[str, object],
    destination_purpose: Dict[str, object],
    consistency: Dict[str, object],
) -> Dict[str, object]:
    """Build plain-language explanations for the Day 8 QCRCL analysis."""
    lines: List[str] = []

    ctx_available = bool(context_data.get("context_available"))
    ctx_source = str(context_data.get("context_source") or "none")
    ctx_label = str(context_purpose.get("detected_purpose") or "Unknown purpose")
    dst_label = str(destination_purpose.get("detected_purpose") or "Unknown purpose")
    web_available = bool(destination_purpose.get("website_available"))
    behavior = set(destination_purpose.get("behavior_indicators") or [])
    status = str(consistency.get("consistency_status") or "Insufficient Evidence")

    # 1. Context statement
    if not ctx_available:
        lines.append("The uploaded image contains no readable contextual text.")
    elif ctx_label != "Unknown purpose":
        origin = "The poster/context" if ctx_source == "ocr" else "The provided context text"
        lines.append(f"{origin} appears to advertise a {ctx_label.lower()} page.")
    else:
        lines.append("Contextual text was found, but its advertised purpose could not be clearly determined.")

    # 2. Destination statement
    if not web_available and dst_label == "Unknown purpose":
        lines.append("The website could not be inspected, so destination purpose remains unknown.")
    elif dst_label == "Banking" and "password_field" in behavior:
        lines.append("The destination website appears to request banking credentials.")
    elif dst_label != "Unknown purpose":
        lines.append(f"The destination appears to serve a {dst_label.lower()} purpose.")
    else:
        lines.append("The destination purpose remains unknown based on available evidence.")

    # 3. Behavior statements (strictly real signals)
    if "password_field" in behavior and dst_label != "Banking":
        lines.append("The destination website contains a password input field.")
    if "payment_content" in behavior:
        lines.append("The destination page contains payment-related content.")
    if "external_form_action" in behavior:
        lines.append("An HTML form on the destination submits data to a different registered domain.")

    # 4. Consistency verdict statement
    if status == "Likely Context-Route Match":
        lines.append("The advertised purpose and detected destination purpose appear consistent.")
        lines.append("The destination contains content related to the advertised purpose.")
    elif status == "Potential Context-Route Mismatch":
        lines.append("The advertised purpose and detected destination purpose appear inconsistent.")
        lines.append("A context-route mismatch is a suspicious indicator, not automatic proof of phishing.")
    elif status == "Partial / Review Recommended":
        lines.append("Context and destination show partial alignment; manual review is recommended.")
    else:
        lines.append("There is insufficient evidence to reliably verify context-route consistency.")

    # Deduplicate while preserving order.
    unique_lines: List[str] = []
    for line in lines:
        if line not in unique_lines:
            unique_lines.append(line)

    return {
        "consistency_status": status,
        "consistency_score": consistency.get("consistency_score"),
        "score_direction": consistency.get("score_direction"),
        "explanations": unique_lines,
        "disclaimer": (
            "QCRCL Day 8 is a rule-based research foundation — not yet trained with mismatch-based "
            "learning and not scientifically validated."
        ),
    }
