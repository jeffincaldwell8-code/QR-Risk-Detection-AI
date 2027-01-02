"""QCRCL Reliability Evaluator Module (Day 11).

Evaluates the QCRCL Context-Route Consistency module separately from the
URL-only phishing baseline, using ONLY actual pipeline outputs and clearly
labeled synthetic / manual test cases.

Measures:
    - Context extraction success rate
    - Context & destination purpose classification accuracy
    - Consistency classification accuracy, precision, recall, F1-score
    - Confusion matrix (TP, TN, FP, FN for Mismatch=0 vs Match=1)
    - Insufficient-evidence handling rate
    - Comparison vs Day 2 / Day 4-5 URL-only baseline (4 diagnostic buckets)

Honesty note:
    A context mismatch is a suspicious indicator, NOT proof of phishing.
    Synthetic test collection results verify pipeline logic and edge cases,
    NOT real-world phishing detection accuracy.
"""

from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from modules.context_purpose_analyzer import classify_context_purpose
from modules.context_route_consistency import analyze_context_route_consistency
from modules.destination_purpose_analyzer import analyze_destination_purpose
from modules.domain_intelligence import analyze_domain_intelligence
from modules.ml_predictor import get_predictor
from modules.qcrcl_predictor import get_qcrcl_predictor
from modules.qr_context_extractor import extract_qr_context
from modules.redirect_analyzer import analyze_redirects
from modules.url_analyzer import analyze_url_risk
from modules.url_feature_extractor import extract_url_features
from modules.url_validator import validate_qr_content
from modules.website_content_analyzer import parse_html_content

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DAY9_TEST_SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "qcrcl_test.csv"


def build_controlled_test_collection() -> List[Dict[str, object]]:
    """Return the controlled Day 11 QR security test collection.

    All URLs use RFC 2606 reserved domains (.example / .example.org / .example.edu)
    or RFC 5737 documentation IPs (192.0.2.x). No live phishing sites are used.

    Provenance field ``sample_type`` strictly distinguishes:
        - "synthetic": generated scenario for controlled evaluation
        - "manual_test_case": hand-crafted edge/validation case
    """
    return [
        {
            "scenario_id": "S01_NORMAL_HTTPS",
            "scenario_label": "Normal HTTPS website QR code",
            "sample_type": "synthetic",
            "sample_source": "day11_controlled_collection",
            "qr_payload": "https://www.university.example.edu",
            "manual_context": "Scan to visit the university campus portal for courses and lectures.",
            "mock_html": "<html><head><title>University Campus Portal</title></head><body><h1>Courses and Lectures</h1><p>Welcome students to course materials, syllabus, and semester schedule.</p></body></html>",
            "expected_context_purpose": "Education",
            "expected_destination_purpose": "Education",
            "expected_match_label": 1,  # Consistent
        },
        {
            "scenario_id": "S02_SUSPICIOUS_URL_IP",
            "scenario_label": "Suspicious IP-based URL QR code",
            "sample_type": "synthetic",
            "sample_source": "day11_controlled_collection",
            "qr_payload": "http://192.0.2.10/login/verify-account?update=1",
            "manual_context": "Scan to view the college tech fest event schedule.",
            "mock_html": "<html><head><title>Bank Account Login</title></head><body><h1>Online Banking Sign In</h1><form action='http://evil.example/steal'><input type='password' name='pwd'><input type='text' name='acct'></form><p>Enter your bank account password urgently.</p></body></html>",
            "expected_context_purpose": "Event information",
            "expected_destination_purpose": "Banking",
            "expected_match_label": 0,  # Mismatch
        },
        {
            "scenario_id": "S03_URL_SHORTENER",
            "scenario_label": "URL shortening service QR code",
            "sample_type": "synthetic",
            "sample_source": "day11_controlled_collection",
            "qr_payload": "https://bit.ly/3xAmPlE",
            "manual_context": "Scan to register for the annual seminar.",
            "mock_html": "",  # Unavailable destination content -> insufficient evidence
            "expected_context_purpose": "Event registration",
            "expected_destination_purpose": "Unknown purpose",
            "expected_match_label": -1,  # Insufficient evidence
        },
        {
            "scenario_id": "S04_MISLEADING_DESTINATION",
            "scenario_label": "Misleading brand-impersonating destination name",
            "sample_type": "synthetic",
            "sample_source": "day11_controlled_collection",
            "qr_payload": "https://paypal-secure-verify.login-check.example.com/account",
            "manual_context": "Scan to read the charity picnic event brochure.",
            "mock_html": "<html><head><title>Verify Payment Account</title></head><body><h1>Sign In for Payment</h1><p>Enter credit card and password to verify payment transaction.</p><form><input type='password' name='pw'></form></body></html>",
            "expected_context_purpose": "Event information",
            "expected_destination_purpose": "Payment",
            "expected_match_label": 0,  # Mismatch
        },
        {
            "scenario_id": "S05_UNUSUAL_URL_PARAMS",
            "scenario_label": "Unusual URL query parameters & obfuscation",
            "sample_type": "synthetic",
            "sample_source": "day11_controlled_collection",
            "qr_payload": "https://portal.example.org/redirect?next=https%3A%2F%2Fother.example%2Fauth&token=9876543210abcdef&verify=true&session=xyz123",
            "manual_context": "Scan for event registration details.",
            "mock_html": "<html><head><title>Event Registration</title></head><body><h1>Register for Annual Workshop</h1><p>Fill out the event registration form to reserve your seat.</p></body></html>",
            "expected_context_purpose": "Event registration",
            "expected_destination_purpose": "Registration",
            "expected_match_label": 1,  # Consistent
        },
        {
            "scenario_id": "S06_LEGIT_CTX_SUSP_DEST",
            "scenario_label": "Legitimate-looking context with suspicious banking destination",
            "sample_type": "synthetic",
            "sample_source": "day11_controlled_collection",
            "qr_payload": "https://www.workshop-info.example.org/docs",
            "manual_context": "Scan to view the free robotics workshop schedule and venue map.",
            "mock_html": "<html><head><title>NetBanking Login</title></head><body><h1>Bank Account Verification</h1><p>Log in to your bank account with password and OTP for wire transfer.</p><form action='https://collector.example.net/post'><input type='password' name='p'></form></body></html>",
            "expected_context_purpose": "Event information",
            "expected_destination_purpose": "Banking",
            "expected_match_label": 0,  # Mismatch (URL itself looks clean!)
        },
        {
            "scenario_id": "S07_MATCHING_CTX_DEST",
            "scenario_label": "Matching shopping context and checkout destination",
            "sample_type": "synthetic",
            "sample_source": "day11_controlled_collection",
            "qr_payload": "https://shop.bookstore.example.com/checkout",
            "manual_context": "Scan to buy textbooks and view the online store cart.",
            "mock_html": "<html><head><title>Bookstore Checkout</title></head><body><h1>Order Cart and Store Payment</h1><p>Review your shopping order and proceed to checkout.</p></body></html>",
            "expected_context_purpose": "Shopping",
            "expected_destination_purpose": "Payment",  # Compatible with shopping!
            "expected_match_label": 1,  # Compatible match
        },
        {
            "scenario_id": "S08_INSUFFICIENT_CONTEXT",
            "scenario_label": "QR code with insufficient/missing context",
            "sample_type": "manual_test_case",
            "sample_source": "day11_controlled_collection",
            "qr_payload": "https://www.example.org",
            "manual_context": "",
            "mock_html": "<html><head><title>Example Domain</title></head><body><p>General illustrative documentation page.</p></body></html>",
            "expected_context_purpose": "Unknown purpose",
            "expected_destination_purpose": "General information",
            "expected_match_label": -1,  # Insufficient evidence (no context)
        },
        {
            "scenario_id": "S09_MATCHING_EVENT_REG",
            "scenario_label": "Matching event registration poster and destination",
            "sample_type": "manual_test_case",
            "sample_source": "day11_controlled_collection",
            "qr_payload": "https://events.college.example.edu/register",
            "manual_context": "Scan to register for the college hackathon event.",
            "mock_html": "<html><head><title>Hackathon Event Registration</title></head><body><h1>Register for College Hackathon</h1><p>Sign up for the annual college event and submit your team registration.</p></body></html>",
            "expected_context_purpose": "Event registration",
            "expected_destination_purpose": "Registration",
            "expected_match_label": 1,
        },
        {
            "scenario_id": "S10_NON_URL_TEXT",
            "scenario_label": "Non-URL plain text QR payload",
            "sample_type": "manual_test_case",
            "sample_source": "day11_controlled_collection",
            "qr_payload": "ROOM-204-LAB-PASS-INFO",
            "manual_context": "Scan for lab room label information.",
            "mock_html": "",
            "expected_context_purpose": "General information",
            "expected_destination_purpose": "Unknown purpose",
            "expected_match_label": -1,
        },
        {
            "scenario_id": "S11_MATCHING_EDU_LOGIN",
            "scenario_label": "Compatible education context with LMS sign-in portal",
            "sample_type": "synthetic",
            "sample_source": "day11_controlled_collection",
            "qr_payload": "https://lms.campus.example.edu/login",
            "manual_context": "Scan to access university course materials and syllabus.",
            "mock_html": "<html><head><title>Student Course Portal Login</title></head><body><h1>Campus Sign In</h1><p>Sign in with your university student credentials to access course lectures.</p><form><input type='password' name='pass'></form></body></html>",
            "expected_context_purpose": "Education",
            "expected_destination_purpose": "Education",
            "expected_match_label": 1,
        },
        {
            "scenario_id": "S12_CONTEXT_PAYMENT_MISMATCH",
            "scenario_label": "Healthcare brochure redirecting to unrelated shopping checkout",
            "sample_type": "synthetic",
            "sample_source": "day11_controlled_collection",
            "qr_payload": "https://clinic-notice.example.org/visit",
            "manual_context": "Scan to view clinic doctor appointment hours and medical patient info.",
            "mock_html": "<html><head><title>Flash Sale Store</title></head><body><h1>Buy Discount Gadgets</h1><p>Add products to shopping cart and order now with express checkout payment.</p></body></html>",
            "expected_context_purpose": "Healthcare",
            "expected_destination_purpose": "Shopping",
            "expected_match_label": 0,  # Mismatch
        },
    ]


def _rule_status_to_label(status: str) -> int:
    if status == "Likely Context-Route Match":
        return 1
    if status in ("Potential Context-Route Mismatch", "Partial / Review Recommended"):
        return 0
    return -1


def evaluate_qcrcl_module(
    samples: Optional[List[Dict[str, object]]] = None,
    use_url_ml: bool = True,
    use_qcrcl_ml: bool = True,
) -> Dict[str, object]:
    """Run controlled evaluation of QCRCL and compare with URL-only baseline."""
    dataset = samples if samples is not None else build_controlled_test_collection()
    url_predictor = get_predictor() if use_url_ml else None
    qcrcl_predictor = get_qcrcl_predictor() if use_qcrcl_ml else None

    records: List[Dict[str, object]] = []
    ctx_with_expected = 0
    ctx_extracted_ok = 0
    ctx_purpose_correct = 0
    dst_purpose_total = 0
    dst_purpose_correct = 0
    insufficient_expected = 0
    insufficient_handled = 0

    rule_y_true: List[int] = []
    rule_y_pred: List[int] = []
    ml_y_true: List[int] = []
    ml_y_pred: List[int] = []

    comparison_buckets = {
        "url_only_flagged": 0,
        "context_mismatch_only": 0,
        "both_concerning": 0,
        "insufficient_evidence": 0,
        "neither_flagged": 0,
    }

    for item in dataset:
        payload = str(item.get("qr_payload", ""))
        manual_ctx = str(item.get("manual_context", ""))
        mock_html = str(item.get("mock_html", ""))
        exp_ctx_p = str(item.get("expected_context_purpose", ""))
        exp_dst_p = str(item.get("expected_destination_purpose", ""))
        exp_match = int(item.get("expected_match_label", -1))

        validation = validate_qr_content(payload)
        is_url = bool(validation.get("is_http_https") or validation.get("content_type") == "malformed_url")

        url_feats = extract_url_features(payload) if is_url else None
        url_rules = analyze_url_risk(validation, url_feats)
        url_ml = (
            url_predictor.predict_url(payload, extracted_features=url_feats)
            if (is_url and url_predictor is not None)
            else {"available": False, "predicted_label": "Not Applicable"}
        )
        dom_intel = analyze_domain_intelligence(payload, extracted_features=url_feats) if is_url else analyze_domain_intelligence("", None)
        redir_info = analyze_redirects(payload, enabled=False)

        if is_url and mock_html:
            web_info = parse_html_content(
                html=mock_html,
                page_url=payload,
                domain_suspicious=str(url_rules.get("risk_level")) in ("moderate", "high", "critical"),
                hostname_unusual=bool((dom_intel.get("domain_features") or {}).get("is_ip_address")),
            )
        else:
            web_info = {
                "website_title": "",
                "meta_description": "",
                "status_code": "unavailable",
                "analysis_status": "Website content analysis unavailable.",
                "form_count": 0,
                "password_fields": 0,
                "external_form_actions": 0,
                "login_keywords": [],
                "payment_keywords": [],
                "urgent_keywords": [],
                "suspicious_indicators": [],
            }

        ctx_data = extract_qr_context(image_path=None, manual_context=manual_ctx)
        if manual_ctx.strip():
            ctx_with_expected += 1
            if ctx_data.get("context_available"):
                ctx_extracted_ok += 1

        ctx_purpose = classify_context_purpose(ctx_data)
        if manual_ctx.strip() and str(ctx_purpose.get("detected_purpose")) == exp_ctx_p:
            ctx_purpose_correct += 1

        if is_url:
            dst_purpose = analyze_destination_purpose(
                url=payload,
                domain_intelligence=dom_intel,
                redirect_analysis=redir_info,
                website_content=web_info,
            )
        else:
            dst_purpose = {
                "detected_purpose": "Unknown purpose",
                "relevant_keywords": [],
                "evidence_sources": [],
                "behavior_indicators": [],
                "website_available": False,
                "status": "insufficient_evidence",
            }

        dst_purpose_total += 1
        if str(dst_purpose.get("detected_purpose")) == exp_dst_p:
            dst_purpose_correct += 1

        consistency = analyze_context_route_consistency(ctx_data, ctx_purpose, dst_purpose)
        rule_pred = _rule_status_to_label(str(consistency.get("consistency_status")))

        qcrcl_ml = (
            qcrcl_predictor.predict_consistency(
                context_data=ctx_data,
                context_purpose=ctx_purpose,
                destination_purpose=dst_purpose,
                website_content=web_info,
                redirect_analysis=redir_info,
                url_analysis=url_rules,
                domain_intelligence=dom_intel,
            )
            if qcrcl_predictor is not None
            else {"available": False, "predicted_class": None, "predicted_label": "Unavailable"}
        )

        if exp_match == -1:
            insufficient_expected += 1
            if rule_pred == -1:
                insufficient_handled += 1
        else:
            rule_y_true.append(exp_match)
            rule_y_pred.append(rule_pred if rule_pred in (0, 1) else 0)
            if qcrcl_ml.get("available") and qcrcl_ml.get("predicted_class") in (0, 1):
                ml_y_true.append(exp_match)
                ml_y_pred.append(int(qcrcl_ml["predicted_class"]))

        # Baseline vs QCRCL diagnostic bucket (for all cases)
        url_flagged = (
            str(url_rules.get("risk_level")) in ("moderate", "high", "critical")
            or (url_ml.get("available") and url_ml.get("predicted_label") == "Phishing")
        )
        ctx_mismatch = rule_pred == 0
        if rule_pred == -1:
            bucket = "insufficient_evidence"
        elif url_flagged and ctx_mismatch:
            bucket = "both_concerning"
        elif url_flagged and not ctx_mismatch:
            bucket = "url_only_flagged"
        elif ctx_mismatch and not url_flagged:
            bucket = "context_mismatch_only"
        else:
            bucket = "neither_flagged"
        comparison_buckets[bucket] += 1

        records.append(
            {
                "scenario_id": item["scenario_id"],
                "scenario_label": item["scenario_label"],
                "sample_type": item["sample_type"],
                "expected_context_purpose": exp_ctx_p,
                "actual_context_purpose": ctx_purpose.get("detected_purpose"),
                "expected_destination_purpose": exp_dst_p,
                "actual_destination_purpose": dst_purpose.get("detected_purpose"),
                "expected_match_label": exp_match,
                "rule_consistency_status": consistency.get("consistency_status"),
                "rule_consistency_score": consistency.get("consistency_score"),
                "ml_consistency_label": qcrcl_ml.get("predicted_label"),
                "url_rule_level": url_rules.get("risk_level"),
                "url_rule_score": url_rules.get("risk_score"),
                "url_ml_label": url_ml.get("predicted_label"),
                "comparison_bucket": bucket,
            }
        )

    def _binary_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, object]:
        if not y_true:
            return {"count": 0, "accuracy": None, "precision": None, "recall": None, "f1": None, "confusion_matrix": [[0, 0], [0, 0]]}
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
        return {
            "count": len(y_true),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision_match": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
            "recall_match": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
            "f1_match": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
            "precision_mismatch": round(float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
            "recall_mismatch": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
            "f1_mismatch": round(float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
            "confusion_matrix": cm,  # [[TN(0->0), FP(0->1)], [FN(1->0), TP(1->1)]]
            "labels_order": [0, 1],
        }

    return {
        "evaluation_type": "Controlled Synthetic & Manual Test Collection (NOT real-world phishing data)",
        "total_scenarios": len(dataset),
        "sample_type_counts": {
            "synthetic": sum(1 for d in dataset if d.get("sample_type") == "synthetic"),
            "manual_test_case": sum(1 for d in dataset if d.get("sample_type") == "manual_test_case"),
        },
        "context_extraction_success_rate": round(ctx_extracted_ok / max(ctx_with_expected, 1), 4),
        "context_purpose_accuracy": round(ctx_purpose_correct / max(ctx_with_expected, 1), 4),
        "destination_purpose_accuracy": round(dst_purpose_correct / max(dst_purpose_total, 1), 4),
        "insufficient_evidence_handling_rate": round(insufficient_handled / max(insufficient_expected, 1), 4),
        "insufficient_evidence_expected": insufficient_expected,
        "insufficient_evidence_handled": insufficient_handled,
        "rule_consistency_metrics": _binary_metrics(rule_y_true, rule_y_pred),
        "ml_consistency_metrics": _binary_metrics(ml_y_true, ml_y_pred),
        "baseline_comparison_buckets": comparison_buckets,
        "scenario_results": records,
    }


def evaluate_on_day9_test_split(csv_path: Path = DAY9_TEST_SPLIT_PATH) -> Optional[Dict[str, object]]:
    """Re-evaluate saved Day 8 rule & Day 9 ML consistency models on locked synthetic test CSV."""
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    df = df[df["context_destination_match"].isin([0, 1])].copy()
    if df.empty:
        return None

    y_true = [int(v) for v in df["context_destination_match"].tolist()]
    qcrcl_pred = get_qcrcl_predictor()
    rule_preds: List[int] = []
    ml_preds: List[int] = []

    for row in df.to_dict(orient="records"):
        ctx_text = str(row.get("context_text", "") or "")
        ctx_data = {"context_available": bool(ctx_text.strip()), "context_source": "synthetic_dataset", "context_text": ctx_text}
        ctx_p = {"detected_purpose": str(row.get("context_purpose", "Unknown purpose")), "relevant_keywords": []}
        beh_raw = str(row.get("website_behavior_indicators", "") or "")
        beh_list = [b.strip() for b in beh_raw.split(";") if b.strip() and b.strip().lower() != "nan"]
        dst_p = {
            "detected_purpose": str(row.get("destination_purpose", "Unknown purpose")),
            "relevant_keywords": [],
            "evidence_sources": ["synthetic_dataset"],
            "behavior_indicators": beh_list,
            "website_available": True,
        }
        res = analyze_context_route_consistency(ctx_data, ctx_p, dst_p)
        rp = _rule_status_to_label(str(res.get("consistency_status")))
        rule_preds.append(rp if rp in (0, 1) else 0)

        web_info = {
            "website_title": str(row.get("destination_title", "") or ""),
            "meta_description": str(row.get("destination_text", "") or ""),
        }
        ml_res = qcrcl_pred.predict_consistency(ctx_data, ctx_p, dst_p, website_content=web_info)
        mp = ml_res.get("predicted_class")
        ml_preds.append(int(mp) if mp in (0, 1) else 0)

    def _m(preds: List[int]) -> Dict[str, object]:
        return {
            "count": len(y_true),
            "accuracy": round(float(accuracy_score(y_true, preds)), 4),
            "precision": round(float(precision_score(y_true, preds, pos_label=1, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, preds, pos_label=1, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, preds, pos_label=1, zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(y_true, preds, labels=[0, 1]).tolist(),
        }

    return {
        "dataset": str(csv_path.name),
        "is_synthetic": True,
        "test_rows": len(y_true),
        "rule_based_metrics": _m(rule_preds),
        "ml_model_metrics": _m(ml_preds),
    }
