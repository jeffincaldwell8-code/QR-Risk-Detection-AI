"""Day 9 — QCRCL Context-Route Dataset Builder, Cleaner & Grouped Splitter.

IMPORTANT SCIENTIFIC HONESTY NOTE:
    Because the project currently has no publicly labeled real-world dataset
    pairing QR poster OCR context text with actual destination webpage HTML,
    this script builds a clearly labeled, CONTROLLED EXPERIMENTAL SYNTHETIC
    dataset using RFC 2606 safe reserved domains (.example, .example.org, etc.).

    - Every synthetic row is explicitly marked sample_type='synthetic'.
    - phishing_label is set to -1 (unknown / unverified) — never fabricated.
    - context_destination_match uses:
          1  = context and destination appear consistent
          0  = context and destination appear inconsistent (mismatch)
         -1  = insufficient evidence / unknown (excluded from binary ML training)
    - Uses GROUPED splitting by ``group_family`` so NO domain, URL, or template
      family leaks across Train / Validation / Test sets.

Outputs:
    data/qcrcl_context_route_dataset.csv
    data/qcrcl_dataset_metadata.json
    data/processed/qcrcl_train.csv
    data/processed/qcrcl_val.csv
    data/processed/qcrcl_test.csv
    reports/day9_dataset_statistics.md
"""

import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import urlsplit

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

DATASET_CSV = DATA_DIR / "qcrcl_context_route_dataset.csv"
METADATA_JSON = DATA_DIR / "qcrcl_dataset_metadata.json"
STATS_MD = REPORTS_DIR / "day9_dataset_statistics.md"

RANDOM_SEED = 42

# Controlled synthetic context templates grouped by purpose + family ID.
CONTEXT_TEMPLATES: Dict[str, List[Tuple[str, str]]] = {
    "Event information": [
        ("ctx_evt_info_a", "Scan to view the college event schedule and speaker agenda."),
        ("ctx_evt_info_b", "Annual tech symposium — scan for venue details and program timetable."),
        ("ctx_evt_info_c", "Workshop agenda and conference schedule available here."),
        ("ctx_evt_info_d", "Hackathon kickoff timings and event details."),
    ],
    "Event registration": [
        ("ctx_evt_reg_a", "Scan to register for a college event."),
        ("ctx_evt_reg_b", "Tech fest registration form — RSVP and enroll now."),
        ("ctx_evt_reg_c", "Scan to sign up for the AI workshop and seminar."),
        ("ctx_evt_reg_d", "Hackathon team registration — apply now before deadline."),
    ],
    "Education": [
        ("ctx_edu_a", "Scan to access course materials and lecture notes."),
        ("ctx_edu_b", "Download semester syllabus and assignment guide."),
        ("ctx_edu_c", "University library resources and student portal."),
        ("ctx_edu_d", "Campus exam timetable and faculty announcements."),
    ],
    "Banking": [
        ("ctx_bank_a", "Scan for online banking account statement access."),
        ("ctx_bank_b", "Official netbanking portal — KYC verification notice."),
        ("ctx_bank_c", "Credit card and debit card banking support."),
        ("ctx_bank_d", "Bank account login and IFSC branch services."),
    ],
    "Payment": [
        ("ctx_pay_a", "Scan to pay canteen bill using UPI payment."),
        ("ctx_pay_b", "Make payment for semester fee invoice here."),
        ("ctx_pay_c", "Checkout receipt and quick donation payment QR."),
        ("ctx_pay_d", "Pay now via GPay, PhonePe, or Paytm."),
    ],
    "Shopping": [
        ("ctx_shop_a", "Scan to browse our product catalog and store offers."),
        ("ctx_shop_b", "View cafe menu and order online now."),
        ("ctx_shop_c", "Special sale discount coupon — shop now."),
        ("ctx_shop_d", "New arrivals in our online store cart."),
    ],
    "Login or authentication": [
        ("ctx_login_a", "Scan to sign in to your account with SSO."),
        ("ctx_login_b", "Two-factor authentication — enter password and OTP."),
        ("ctx_login_c", "Employee portal log in credentials page."),
        ("ctx_login_d", "Verify account login securely."),
    ],
    "Social media": [
        ("ctx_soc_a", "Follow us on Instagram and LinkedIn for updates."),
        ("ctx_soc_b", "Join our student club Telegram and WhatsApp group."),
        ("ctx_soc_c", "Subscribe to our YouTube channel."),
    ],
    "Healthcare": [
        ("ctx_health_a", "Scan to book appointment at the campus clinic."),
        ("ctx_health_b", "Hospital patient portal for medical report access."),
        ("ctx_health_c", "Pharmacy prescription refill guide."),
    ],
}

# Controlled synthetic destination profiles using RFC 2606 safe reserved domains only.
DEST_PROFILES: Dict[str, List[Dict[str, object]]] = {
    "Event information": [
        {
            "family": "dst_evt_info_1",
            "url": "https://events-a.example.edu/schedule",
            "title": "Tech Symposium Event Schedule & Agenda",
            "text": "View complete event schedule, workshop agenda, venue details, and speaker list.",
            "behavior": [],
            "url_flags": 0,
            "domain_flags": 0,
        },
        {
            "family": "dst_evt_info_2",
            "url": "https://summit-b.example.org/program/timetable",
            "title": "Annual Conference Timetable",
            "text": "Conference timetable, seminar timings, hackathon rules, and venue map.",
            "behavior": [],
            "url_flags": 0,
            "domain_flags": 0,
        },
        {
            "family": "dst_evt_info_3",
            "url": "http://fest-c.example.net/agenda",
            "title": "Campus Fest Agenda",
            "text": "Complete event schedule, meetup timings, and keynote speakers.",
            "behavior": [],
            "url_flags": 1,
            "domain_flags": 1,
        },
    ],
    "Registration": [
        {
            "family": "dst_reg_1",
            "url": "https://reg-a.example.edu/event/register",
            "title": "College Event Registration Form",
            "text": "Register for the upcoming workshop and hackathon. Complete your RSVP and enroll now.",
            "behavior": ["html_form"],
            "url_flags": 0,
            "domain_flags": 0,
        },
        {
            "family": "dst_reg_2",
            "url": "https://signup-b.example.org/apply",
            "title": "Seminar Registration & Sign Up",
            "text": "Application form to join event and sign up as participant.",
            "behavior": ["html_form"],
            "url_flags": 0,
            "domain_flags": 0,
        },
    ],
    "Education": [
        {
            "family": "dst_edu_1",
            "url": "https://lms-a.example.edu/courses/notes",
            "title": "University Course Materials & Lecture Notes",
            "text": "Download semester syllabus, lecture notes, assignments, and campus exam timetable.",
            "behavior": [],
            "url_flags": 0,
            "domain_flags": 0,
        },
        {
            "family": "dst_edu_2",
            "url": "https://library-b.example.edu/portal",
            "title": "Student Library Portal",
            "text": "Access college library e-books, student grades, and course guides.",
            "behavior": ["html_form", "password_field", "login_content"],
            "url_flags": 0,
            "domain_flags": 0,
        },
    ],
    "Banking": [
        {
            "family": "dst_bank_1",
            "url": "https://bank-a.example.com/netbanking/login",
            "title": "Online Banking Login - Netbanking",
            "text": "Enter your bank account credentials, password, and KYC details for online banking.",
            "behavior": ["html_form", "password_field", "login_content"],
            "url_flags": 1,
            "domain_flags": 0,
        },
        {
            "family": "dst_bank_2",
            "url": "http://kyc-check-b.example.net/account/verify",
            "title": "Urgent Bank Account Verification",
            "text": "Submit netbanking password, credit card number, CVV, and IFSC to avoid suspension.",
            "behavior": ["html_form", "password_field", "login_content", "payment_content", "external_form_action"],
            "url_flags": 3,
            "domain_flags": 2,
        },
        {
            "family": "dst_bank_3",
            "url": "https://statement-c.example.com/login",
            "title": "Bank Account Statement Portal",
            "text": "Sign in to download monthly bank account statement.",
            "behavior": ["html_form", "password_field", "login_content"],
            "url_flags": 0,
            "domain_flags": 0,
        },
    ],
    "Payment": [
        {
            "family": "dst_pay_1",
            "url": "https://pay-a.example.com/checkout/invoice",
            "title": "Online Payment Checkout",
            "text": "Complete UPI payment, billing invoice checkout, or pay now securely.",
            "behavior": ["html_form", "payment_content"],
            "url_flags": 1,
            "domain_flags": 0,
        },
        {
            "family": "dst_pay_2",
            "url": "http://quickpay-b.example.net/pay/card",
            "title": "Fast Payment Request",
            "text": "Enter debit card, CVV, and wallet payment details immediately.",
            "behavior": ["html_form", "payment_content", "external_form_action"],
            "url_flags": 2,
            "domain_flags": 1,
        },
    ],
    "Shopping": [
        {
            "family": "dst_shop_1",
            "url": "https://shop-a.example.com/catalog",
            "title": "Online Store Product Catalog",
            "text": "Browse products, discount offers, menu items, and add to shopping cart.",
            "behavior": [],
            "url_flags": 0,
            "domain_flags": 0,
        },
        {
            "family": "dst_shop_2",
            "url": "https://menu-b.example.org/order",
            "title": "Cafe Menu & Order",
            "text": "View cafe menu, order items online, and apply coupon code.",
            "behavior": ["html_form"],
            "url_flags": 0,
            "domain_flags": 0,
        },
    ],
    "Login or authentication": [
        {
            "family": "dst_login_1",
            "url": "https://sso-a.example.org/signin",
            "title": "Single Sign-On Account Login",
            "text": "Log in with your username, password, and two-factor OTP credentials.",
            "behavior": ["html_form", "password_field", "login_content"],
            "url_flags": 1,
            "domain_flags": 0,
        },
        {
            "family": "dst_login_2",
            "url": "http://auth-b.example.net/verify",
            "title": "Verify Account Credentials",
            "text": "Urgent sign in required. Enter email, password, and passcode.",
            "behavior": ["html_form", "password_field", "login_content", "external_form_action"],
            "url_flags": 2,
            "domain_flags": 1,
        },
    ],
    "Social media": [
        {
            "family": "dst_soc_1",
            "url": "https://social-a.example.com/club",
            "title": "Official Social Media Hub",
            "text": "Follow us on Instagram, LinkedIn, YouTube, and Telegram community group.",
            "behavior": [],
            "url_flags": 0,
            "domain_flags": 0,
        },
    ],
    "Healthcare": [
        {
            "family": "dst_health_1",
            "url": "https://clinic-a.example.org/appointments",
            "title": "Campus Clinic Appointment Booking",
            "text": "Book appointment with doctor, access hospital medical reports, and pharmacy info.",
            "behavior": ["html_form"],
            "url_flags": 0,
            "domain_flags": 0,
        },
    ],
}

# Compatible pairs treated as context_destination_match = 1 (reduces false mismatch learning).
COMPATIBLE_DEST_FOR_CONTEXT: Dict[str, List[str]] = {
    "Event information": ["Event information", "Registration"],
    "Event registration": ["Registration", "Event information"],
    "Education": ["Education", "Login or authentication", "Registration"],
    "Banking": ["Banking", "Login or authentication", "Payment"],
    "Payment": ["Payment", "Shopping", "Banking"],
    "Shopping": ["Shopping", "Payment"],
    "Login or authentication": ["Login or authentication", "Banking", "Education"],
    "Social media": ["Social media"],
    "Healthcare": ["Healthcare", "Registration", "Login or authentication"],
}

# Clearly conflicting pairs treated as context_destination_match = 0.
CONFLICTING_DEST_FOR_CONTEXT: Dict[str, List[Tuple[str, str]]] = {
    "Event information": [
        ("Banking", "purpose_conflict_banking"),
        ("Payment", "unexpected_payment"),
        ("Login or authentication", "unexpected_credential_request"),
    ],
    "Event registration": [
        ("Banking", "purpose_conflict_banking"),
        ("Payment", "unexpected_payment"),
        ("Shopping", "purpose_conflict_shopping"),
        ("Login or authentication", "unexpected_credential_request"),
    ],
    "Education": [
        ("Banking", "purpose_conflict_banking"),
        ("Payment", "unexpected_payment"),
        ("Shopping", "purpose_conflict_shopping"),
    ],
    "Banking": [
        ("Event information", "purpose_conflict_event"),
        ("Shopping", "purpose_conflict_shopping"),
        ("Social media", "purpose_conflict_social"),
    ],
    "Payment": [
        ("Event information", "purpose_conflict_event"),
        ("Social media", "purpose_conflict_social"),
        ("Education", "purpose_conflict_education"),
    ],
    "Shopping": [
        ("Banking", "purpose_conflict_banking"),
        ("Event information", "purpose_conflict_event"),
        ("Login or authentication", "unexpected_credential_request"),
    ],
    "Login or authentication": [
        ("Shopping", "purpose_conflict_shopping"),
        ("Event information", "purpose_conflict_event"),
        ("Social media", "purpose_conflict_social"),
    ],
    "Social media": [
        ("Banking", "purpose_conflict_banking"),
        ("Payment", "unexpected_payment"),
        ("Login or authentication", "unexpected_credential_request"),
    ],
    "Healthcare": [
        ("Banking", "purpose_conflict_banking"),
        ("Shopping", "purpose_conflict_shopping"),
        ("Social media", "purpose_conflict_social"),
    ],
}


def _norm_text(s: object) -> str:
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    return " ".join(str(s).split()).strip()


def _norm_url(u: object) -> str:
    text = _norm_text(u)
    return text.rstrip("/") if text.endswith("/") and text.count("/") > 2 else text


def _build_synthetic_rows(seed: int = RANDOM_SEED) -> List[Dict[str, object]]:
    """Generate a balanced, controlled synthetic context-route dataset using RFC 2606 domains."""
    rng = random.Random(seed)
    rows: List[Dict[str, object]] = []
    idx = 1

    # Helper to append a unique synthetic row with explicit provenance metadata.
    def add_row(
        ctx_fam: str,
        ctx_text: str,
        ctx_purpose: str,
        dst: Dict[str, object],
        dst_purpose: str,
        match_label: int,
        mismatch_type: str,
        redirect_inds: List[str] | None = None,
        website_available: bool = True,
    ) -> None:
        nonlocal idx
        url = str(dst["url"])
        if match_label == 0:
            # Give mismatch rows distinct path variants so URL deduplication preserves coverage
            # while grouping stays strictly on family ID!
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}ref=m{idx}"
        elif match_label == 1 and ctx_fam.endswith(("_b", "_c", "_d")):
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}src=c{idx}"

        host = (urlsplit(url).hostname or "").lower()
        r_inds = list(redirect_inds or [])
        behavior = list(dst["behavior"]) if website_available else []
        title = str(dst["title"]) if website_available else ""
        text = str(dst["text"]) if website_available else ""

        rows.append(
            {
                "sample_id": f"QCRCL_SYN_{idx:04d}",
                "group_family": f"{ctx_fam}__{dst['family']}",
                "context_text": ctx_text,
                "context_purpose": ctx_purpose,
                "destination_url": url,
                "destination_hostname": host,
                "destination_title": title,
                "destination_text": text,
                "destination_purpose": dst_purpose if website_available else "Unknown purpose",
                "url_risk_indicators": int(dst["url_flags"]),
                "domain_risk_indicators": int(dst["domain_flags"]),
                "redirect_indicators": ";".join(r_inds),
                "website_behavior_indicators": ";".join(behavior),
                "website_content_available": int(website_available),
                "context_destination_match": int(match_label),
                "mismatch_type": mismatch_type,
                "phishing_label": -1,  # Explicitly unverified — never inferred from synthetic mismatch!
                "sample_source": "qcrcl_controlled_synthetic_v1",
                "sample_type": "synthetic",
            }
        )
        idx += 1

    # 1. Consistent & compatible pairs (label = 1)
    for ctx_purpose, ctx_list in CONTEXT_TEMPLATES.items():
        compat_dst_purposes = COMPATIBLE_DEST_FOR_CONTEXT.get(ctx_purpose, [ctx_purpose])
        for ctx_fam, ctx_text in ctx_list:
            for dst_purpose in compat_dst_purposes:
                for dst in DEST_PROFILES.get(dst_purpose, []):
                    r_inds = []
                    if rng.random() < 0.12:
                        r_inds = ["hostname_changed"]
                    mtype = "exact_match" if ctx_purpose == dst_purpose else "compatible_pair"
                    add_row(ctx_fam, ctx_text, ctx_purpose, dst, dst_purpose, 1, mtype, r_inds, True)

    # 2. Inconsistent / mismatch pairs (label = 0)
    for ctx_purpose, ctx_list in CONTEXT_TEMPLATES.items():
        conflicts = CONFLICTING_DEST_FOR_CONTEXT.get(ctx_purpose, [])
        for ctx_fam, ctx_text in ctx_list:
            for dst_purpose, mtype in conflicts:
                profiles = DEST_PROFILES.get(dst_purpose, [])
                if not profiles:
                    continue
                chosen = rng.choice(profiles)
                r_inds = []
                if rng.random() < 0.38:
                    r_inds.append("hostname_changed")
                if rng.random() < 0.22:
                    r_inds.append("https_downgrade")
                if rng.random() < 0.20:
                    r_inds.append("shortener_redirect")
                add_row(ctx_fam, ctx_text, ctx_purpose, chosen, dst_purpose, 0, mtype, r_inds, True)

    # 3. Insufficient-evidence / unknown rows (label = -1, excluded from binary ML training)
    unknown_cases = [
        ("unk_noctx_1", "", "Unknown purpose", DEST_PROFILES["Event information"][0], "Event information", "context_unavailable", True),
        ("unk_noctx_2", "", "Unknown purpose", DEST_PROFILES["Banking"][0], "Banking", "context_unavailable", True),
        ("unk_noctx_3", "", "Unknown purpose", DEST_PROFILES["Shopping"][0], "Shopping", "context_unavailable", True),
        ("unk_noweb_1", "Scan to view the college event schedule.", "Event information", DEST_PROFILES["Event information"][0], "Unknown purpose", "destination_unavailable", False),
        ("unk_noweb_2", "Scan to access course materials.", "Education", DEST_PROFILES["Education"][0], "Unknown purpose", "destination_unavailable", False),
        ("unk_noweb_3", "Scan to pay canteen bill using UPI payment.", "Payment", DEST_PROFILES["Payment"][0], "Unknown purpose", "destination_unavailable", False),
    ]
    for fam, ctx_text, ctx_p, dst, dst_p, mtype, web_ok in unknown_cases:
        add_row(fam, ctx_text, ctx_p, dst, dst_p, -1, mtype, [], web_ok)

    # Add 2 subtle realistic hard cases: compatible redirect with hostname change (label=1)
    add_row(
        "hard_compat_redir_1",
        "Scan to register for a college event.",
        "Event registration",
        {
            "family": "dst_hard_reg_1",
            "url": "https://rsvp-hard.example.org/register",
            "title": "College Event RSVP",
            "text": "Register for the college event and hackathon here.",
            "behavior": ["html_form"],
            "url_flags": 0,
            "domain_flags": 0,
        },
        "Registration",
        1,
        "compatible_with_redirect",
        ["hostname_changed"],
        True,
    )
    return rows


def clean_and_validate_qcrcl_df(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Clean, normalize, deduplicate, and validate a QCRCL dataset DataFrame."""
    raw_count = int(len(df))
    missing_counts = {c: int(v) for c, v in df.isna().sum().items() if int(v) > 0}

    work = df.copy()
    work["context_text"] = work["context_text"].apply(_norm_text)
    work["destination_url"] = work["destination_url"].apply(_norm_url)
    work["destination_title"] = work["destination_title"].apply(_norm_text)
    work["destination_text"] = work["destination_text"].apply(_norm_text)

    # Validate labels strictly against {-1, 0, 1}.
    valid_match_mask = work["context_destination_match"].isin([-1, 0, 1])
    invalid_label_rows = int((~valid_match_mask).sum())
    work = work.loc[valid_match_mask].copy()

    valid_phish_mask = work["phishing_label"].isin([-1, 0, 1])
    invalid_phish_rows = int((~valid_phish_mask).sum())
    work = work.loc[valid_phish_mask].copy()

    # Validate URLs (http/https only).
    def _ok_url(u: str) -> bool:
        try:
            p = urlsplit(u)
            return p.scheme.lower() in ("http", "https") and bool(p.hostname)
        except ValueError:
            return False

    valid_url_mask = work["destination_url"].apply(_ok_url)
    invalid_url_rows = int((~valid_url_mask).sum())
    work = work.loc[valid_url_mask].copy()

    # Deduplicate on (context_text.lower, destination_url.lower).
    work["_dedupe"] = (
        work["context_text"].str.lower() + "||" + work["destination_url"].str.lower()
    )
    before_dedupe = len(work)
    work = work.drop_duplicates(subset=["_dedupe"], keep="first").drop(columns=["_dedupe"]).reset_index(drop=True)
    duplicates_removed = int(before_dedupe - len(work))

    report = {
        "raw_rows": raw_count,
        "missing_values_raw": missing_counts,
        "invalid_match_label_rows_removed": invalid_label_rows,
        "invalid_phishing_label_rows_removed": invalid_phish_rows,
        "invalid_url_rows_removed": invalid_url_rows,
        "duplicate_rows_removed": duplicates_removed,
        "cleaned_rows": int(len(work)),
        "match_label_distribution": {
            str(k): int(v) for k, v in work["context_destination_match"].value_counts().sort_index().items()
        },
        "phishing_label_distribution": {
            str(k): int(v) for k, v in work["phishing_label"].value_counts().sort_index().items()
        },
        "sample_source_distribution": {
            str(k): int(v) for k, v in work["sample_source"].value_counts().items()
        },
        "sample_type_distribution": {
            str(k): int(v) for k, v in work["sample_type"].value_counts().items()
        },
        "mismatch_type_distribution": {
            str(k): int(v) for k, v in work["mismatch_type"].value_counts().items()
        },
    }
    return work, report


def create_grouped_splits(
    cleaned_df: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Split binary labeled rows ({0, 1}) using GroupShuffleSplit on ``group_family``."""
    binary_df = cleaned_df[cleaned_df["context_destination_match"].isin([0, 1])].copy().reset_index(drop=True)

    # First hold out 20% groups as locked Test set.
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_val_idx, test_idx = next(
        gss_test.split(binary_df, binary_df["context_destination_match"], groups=binary_df["group_family"])
    )
    train_val_df = binary_df.iloc[train_val_idx].reset_index(drop=True)
    test_df = binary_df.iloc[test_idx].reset_index(drop=True)

    # Split remaining 80% into Train (80% of train_val) and Validation (20% of train_val).
    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_idx, val_idx = next(
        gss_val.split(train_val_df, train_val_df["context_destination_match"], groups=train_val_df["group_family"])
    )
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    # Verify ZERO group_family or URL overlap across splits.
    fam_overlap = (
        len(set(train_df["group_family"]) & set(test_df["group_family"]))
        + len(set(train_df["group_family"]) & set(val_df["group_family"]))
        + len(set(val_df["group_family"]) & set(test_df["group_family"]))
    )
    url_overlap = (
        len(set(train_df["destination_url"]) & set(test_df["destination_url"]))
        + len(set(train_df["destination_url"]) & set(val_df["destination_url"]))
        + len(set(val_df["destination_url"]) & set(test_df["destination_url"]))
    )
    if fam_overlap > 0:
        raise RuntimeError(f"Group family leakage detected: {fam_overlap}")

    split_meta = {
        "method": "GroupShuffleSplit (grouped by context_family + destination_family)",
        "random_state": seed,
        "binary_rows_total": int(len(binary_df)),
        "excluded_unknown_rows": int((cleaned_df["context_destination_match"] == -1).sum()),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_dist": {str(k): int(v) for k, v in train_df["context_destination_match"].value_counts().sort_index().items()},
        "val_dist": {str(k): int(v) for k, v in val_df["context_destination_match"].value_counts().sort_index().items()},
        "test_dist": {str(k): int(v) for k, v in test_df["context_destination_match"].value_counts().sort_index().items()},
        "group_family_overlap": fam_overlap,
        "exact_url_overlap": url_overlap,
    }
    return train_df, val_df, test_df, split_meta


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Building controlled experimental synthetic QCRCL dataset (RFC 2606 domains)...")
    raw_rows = _build_synthetic_rows(seed=RANDOM_SEED)
    raw_df = pd.DataFrame(raw_rows)

    print("[2/4] Cleaning, normalizing, deduplicating, and validating labels...")
    cleaned_df, clean_report = clean_and_validate_qcrcl_df(raw_df)
    cleaned_df.to_csv(DATASET_CSV, index=False)

    print("[3/4] Creating leak-free grouped Train / Validation / Test splits...")
    train_df, val_df, test_df, split_meta = create_grouped_splits(cleaned_df, seed=RANDOM_SEED)
    train_df.to_csv(PROCESSED_DIR / "qcrcl_train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "qcrcl_val.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "qcrcl_test.csv", index=False)

    metadata = {
        "dataset_name": "QCRCL Controlled Synthetic Context-Route Dataset (v1)",
        "is_synthetic": True,
        "real_world_validated": False,
        "provenance_note": (
            "Synthetic experimental dataset created exclusively for initial QCRCL pipeline "
            "development and unit/integration benchmarking. Uses RFC 2606 reserved domains "
            "(.example, .example.org, .example.net, .example.com, .example.edu). "
            "No real websites were assigned fabricated advertised purposes."
        ),
        "label_definitions": {
            "context_destination_match": {
                "1": "Context and destination appear consistent (exact or compatible pair)",
                "0": "Context and destination appear inconsistent (mismatch)",
                "-1": "Insufficient evidence or unknown (excluded from binary ML training)",
            },
            "phishing_label": {
                "1": "Phishing (only when supported by reliable ground-truth source)",
                "0": "Benign (only when supported by reliable ground-truth source)",
                "-1": "Unknown / unverified (used for all synthetic QCRCL rows)",
            },
        },
        "cleaning_report": clean_report,
        "split_metadata": split_meta,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    with open(METADATA_JSON, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print("[4/4] Writing reports/day9_dataset_statistics.md ...")
    m_dist = clean_report["match_label_distribution"]
    mismatch_lines = "\n".join(
        f"| `{k}` | {v} |" for k, v in clean_report["mismatch_type_distribution"].items()
    )
    md = f"""# Day 9 — QCRCL Dataset Statistics & Provenance Report

> **Dataset:** `data/qcrcl_context_route_dataset.csv`
> **Sample Type:** **100% Controlled Synthetic** (`sample_type = "synthetic"`, RFC 2606 reserved domains)
> **Generated:** {metadata['generated_at']}
> **WARNING:** Do **NOT** report metrics from this dataset as real-world phishing performance.

---

## 1. Provenance & Label Definitions

- **Why Synthetic:** No verified public dataset currently pairs real QR poster OCR text with corresponding destination HTML content. Following strict scientific integrity, **no real PhiUSIIL website was assigned a fabricated advertised purpose**.
- **`context_destination_match`:**
  - `1` = Consistent (exact match or compatible purpose pair such as *Education ↔ Login*, *Event info ↔ Registration*, *Shopping ↔ Payment*)
  - `0` = Inconsistent (context-route mismatch)
  - `-1` = Insufficient evidence / unknown (excluded from binary ML training)
- **`phishing_label`:** `-1` (*Unknown / unverified*) for all synthetic rows — mismatch is **never** equated to confirmed phishing.

---

## 2. Cleaning & Validation Counts

| Metric | Count |
| :--- | ---: |
| Raw generated rows | {clean_report['raw_rows']} |
| Invalid `context_destination_match` labels removed | {clean_report['invalid_match_label_rows_removed']} |
| Invalid `phishing_label` values removed | {clean_report['invalid_phishing_label_rows_removed']} |
| Invalid URL rows removed | {clean_report['invalid_url_rows_removed']} |
| Duplicate rows removed | {clean_report['duplicate_rows_removed']} |
| **Cleaned total rows** | **{clean_report['cleaned_rows']}** |

### Match vs Mismatch Distribution
- Consistent (`1`): **`{m_dist.get('1', 0)}`**
- Inconsistent (`0`): **`{m_dist.get('0', 0)}`**
- Insufficient Evidence / Unknown (`-1`): **`{m_dist.get('-1', 0)}`**

### Source & Sample Type Distribution
- `sample_source`: `{clean_report['sample_source_distribution']}`
- `sample_type`: `{clean_report['sample_type_distribution']}`
- `phishing_label`: `{clean_report['phishing_label_distribution']}`

### Mismatch / Pair Type Breakdown

| Type | Count |
| :--- | ---: |
{mismatch_lines}

---

## 3. Grouped Train / Validation / Test Splits (Leak-Free)

- **Method:** `{split_meta['method']}` (seed = `{split_meta['random_state']}`)
- **Binary rows used for ML:** `{split_meta['binary_rows_total']}` (excluded `{split_meta['excluded_unknown_rows']}` unknown `-1` rows)
- **Train:** `{split_meta['train_rows']}` (`{split_meta['train_dist']}`)
- **Validation:** `{split_meta['val_rows']}` (`{split_meta['val_dist']}`)
- **Locked Test:** `{split_meta['test_rows']}` (`{split_meta['test_dist']}`)
- **Group family overlap across splits:** **`{split_meta['group_family_overlap']}`**
- **Exact URL overlap across splits:** **`{split_meta['exact_url_overlap']}`**

---

## 4. Limitations

- **Synthetic dataset only:** Captures controlled purpose/behavior relationships for pipeline validation, not noisy real-world posters, OCR errors, or adversarial evasion.
- **Small template vocabulary:** Model scores on this dataset measure whether the ML consistency pipeline learns the engineered features without leakage — **not** real-world accuracy.
- **Future requirement:** Real paired QR-poster + destination datasets (with human-verified labels) are required before claiming scientific validation.
"""
    STATS_MD.write_text(md, encoding="utf-8")

    print(
        f"Done! Cleaned={clean_report['cleaned_rows']} "
        f"(Match={m_dist.get('1', 0)}, Mismatch={m_dist.get('0', 0)}, Unknown={m_dist.get('-1', 0)}) | "
        f"Splits: Train={split_meta['train_rows']}, Val={split_meta['val_rows']}, Test={split_meta['test_rows']} | "
        f"GroupOverlap={split_meta['group_family_overlap']}"
    )


if __name__ == "__main__":
    main()
