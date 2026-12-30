"""QR Context Extraction Module (Day 8 — QCRCL Foundation).

Attempts to extract surrounding textual context from the uploaded QR image
using optional Tesseract OCR (via ``pytesseract``). If the image contains only
a QR code, OCR fails, or Tesseract is not installed, the module degrades
gracefully without breaking QR decoding or inventing missing context.

Optionally accepts user-supplied ``manual_context`` (explicitly labeled as
``context_source="manual_input"``) so QCRCL consistency comparisons can be
evaluated even on systems without the native Tesseract binary installed.
"""

import os
import re
import shutil
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    import pytesseract  # type: ignore

    PYTESSERACT_IMPORTED = True
except ImportError:
    pytesseract = None
    PYTESSERACT_IMPORTED = False

# Standard Windows install locations checked when tesseract is not on PATH.
_WINDOWS_TESSERACT_PATHS = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)

# Keyword groups extracted strictly from actual context text.
PURPOSE_KEYWORD_GROUPS: Dict[str, Tuple[str, ...]] = {
    "event": ("event", "conference", "workshop", "seminar", "fest", "webinar", "schedule", "agenda", "symposium", "hackathon", "meetup"),
    "registration": ("register", "registration", "sign up", "signup", "enroll", "rsvp", "join now", "participate", "apply"),
    "education": ("college", "university", "campus", "course", "syllabus", "lecture", "notes", "material", "student", "faculty", "exam", "assignment", "portal", "library"),
    "banking": ("bank", "banking", "netbanking", "ifsc", "account statement", "credit card", "debit card", "kyc", "loan", "branch", "atm"),
    "payment": ("pay", "payment", "upi", "gpay", "phonepe", "paytm", "invoice", "bill", "checkout", "donation", "fee", "receipt", "scan to pay"),
    "shopping": ("shop", "store", "buy", "order", "discount", "offer", "sale", "product", "cart", "coupon", "menu", "catalog"),
    "login": ("login", "log in", "sign in", "signin", "password", "authenticate", "sso", "credentials", "verify account", "otp"),
    "social_media": ("instagram", "facebook", "linkedin", "twitter", "youtube", "whatsapp", "telegram", "follow us", "connect"),
    "healthcare": ("hospital", "clinic", "doctor", "appointment", "health", "medical", "pharmacy", "prescription", "patient"),
}

_URL_OR_DOMAIN_RE = re.compile(r"\b(?:https?://[^\s]+|(?:www\.)?[a-zA-Z0-9-]+\.[a-zA-Z]{2,}(?:/[^\s]*)?)\b")
_ORG_PHRASE_RE = re.compile(r"\b(?:[A-Z][a-zA-Z&.-]+\s+){1,3}(?:University|College|Institute|Bank|Hospital|Clinic|Fest|Summit|Department|Club|Store|Cafe)\b")


def _locate_tesseract_binary() -> Optional[str]:
    """Return path to native Tesseract executable if installed, else None."""
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in _WINDOWS_TESSERACT_PATHS:
        if os.path.isfile(candidate):
            return candidate
    return None


def is_ocr_available() -> Tuple[bool, Optional[str]]:
    """Check whether both pytesseract and the native Tesseract binary are usable."""
    if not PYTESSERACT_IMPORTED or pytesseract is None:
        return False, "pytesseract package is not installed."
    binary = _locate_tesseract_binary()
    if not binary:
        return False, "Tesseract OCR binary is not installed or not on PATH."
    pytesseract.pytesseract.tesseract_cmd = binary
    return True, binary


def _preprocess_for_ocr(image_path: Path) -> np.ndarray:
    """Prepare image in grayscale with mild contrast enhancement for OCR."""
    with Image.open(image_path) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        rgb = np.array(pil_img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Mild upscale for small flyers/posters.
    h, w = gray.shape[:2]
    if max(h, w) < 900 and max(h, w) > 0:
        scale = 1.5 if max(h, w) > 450 else 2.0
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def _default_ocr_runner(image_path: Path) -> Tuple[str, Optional[float]]:
    """Run Tesseract OCR via pytesseract and return (extracted_text, avg_confidence)."""
    processed = _preprocess_for_ocr(image_path)
    data = pytesseract.image_to_data(
        processed,
        output_type=pytesseract.Output.DICT,
        config="--oem 3 --psm 6",
    )
    words: List[str] = []
    confidences: List[float] = []
    texts = data.get("text") or []
    confs = data.get("conf") or []

    for word, conf in zip(texts, confs):
        cleaned = str(word or "").strip()
        try:
            c_val = float(conf)
        except (ValueError, TypeError):
            c_val = -1.0
        if cleaned and c_val >= 35.0:
            words.append(cleaned)
            confidences.append(c_val)

    text = " ".join(words).strip()
    avg_conf = round(sum(confidences) / len(confidences), 1) if confidences else None
    return text, avg_conf


def _extract_keywords_and_entities(text: str) -> Tuple[List[str], List[str], Dict[str, List[str]]]:
    """Extract purpose keywords, grouped matches, and basic entities from real text."""
    lower = text.lower()
    grouped: Dict[str, List[str]] = {}
    flat_keywords: List[str] = []

    for group, terms in PURPOSE_KEYWORD_GROUPS.items():
        hits: List[str] = []
        for term in terms:
            if re.search(rf"\b{re.escape(term)}\b", lower):
                hits.append(term)
                if term not in flat_keywords:
                    flat_keywords.append(term)
        if hits:
            grouped[group] = hits

    entities: List[str] = []
    for org_match in _ORG_PHRASE_RE.findall(text):
        cleaned = " ".join(org_match.split())
        if cleaned and cleaned not in entities:
            entities.append(cleaned)

    for url_match in _URL_OR_DOMAIN_RE.findall(text):
        cleaned = url_match.strip(".,;:()")
        if cleaned and cleaned not in entities:
            entities.append(cleaned)

    return flat_keywords, entities[:10], grouped


def _infer_context_type(text: str, source: str) -> str:
    if source == "manual_input":
        return "manual_text"
    if not text:
        return "qr_only"
    word_count = len(text.split())
    if word_count >= 5:
        return "poster_or_document"
    return "short_label"


def _empty_context_result(status: str, source: str = "none", error: Optional[str] = None) -> Dict[str, object]:
    return {
        "context_text": "",
        "purpose_keywords": [],
        "keyword_groups": {},
        "context_entities": [],
        "context_type": "unavailable" if source == "ocr_unavailable" else "qr_only",
        "context_source": source,
        "context_available": False,
        "ocr_confidence": None,
        "ocr_available": is_ocr_available()[0],
        "extraction_status": status,
        "error": error,
    }


def extract_qr_context(
    image_path: str | Path | None = None,
    manual_context: str | None = None,
    ocr_runner: Optional[Callable[[Path], Tuple[str, Optional[float]]]] = None,
) -> Dict[str, object]:
    """Extract surrounding context from a QR image (or clearly labeled manual input).

    Args:
        image_path: Path to uploaded QR image file.
        manual_context: Optional user-supplied poster/caption text (never fabricated).
        ocr_runner: Injectable OCR callable returning ``(text, avg_confidence)`` for testing.
    """
    manual_text = " ".join(str(manual_context or "").split()).strip()
    if manual_text:
        keywords, entities, grouped = _extract_keywords_and_entities(manual_text)
        return {
            "context_text": manual_text[:1000],
            "purpose_keywords": keywords,
            "keyword_groups": grouped,
            "context_entities": entities,
            "context_type": _infer_context_type(manual_text, "manual_input"),
            "context_source": "manual_input",
            "context_available": True,
            "ocr_confidence": None,
            "ocr_available": is_ocr_available()[0],
            "extraction_status": "Context supplied manually by user (not OCR-extracted).",
            "error": None,
        }

    if not image_path:
        return _empty_context_result(
            "Context extraction unavailable (no image provided).",
            source="none",
        )

    path = Path(image_path)
    if not path.exists() or not path.is_file():
        return _empty_context_result(
            "Context extraction unavailable (image file not found).",
            source="none",
            error="Uploaded image file could not be located for OCR.",
        )

    # Use injected OCR runner if supplied (unit tests), else require real Tesseract.
    if ocr_runner is None:
        available, info = is_ocr_available()
        if not available:
            return _empty_context_result(
                "OCR context extraction unavailable (Tesseract binary not installed). You can optionally provide poster text manually.",
                source="ocr_unavailable",
                error=info,
            )
        runner = _default_ocr_runner
    else:
        runner = ocr_runner

    try:
        raw_text, avg_conf = runner(path)
    except Exception as exc:
        return _empty_context_result(
            "OCR context extraction failed safely; normal QR decoding is unaffected.",
            source="ocr_error",
            error=f"OCR error: {type(exc).__name__}.",
        )

    # Clean noisy single-symbol artifacts.
    cleaned_text = " ".join(str(raw_text or "").split()).strip()
    alpha_chars = sum(ch.isalpha() for ch in cleaned_text)
    if not cleaned_text or alpha_chars < 3:
        return _empty_context_result(
            "No readable surrounding contextual text was detected in the image (QR-only image or low OCR readability).",
            source="ocr_empty",
        )

    keywords, entities, grouped = _extract_keywords_and_entities(cleaned_text)
    return {
        "context_text": cleaned_text[:1000],
        "purpose_keywords": keywords,
        "keyword_groups": grouped,
        "context_entities": entities,
        "context_type": _infer_context_type(cleaned_text, "ocr"),
        "context_source": "ocr",
        "context_available": True,
        "ocr_confidence": avg_conf,
        "ocr_available": True if ocr_runner is not None else is_ocr_available()[0],
        "extraction_status": "Surrounding context extracted via OCR.",
        "error": None,
    }
