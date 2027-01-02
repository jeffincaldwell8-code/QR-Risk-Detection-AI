"""QR Code Decoder Module (Day 1 Foundation).

Decodes QR codes from local image files using OpenCV's built-in QRCodeDetector.
If ``pyzbar`` (and its native libzbar binary) happens to be installed, it is
used only as an optional fallback when OpenCV cannot read a difficult image.

Security note:
    This module only extracts the raw text stored inside a QR image.
    It never opens, executes, or connects to any decoded URL.
"""

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Decompression-bomb defenses (Day 11 security hardening).
MAX_IMAGE_PIXELS = 25_000_000  # 25 megapixels max
MAX_IMAGE_DIMENSION = 8_000    # 8000 px max width or height
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

# Optional pyzbar fallback (disabled gracefully if not installed or DLL missing).
try:
    from pyzbar.pyzbar import decode as pyzbar_decode  # type: ignore

    PYZBAR_AVAILABLE = True
except (ImportError, OSError):
    pyzbar_decode = None
    PYZBAR_AVAILABLE = False


def _load_image_as_bgr(image_path: Path) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Load an image via Pillow and convert it into an OpenCV BGR array.

    Using Pillow instead of ``cv2.imread`` avoids Windows Unicode path issues
    (such as OneDrive folders) and properly respects EXIF orientation tags.

    Args:
        image_path: Path to the uploaded image file.

    Returns:
        Tuple of (bgr_numpy_array, (width, height)).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(image_path) as pil_img:
            width, height = pil_img.size
            if (
                width <= 0
                or height <= 0
                or width > MAX_IMAGE_DIMENSION
                or height > MAX_IMAGE_DIMENSION
                or (width * height) > MAX_IMAGE_PIXELS
            ):
                raise ValueError(
                    f"Image dimensions ({width}x{height}) exceed safe processing limits."
                )

            # Handle rotated smartphone photos correctly.
            pil_img = ImageOps.exif_transpose(pil_img)

            # For animated formats like GIF, use the first frame only.
            if getattr(pil_img, "is_animated", False):
                pil_img.seek(0)

            # Flatten transparency onto a white background so dark QR modules stay readable.
            if pil_img.mode in ("RGBA", "LA") or (
                pil_img.mode == "P" and "transparency" in pil_img.info
            ):
                rgba = pil_img.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                pil_img = Image.alpha_composite(background, rgba).convert("RGB")
            else:
                pil_img = pil_img.convert("RGB")

            width, height = pil_img.size
            rgb_array = np.array(pil_img)
            bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
            return bgr_array, (width, height)


def _add_white_border(image: np.ndarray, border_px: int = 24) -> np.ndarray:
    """Add a quiet zone border around a QR image to aid detection."""
    if len(image.shape) == 2:
        value = 255
    else:
        value = (255, 255, 255)
    return cv2.copyMakeBorder(
        image,
        border_px,
        border_px,
        border_px,
        border_px,
        cv2.BORDER_CONSTANT,
        value=value,
    )


def _try_opencv_decode(detector: cv2.QRCodeDetector, image: np.ndarray) -> List[str]:
    """Run both single- and multi-QR detection with OpenCV on one image variant."""
    found: List[str] = []

    try:
        # Single QR detection is often slightly more resilient on noisy images.
        text, _, _ = detector.detectAndDecode(image)
        if text and text.strip():
            found.append(text.strip())
    except cv2.error:
        pass

    try:
        ok, decoded_info, _, _ = detector.detectAndDecodeMulti(image)
        if ok and decoded_info:
            for item in decoded_info:
                if item and item.strip() and item.strip() not in found:
                    found.append(item.strip())
    except cv2.error:
        pass

    return found


def _try_pyzbar_decode(image: np.ndarray) -> List[str]:
    """Optional fallback decoder using pyzbar if available."""
    if not PYZBAR_AVAILABLE or pyzbar_decode is None:
        return []

    found: List[str] = []
    try:
        results = pyzbar_decode(image)
        for obj in results:
            if obj.type == "QRCODE":
                text = obj.data.decode("utf-8", errors="replace").strip()
                if text and text not in found:
                    found.append(text)
    except Exception:
        return []
    return found


def _build_image_variants(bgr_image: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    """Create progressively preprocessed versions of the image for robust decoding."""
    variants: List[Tuple[str, np.ndarray]] = []
    height, width = bgr_image.shape[:2]

    # 1. Original image
    variants.append(("original", bgr_image))

    # 2. Original with added quiet-zone white border
    variants.append(("bordered", _add_white_border(bgr_image)))

    # 3. Grayscale
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    variants.append(("grayscale", _add_white_border(gray)))

    # 4. Upscaled version for small/low-res QR images
    min_dim = min(width, height)
    if min_dim < 320 and min_dim > 0:
        scale = 2 if min_dim >= 160 else 3
        upscaled = cv2.resize(
            gray,
            (width * scale, height * scale),
            interpolation=cv2.INTER_CUBIC,
        )
        variants.append(("upscaled", _add_white_border(upscaled)))

    # 5. Otsu binary threshold for low-contrast or shaded captures
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("otsu_threshold", _add_white_border(otsu)))

    # 6. Adaptive threshold for uneven lighting
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10,
    )
    variants.append(("adaptive_threshold", _add_white_border(adaptive)))

    return variants


def decode_qr_image(file_path: str) -> Dict[str, object]:
    """Decode QR code content from an image file path.

    Args:
        file_path: Absolute or relative path to the image file on disk.

    Returns:
        Dictionary containing:
            - success (bool): True if at least one QR code was decoded.
            - decoded_text (Optional[str]): Primary decoded payload string.
            - all_results (List[str]): All unique decoded QR payloads found.
            - multiple_detected (bool): True if more than one QR payload was found.
            - decoder_used (Optional[str]): Decoder backend and pass name.
            - image_size (Optional[Dict[str, int]]): Image width and height in pixels.
            - error (Optional[str]): User-friendly error message if decoding failed.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        return {
            "success": False,
            "decoded_text": None,
            "all_results": [],
            "multiple_detected": False,
            "decoder_used": None,
            "image_size": None,
            "error": "The uploaded image file could not be found on the server.",
        }

    try:
        bgr_image, (width, height) = _load_image_as_bgr(path)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        return {
            "success": False,
            "decoded_text": None,
            "all_results": [],
            "multiple_detected": False,
            "decoder_used": None,
            "image_size": None,
            "error": "The uploaded image exceeds safe pixel limits and was rejected for safety.",
        }
    except (UnidentifiedImageError, OSError, ValueError):
        return {
            "success": False,
            "decoded_text": None,
            "all_results": [],
            "multiple_detected": False,
            "decoder_used": None,
            "image_size": None,
            "error": "The uploaded file is corrupted or is not a valid image.",
        }

    detector = cv2.QRCodeDetector()
    variants = _build_image_variants(bgr_image)

    # First pass: OpenCV QRCodeDetector across image variants.
    for variant_name, variant_img in variants:
        results = _try_opencv_decode(detector, variant_img)
        if results:
            return {
                "success": True,
                "decoded_text": results[0],
                "all_results": results,
                "multiple_detected": len(results) > 1,
                "decoder_used": f"OpenCV QRCodeDetector ({variant_name})",
                "image_size": {"width": width, "height": height},
                "error": None,
            }

    # Optional fallback: pyzbar if installed and functional.
    if PYZBAR_AVAILABLE:
        for variant_name, variant_img in variants[:3]:
            results = _try_pyzbar_decode(variant_img)
            if results:
                return {
                    "success": True,
                    "decoded_text": results[0],
                    "all_results": results,
                    "multiple_detected": len(results) > 1,
                    "decoder_used": f"pyzbar ({variant_name})",
                    "image_size": {"width": width, "height": height},
                    "error": None,
                }

    return {
        "success": False,
        "decoded_text": None,
        "all_results": [],
        "multiple_detected": False,
        "decoder_used": "OpenCV QRCodeDetector" + (" + pyzbar" if PYZBAR_AVAILABLE else ""),
        "image_size": {"width": width, "height": height},
        "error": (
            "No readable QR code was found in this image. Please upload a clearer, "
            "unblurred image with the entire QR code and white margin visible."
        ),
    }
