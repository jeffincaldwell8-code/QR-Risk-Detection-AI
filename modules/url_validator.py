"""URL Validation and Content Classification Module (Day 1 Foundation).

Performs strictly offline syntax validation and component extraction on text
decoded from a QR code.

Security note:
    This module NEVER sends HTTP requests, performs DNS lookups, or opens URLs.
"""

import ipaddress
import re
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlsplit

# Schemes that can execute code or expose local resources rather than opening a web page.
DANGEROUS_SCHEMES = {"javascript", "data", "vbscript", "file", "blob", "about"}

# Common non-web QR payload prefixes.
EMAIL_SCHEMES = {"mailto"}
PHONE_SCHEMES = {"tel"}
SMS_SCHEMES = {"sms", "smsto", "mmsto"}

# Strict regex for standard DNS labels (RFC 1035 inspired).
HOSTNAME_LABEL_RE = re.compile(r"^(?!-)[A-Za-z0-9-]{1,63}(?<!-)$")
SCHEME_PREFIX_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*):")

# Short regex to detect domain-like text missing an explicit http(s) scheme.
BARE_DOMAIN_RE = re.compile(
    r"^(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,}(?:/.*)?$"
)


def _is_ip_address(hostname: str) -> bool:
    """Return True if hostname is a literal IPv4 or IPv6 address."""
    cleaned = hostname.strip("[]")
    try:
        ipaddress.ip_address(cleaned)
        return True
    except ValueError:
        return False


def _is_valid_hostname(hostname: str) -> bool:
    """Check whether a hostname is a valid IP address, localhost, or domain name."""
    if not hostname:
        return False

    lower = hostname.lower()
    if lower == "localhost":
        return True

    if _is_ip_address(hostname):
        return True

    # Remove trailing dot if present (FQDN format).
    if hostname.endswith("."):
        hostname = hostname[:-1]

    if len(hostname) > 253 or "." not in hostname:
        return False

    labels = hostname.split(".")
    if not all(HOSTNAME_LABEL_RE.match(label) for label in labels):
        return False

    tld = labels[-1]
    # TLD should be alphabetic (at least 2 chars) or punycode (xn--...).
    if not (tld.isalpha() and len(tld) >= 2) and not tld.lower().startswith("xn--"):
        return False

    return True


def _build_check(name: str, status: str, detail: str) -> Dict[str, str]:
    """Create a standardized validation check entry.

    Status values: 'pass', 'warn', 'fail', 'info'.
    """
    return {"name": name, "status": status, "detail": detail}


def _parse_wifi_payload(text: str) -> Dict[str, Optional[str]]:
    """Extract basic fields from a standard WIFI: QR payload."""
    body = text[5:]
    fields: Dict[str, Optional[str]] = {"ssid": None, "encryption": None, "hidden": None}
    for part in body.split(";"):
        if part.startswith("S:"):
            fields["ssid"] = part[2:] or None
        elif part.startswith("T:"):
            fields["encryption"] = part[2:] or "nopass"
        elif part.startswith("H:"):
            fields["hidden"] = part[2:] or None
    return fields


def _parse_upi_payload(text: str) -> Dict[str, Optional[str]]:
    """Extract key payment metadata from a UPI QR payload without processing payment."""
    parts = urlsplit(text)
    params = parse_qs(parts.query)
    return {
        "payee_vpa": params.get("pa", [None])[0],
        "payee_name": params.get("pn", [None])[0],
        "amount": params.get("am", [None])[0],
        "currency": params.get("cu", [None])[0],
    }


def validate_qr_content(raw_text: str) -> Dict[str, object]:
    """Validate and classify decoded QR payload text.

    Args:
        raw_text: Decoded string extracted from a QR code image.

    Returns:
        Dictionary summarizing content type, URL syntax validity, parsed
        components, and individual validation check entries.
    """
    text = (raw_text or "").strip()
    checks: List[Dict[str, str]] = []
    warnings: List[str] = []

    if not text:
        return {
            "raw_content": "",
            "content_type": "empty",
            "content_type_label": "Empty Payload",
            "is_valid_url": False,
            "is_http_https": False,
            "normalized_url": None,
            "components": {},
            "extra_metadata": {},
            "checks": [_build_check("Payload Content", "fail", "Decoded QR payload is empty.")],
            "warnings": ["The QR code decoded to an empty string."],
            "summary": "No usable content was found inside the QR code.",
        }

    # Check for control characters or embedded newlines.
    has_control_chars = any(ord(ch) < 32 or ord(ch) == 127 for ch in text)
    if has_control_chars:
        warnings.append("Payload contains hidden control or newline characters.")

    # Check for WIFI configuration QR codes.
    if text.upper().startswith("WIFI:"):
        wifi_info = _parse_wifi_payload(text)
        checks.append(_build_check("Content Format", "info", "Detected Wi-Fi network configuration QR."))
        if wifi_info.get("encryption") and wifi_info["encryption"].lower() == "nopass":
            checks.append(_build_check("Wi-Fi Security", "warn", "Network specifies no password encryption."))
            warnings.append("Connecting to an open Wi-Fi network may expose traffic.")
        return {
            "raw_content": text,
            "content_type": "wifi",
            "content_type_label": "Wi-Fi Configuration",
            "is_valid_url": False,
            "is_http_https": False,
            "normalized_url": None,
            "components": {},
            "extra_metadata": wifi_info,
            "checks": checks,
            "warnings": warnings,
            "summary": "This QR code contains Wi-Fi connection settings rather than a web URL.",
        }

    # Check for UPI payment QR codes (common in India).
    if text.lower().startswith("upi://"):
        upi_info = _parse_upi_payload(text)
        checks.append(_build_check("Content Format", "info", "Detected UPI payment URI format."))
        if upi_info.get("payee_vpa"):
            checks.append(
                _build_check("Payee Address (VPA)", "pass", f"Payee identifier present: {upi_info['payee_vpa']}")
            )
        else:
            checks.append(_build_check("Payee Address (VPA)", "warn", "Missing payee VPA ('pa') parameter."))
            warnings.append("UPI URI is missing the payee address parameter.")
        warnings.append("Always verify the merchant name and amount before approving any payment.")
        return {
            "raw_content": text,
            "content_type": "upi",
            "content_type_label": "UPI Payment URI",
            "is_valid_url": False,
            "is_http_https": False,
            "normalized_url": None,
            "components": {},
            "extra_metadata": upi_info,
            "checks": checks,
            "warnings": warnings,
            "summary": "This QR code represents a UPI payment request. Do not pay without verifying the payee.",
        }

    # Detect explicit URI scheme if present.
    scheme_match = SCHEME_PREFIX_RE.match(text)
    explicit_scheme = scheme_match.group(1).lower() if scheme_match else None

    if explicit_scheme in DANGEROUS_SCHEMES:
        checks.append(
            _build_check(
                "URI Scheme Safety",
                "fail",
                f"Detected potentially unsafe or executable scheme: '{explicit_scheme}:'.",
            )
        )
        warnings.append(
            f"The '{explicit_scheme}:' scheme can execute scripts or access local data. Do not open it."
        )
        return {
            "raw_content": text,
            "content_type": "unsafe_scheme",
            "content_type_label": f"Unsafe Scheme ({explicit_scheme}:)",
            "is_valid_url": False,
            "is_http_https": False,
            "normalized_url": None,
            "components": {"scheme": explicit_scheme},
            "extra_metadata": {},
            "checks": checks,
            "warnings": warnings,
            "summary": f"Detected a potentially dangerous '{explicit_scheme}:' URI scheme.",
        }

    if explicit_scheme in EMAIL_SCHEMES:
        checks.append(_build_check("Content Format", "info", "Detected email link (mailto:)."))
        return {
            "raw_content": text,
            "content_type": "email",
            "content_type_label": "Email Link (mailto:)",
            "is_valid_url": False,
            "is_http_https": False,
            "normalized_url": None,
            "components": {"scheme": explicit_scheme},
            "extra_metadata": {},
            "checks": checks,
            "warnings": warnings,
            "summary": "This QR code contains an email address URI.",
        }

    if explicit_scheme in PHONE_SCHEMES:
        checks.append(_build_check("Content Format", "info", "Detected telephone link (tel:)."))
        return {
            "raw_content": text,
            "content_type": "phone",
            "content_type_label": "Telephone Link (tel:)",
            "is_valid_url": False,
            "is_http_https": False,
            "normalized_url": None,
            "components": {"scheme": explicit_scheme},
            "extra_metadata": {},
            "checks": checks,
            "warnings": warnings,
            "summary": "This QR code contains a phone number URI.",
        }

    if explicit_scheme in SMS_SCHEMES:
        checks.append(_build_check("Content Format", "info", "Detected SMS link."))
        return {
            "raw_content": text,
            "content_type": "sms",
            "content_type_label": "SMS URI",
            "is_valid_url": False,
            "is_http_https": False,
            "normalized_url": None,
            "components": {"scheme": explicit_scheme},
            "extra_metadata": {},
            "checks": checks,
            "warnings": warnings,
            "summary": "This QR code contains an SMS message URI.",
        }

    # Handle HTTP / HTTPS URLs (or bare domain-like strings missing a scheme).
    candidate_url: Optional[str] = None
    assumed_scheme = False
    if explicit_scheme in ("http", "https"):
        candidate_url = text
    elif explicit_scheme is None and BARE_DOMAIN_RE.match(text) and " " not in text:
        candidate_url = f"http://{text}"
        assumed_scheme = True

    if candidate_url is None:
        # Check if it looks like an unsupported URI scheme (e.g., ftp:// or customapp://).
        if explicit_scheme and "://" in text:
            checks.append(
                _build_check(
                    "URI Scheme",
                    "warn",
                    f"Non-web URI scheme '{explicit_scheme}://' is not standard HTTP/HTTPS.",
                )
            )
            warnings.append(f"Unsupported or uncommon scheme '{explicit_scheme}://'.")
            return {
                "raw_content": text,
                "content_type": "other_uri",
                "content_type_label": f"Other URI ({explicit_scheme}://)",
                "is_valid_url": False,
                "is_http_https": False,
                "normalized_url": None,
                "components": {"scheme": explicit_scheme},
                "extra_metadata": {},
                "checks": checks,
                "warnings": warnings,
                "summary": f"Detected a non-HTTP URI using scheme '{explicit_scheme}://'.",
            }

        checks.append(_build_check("Content Format", "info", "Decoded content is plain text (not a URL)."))
        return {
            "raw_content": text,
            "content_type": "plain_text",
            "content_type_label": "Plain Text",
            "is_valid_url": False,
            "is_http_https": False,
            "normalized_url": None,
            "components": {},
            "extra_metadata": {"character_length": str(len(text))},
            "checks": checks,
            "warnings": warnings,
            "summary": "The QR code contains plain text rather than a web address.",
        }

    # Parse URL safely using stdlib urlsplit.
    try:
        parsed = urlsplit(candidate_url)
        port = parsed.port  # Raises ValueError if port is invalid.
    except ValueError:
        checks.append(_build_check("URL Syntax", "fail", "URL contains a malformed authority or invalid port."))
        warnings.append("URL format is malformed and could not be parsed cleanly.")
        return {
            "raw_content": text,
            "content_type": "malformed_url",
            "content_type_label": "Malformed URL",
            "is_valid_url": False,
            "is_http_https": False,
            "normalized_url": None,
            "components": {},
            "extra_metadata": {},
            "checks": checks,
            "warnings": warnings,
            "summary": "The decoded text resembles a URL, but its syntax is invalid.",
        }

    hostname = parsed.hostname or ""
    scheme = (parsed.scheme or "").lower()
    has_whitespace = any(ch.isspace() for ch in text)
    host_valid = _is_valid_hostname(hostname)
    is_ip = _is_ip_address(hostname) if hostname else False
    has_userinfo = "@" in parsed.netloc
    is_punycode = any(label.lower().startswith("xn--") for label in hostname.split(".")) if hostname else False

    # Individual validation checks.
    if assumed_scheme:
        checks.append(
            _build_check(
                "URL Scheme",
                "warn",
                "No protocol specified (missing http:// or https://). Analyzed as http:// for inspection.",
            )
        )
        warnings.append("URL is missing an explicit protocol scheme.")
    elif scheme == "https":
        checks.append(_build_check("URL Scheme", "pass", "Uses HTTPS encrypted transport scheme."))
    else:
        checks.append(_build_check("URL Scheme", "warn", "Uses unencrypted HTTP scheme instead of HTTPS."))
        warnings.append("URL uses plain HTTP rather than HTTPS.")

    if has_whitespace or has_control_chars:
        checks.append(_build_check("Character Safety", "fail", "URL contains whitespace or control characters."))
    else:
        checks.append(_build_check("Character Safety", "pass", "No whitespace or control characters detected."))

    if host_valid:
        checks.append(_build_check("Host Format", "pass", f"Valid host format detected ({hostname})."))
    else:
        checks.append(_build_check("Host Format", "fail", "Host/domain name is missing or invalid."))
        warnings.append("The URL host does not match a valid domain or IP format.")

    if has_userinfo:
        checks.append(
            _build_check(
                "Authority Userinfo (@)",
                "warn",
                "URL contains '@' inside the authority section, which can disguise the real destination.",
            )
        )
        warnings.append("URL uses '@' before the destination host.")
    else:
        checks.append(_build_check("Authority Userinfo (@)", "pass", "No embedded '@' userinfo segment."))

    if is_ip:
        checks.append(_build_check("IP Literal Host", "warn", "Destination uses a raw IP address instead of a domain name."))
    else:
        checks.append(_build_check("IP Literal Host", "pass", "Uses a domain name rather than a raw IP address."))

    if is_punycode:
        checks.append(
            _build_check(
                "Internationalized Domain (IDN)",
                "warn",
                "Domain contains punycode ('xn--'), which can be used in look-alike domain attacks.",
            )
        )

    is_valid_url = host_valid and not has_whitespace and not has_control_chars

    components = {
        "scheme": scheme,
        "netloc": parsed.netloc,
        "hostname": hostname,
        "port": str(port) if port is not None else "default",
        "path": parsed.path or "/",
        "query": parsed.query or "(none)",
        "fragment": parsed.fragment or "(none)",
    }

    extra_metadata = {
        "url_length": str(len(text)),
        "is_ip_host": "Yes" if is_ip else "No",
        "has_userinfo": "Yes" if has_userinfo else "No",
        "is_punycode": "Yes" if is_punycode else "No",
        "assumed_scheme": "Yes" if assumed_scheme else "No",
        "subdomain_count": str(max(0, len(hostname.split(".")) - 2)) if hostname and not is_ip else "0",
    }

    summary = (
        "Valid HTTP/HTTPS URL structure detected (syntax check only — destination NOT visited)."
        if is_valid_url
        else "Decoded string looks like a URL, but failed one or more format checks."
    )

    return {
        "raw_content": text,
        "content_type": "url" if is_valid_url else "malformed_url",
        "content_type_label": "Web URL (HTTP/HTTPS)" if is_valid_url else "Malformed URL",
        "is_valid_url": is_valid_url,
        "is_http_https": True,
        "normalized_url": candidate_url,
        "components": components,
        "extra_metadata": extra_metadata,
        "checks": checks,
        "warnings": warnings,
        "summary": summary,
    }
