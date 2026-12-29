"""Safe Website Content Analyzer Module (Day 7).

Inspects safely accessible HTTP/HTTPS HTML pages using BeautifulSoup without
executing JavaScript, submitting forms, logging in, or downloading arbitrary files.

Reuses Day 6's SSRF-hardened URL validation (``modules.redirect_analyzer.validate_safe_target_url``)
and revalidates EVERY redirect destination before connecting.

Honesty & context note:
    - Never hardcodes fake website results.
    - Never assumes a site is phishing solely because it has a login form,
      password field, payment content, external links, or HTTPS.
    - Never classifies an inaccessible site as phishing.
"""

import re
from typing import Callable, Dict, List, Optional
from urllib.parse import urljoin, urlsplit

import requests
import tldextract
from bs4 import BeautifulSoup

from modules.redirect_analyzer import (
    DEFAULT_TIMEOUT_SECONDS,
    MAX_REDIRECT_HOPS,
    REDIRECT_STATUS_CODES,
    USER_AGENT,
    _default_dns_resolver,
    validate_safe_target_url,
)

# Offline PSL extractor for accurate external link / form domain comparisons.
_OFFLINE_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

MAX_HTML_BYTES = 262_144  # 256 KB strict HTML response cap
ALLOWED_HTML_CONTENT_TYPES = ("text/html", "application/xhtml+xml")
UNAVAILABLE_STATUS = "Website content analysis unavailable."

LOGIN_KEYWORDS = (
    "login", "log in", "sign in", "signin", "password", "username",
    "account access", "verify your account", "two-factor", "2fa", "otp",
    "credentials", "user id", "passcode",
)

PAYMENT_KEYWORDS = (
    "payment", "credit card", "debit card", "cvv", "card number",
    "upi", "billing", "checkout", "bank account", "netbanking",
    "pay now", "wallet", "transaction",
)

URGENT_KEYWORDS = (
    "urgent", "immediately", "suspended", "account locked", "verify now",
    "action required", "will expire", "limited time", "final warning",
    "unusual activity", "compromised", "unauthorized access", "confirm now",
)


def _registered_domain(url_or_host: str) -> str:
    """Return offline registered domain (e.g. 'example.co.uk') for comparison."""
    text = (url_or_host or "").strip()
    if not text:
        return ""
    try:
        host = urlsplit(text).hostname if "://" in text else text
    except ValueError:
        return ""
    host = (host or "").lower().rstrip(".")
    if not host:
        return ""
    try:
        ext = _OFFLINE_EXTRACTOR(host)
        if ext.domain and ext.suffix:
            return f"{ext.domain}.{ext.suffix}"
        return host
    except Exception:
        return host


def _empty_result(
    status: str,
    status_code_label: str,
    error: Optional[str] = None,
    inspected_url: str = "",
) -> Dict[str, object]:
    """Build a consistent empty/unavailable structured analysis result."""
    return {
        "website_title": "",
        "meta_description": "",
        "page_text_length": 0,
        "total_links": 0,
        "external_links": 0,
        "external_link_ratio": 0.0,
        "form_count": 0,
        "external_form_actions": 0,
        "password_fields": 0,
        "email_fields": 0,
        "hidden_fields": 0,
        "iframe_count": 0,
        "login_keywords": [],
        "payment_keywords": [],
        "urgent_keywords": [],
        "html_structure_flags": [],
        "suspicious_indicators": [],
        "analysis_status": status,
        "status_code": status_code_label,
        "inspected_url": inspected_url,
        "error": error,
    }


def _match_keywords(text_lower: str, keywords: tuple) -> List[str]:
    matched: List[str] = []
    for kw in keywords:
        if re.search(rf"\b{re.escape(kw)}\b", text_lower):
            matched.append(kw)
    return matched


def _make_indicator(name: str, severity: str, detail: str) -> Dict[str, str]:
    return {"name": name, "severity": severity, "detail": detail}


def _default_html_fetcher(
    url: str,
    timeout: float,
    max_bytes: int,
) -> Dict[str, object]:
    """Fetch one non-redirecting HTTP response with strict timeout, MIME, and byte limits."""
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
    }
    with requests.get(
        url,
        headers=headers,
        timeout=timeout,
        allow_redirects=False,
        stream=True,
    ) as resp:
        status_code = int(resp.status_code)
        location = resp.headers.get("Location")
        content_type = str(resp.headers.get("Content-Type") or "").lower()
        content_length_hdr = resp.headers.get("Content-Length")

        if status_code in REDIRECT_STATUS_CODES and location:
            return {
                "status_code": status_code,
                "location": location.strip(),
                "content_type": content_type,
                "html": "",
                "oversized": False,
            }

        # Reject non-HTML content before reading body.
        base_mime = content_type.split(";", 1)[0].strip()
        if base_mime and base_mime not in ALLOWED_HTML_CONTENT_TYPES:
            return {
                "status_code": status_code,
                "location": None,
                "content_type": base_mime,
                "html": "",
                "oversized": False,
            }

        # Check Content-Length header if provided.
        if content_length_hdr:
            try:
                if int(content_length_hdr) > max_bytes:
                    return {
                        "status_code": status_code,
                        "location": None,
                        "content_type": base_mime,
                        "html": "",
                        "oversized": True,
                    }
            except ValueError:
                pass

        chunks: List[bytes] = []
        total = 0
        oversized = False
        for chunk in resp.iter_content(chunk_size=8192):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                oversized = True
                break
            chunks.append(chunk)

        if oversized:
            return {
                "status_code": status_code,
                "location": None,
                "content_type": base_mime,
                "html": "",
                "oversized": True,
            }

        encoding = resp.encoding or "utf-8"
        html_text = b"".join(chunks).decode(encoding, errors="replace")
        return {
            "status_code": status_code,
            "location": None,
            "content_type": base_mime or "text/html",
            "html": html_text,
            "oversized": False,
        }


def parse_html_content(
    html: str,
    page_url: str,
    domain_suspicious: bool = False,
    hostname_unusual: bool = False,
    redirected_suspicious: bool = False,
) -> Dict[str, object]:
    """Parse raw HTML safely with BeautifulSoup and extract contextual indicators.

    Args:
        html: Raw HTML string (never executed).
        page_url: Final URL of the page (used to distinguish internal vs external links/forms).
        domain_suspicious: True if offline domain/URL context flagged suspicious signals.
        hostname_unusual: True if hostname exhibits unusual naming/IP/punycode patterns.
        redirected_suspicious: True if redirect chain had downgrade/shortener/host change.
    """
    if html is None or not str(html).strip():
        result = _empty_result(
            status="Completed (Empty HTML Body)",
            status_code_label="empty_html",
            error="The page returned an empty HTML response.",
            inspected_url=page_url,
        )
        result["html_structure_flags"] = ["empty_html"]
        return result

    try:
        soup = BeautifulSoup(str(html), "html.parser")
    except Exception as exc:
        return _empty_result(
            status=UNAVAILABLE_STATUS,
            status_code_label="parse_error",
            error=f"HTML parsing error: {type(exc).__name__}.",
            inspected_url=page_url,
        )

    # Title
    title = ""
    if soup.title and soup.title.string:
        title = " ".join(soup.title.string.split())[:200]

    # Meta description
    meta_desc = ""
    meta_tag = soup.find("meta", attrs={"name": re.compile(r"^description$", re.IGNORECASE)})
    if meta_tag and meta_tag.get("content"):
        meta_desc = " ".join(str(meta_tag["content"]).split())[:300]

    # Links (total & external)
    page_reg_domain = _registered_domain(page_url)
    total_links = 0
    external_links = 0
    for anchor in soup.find_all("a", href=True):
        href = str(anchor.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        total_links += 1
        resolved = urljoin(page_url, href)
        try:
            href_scheme = (urlsplit(resolved).scheme or "").lower()
        except ValueError:
            continue
        if href_scheme in ("http", "https"):
            link_reg = _registered_domain(resolved)
            if page_reg_domain and link_reg and link_reg != page_reg_domain:
                external_links += 1

    external_ratio = round(external_links / max(total_links, 1), 3) if total_links else 0.0

    # Forms & input fields
    forms = soup.find_all("form")
    form_count = len(forms)
    external_form_actions = 0
    for form in forms:
        action = str(form.get("action") or "").strip()
        if not action or action.startswith("#"):
            continue
        resolved_action = urljoin(page_url, action)
        try:
            act_scheme = (urlsplit(resolved_action).scheme or "").lower()
        except ValueError:
            continue
        if act_scheme in ("http", "https"):
            act_reg = _registered_domain(resolved_action)
            if page_reg_domain and act_reg and act_reg != page_reg_domain:
                external_form_actions += 1

    password_fields = len(soup.find_all("input", attrs={"type": re.compile(r"^password$", re.IGNORECASE)}))
    hidden_fields = len(soup.find_all("input", attrs={"type": re.compile(r"^hidden$", re.IGNORECASE)}))
    iframe_count = len(soup.find_all("iframe"))

    # Count explicit email inputs or text inputs strongly named for email.
    email_fields = 0
    for inp in soup.find_all("input"):
        inp_type = str(inp.get("type") or "text").lower()
        inp_name = str(inp.get("name") or "").lower()
        inp_id = str(inp.get("id") or "").lower()
        if inp_type == "email" or (
            inp_type in ("text", "") and ("email" in inp_name or "email" in inp_id)
        ):
            email_fields += 1

    # Strip non-visible blocks before analyzing visible text.
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    visible_text = " ".join(soup.get_text(separator=" ").split())
    page_text_length = len(visible_text)

    combined_lower = f"{title} {meta_desc} {visible_text}".lower()
    login_kws = _match_keywords(combined_lower, LOGIN_KEYWORDS)
    payment_kws = _match_keywords(combined_lower, PAYMENT_KEYWORDS)
    urgent_kws = _match_keywords(combined_lower, URGENT_KEYWORDS)

    # Structural indicators (descriptive, not verdicts).
    structure_flags: List[str] = []
    if not title:
        structure_flags.append("missing_title")
    if form_count > 0 and page_text_length < 180:
        structure_flags.append("very_short_text_with_form")
    if external_form_actions > 0:
        structure_flags.append("external_form_action")
    if hidden_fields >= 4:
        structure_flags.append("many_hidden_fields")
    if iframe_count >= 2:
        structure_flags.append("multiple_iframes")

    # Context-aware suspicious indicators (do NOT mark benign login/payment sites malicious!).
    indicators: List[Dict[str, str]] = []

    if password_fields > 0:
        if domain_suspicious or hostname_unusual or redirected_suspicious:
            indicators.append(
                _make_indicator(
                    "Password Form on Suspicious/Unusual Destination",
                    "high",
                    f"Page contains {password_fields} password field(s) alongside suspicious domain, URL, or redirect signals. Do not enter credentials unless verified.",
                )
            )
        else:
            indicators.append(
                _make_indicator(
                    "Password Field Detected (Context Needed)",
                    "info",
                    f"Page contains {password_fields} password input field(s). A password field alone is normal on legitimate login portals.",
                )
            )

    if login_kws:
        if hostname_unusual or domain_suspicious:
            indicators.append(
                _make_indicator(
                    "Login Content on Unusual Hostname",
                    "moderate",
                    f"Detected login-related wording ({', '.join(login_kws[:4])}) on an unusual or flagged hostname.",
                )
            )
        else:
            indicators.append(
                _make_indicator(
                    "Login-Related Content (Informational)",
                    "info",
                    f"Detected login-related wording ({', '.join(login_kws[:4])}). Legitimate sites commonly include sign-in pages.",
                )
            )

    if external_form_actions > 0:
        indicators.append(
            _make_indicator(
                "External Form Submission Target",
                "high",
                f"Detected {external_form_actions} HTML form(s) submitting data to a different registered domain than '{page_reg_domain}'.",
            )
        )

    if payment_kws:
        if domain_suspicious or hostname_unusual or urgent_kws:
            indicators.append(
                _make_indicator(
                    "Payment Wording with Risk Context",
                    "moderate",
                    f"Detected payment-related wording ({', '.join(payment_kws[:4])}) combined with domain or urgency signals.",
                )
            )
        else:
            indicators.append(
                _make_indicator(
                    "Payment-Related Content (Informational)",
                    "info",
                    f"Detected payment wording ({', '.join(payment_kws[:4])}). Payment wording alone does not indicate fraud.",
                )
            )

    if urgent_kws:
        indicators.append(
            _make_indicator(
                "Urgent or Pressure Wording",
                "moderate" if (login_kws or payment_kws or password_fields > 0) else "low",
                f"Detected urgency language ({', '.join(urgent_kws[:4])}), sometimes used to rush users into entering sensitive data.",
            )
        )

    if total_links >= 10 and external_ratio >= 0.75:
        indicators.append(
            _make_indicator(
                "High Ratio of External Links",
                "low",
                f"{external_links} of {total_links} links ({external_ratio * 100:.0f}%) point to external domains. Common on aggregators, though occasionally seen in lures.",
            )
        )

    if "very_short_text_with_form" in structure_flags:
        indicators.append(
            _make_indicator(
                "Minimal Page Text with Input Form",
                "low",
                f"Page has an HTML form but only {page_text_length} characters of visible text, which can indicate a stripped-down capture page.",
            )
        )

    if "multiple_iframes" in structure_flags:
        indicators.append(
            _make_indicator(
                "Multiple Iframe Elements",
                "low",
                f"Page embeds {iframe_count} iframe elements.",
            )
        )

    if "many_hidden_fields" in structure_flags:
        indicators.append(
            _make_indicator(
                "Many Hidden Input Fields",
                "low",
                f"Page contains {hidden_fields} hidden input fields (note: legitimate CSRF tokens and frameworks also use hidden inputs).",
            )
        )

    return {
        "website_title": title,
        "meta_description": meta_desc,
        "page_text_length": page_text_length,
        "total_links": total_links,
        "external_links": external_links,
        "external_link_ratio": external_ratio,
        "form_count": form_count,
        "external_form_actions": external_form_actions,
        "password_fields": password_fields,
        "email_fields": email_fields,
        "hidden_fields": hidden_fields,
        "iframe_count": iframe_count,
        "login_keywords": login_kws,
        "payment_keywords": payment_kws,
        "urgent_keywords": urgent_kws,
        "html_structure_flags": structure_flags,
        "suspicious_indicators": indicators,
        "analysis_status": "Completed",
        "status_code": "completed",
        "inspected_url": page_url,
        "error": None,
    }


def analyze_website_content(
    url: str,
    enabled: bool = True,
    domain_suspicious: bool = False,
    hostname_unusual: bool = False,
    redirected_suspicious: bool = False,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = MAX_HTML_BYTES,
    max_hops: int = MAX_REDIRECT_HOPS,
    dns_resolver: Callable[[str, int], List[str]] = _default_dns_resolver,
    http_fetcher: Callable[[str, float, int], Dict[str, object]] = _default_html_fetcher,
) -> Dict[str, object]:
    """Safely fetch (with SSRF checks) and analyze website HTML content.

    Returns exact status ``"Website content analysis unavailable."`` whenever
    inspection fails, times out, is blocked, oversized, or returns non-HTML.
    """
    text = (url or "").strip()
    if not enabled:
        return _empty_result(
            status="Not Run (Opt-in Offline Mode)",
            status_code_label="disabled",
            error="Enable optional website content inspection on the scanner page to fetch HTML safely.",
            inspected_url=text,
        )

    current_url = text
    seen_urls = set()

    for _hop in range(max_hops + 1):
        safe, _scheme, _host, block_reason, status_hint = validate_safe_target_url(
            current_url, dns_resolver=dns_resolver
        )
        if not safe:
            return _empty_result(
                status=UNAVAILABLE_STATUS,
                status_code_label=status_hint or "blocked_for_safety",
                error=block_reason or "Destination blocked for safety.",
                inspected_url=current_url,
            )

        if current_url in seen_urls:
            return _empty_result(
                status=UNAVAILABLE_STATUS,
                status_code_label="redirect_loop",
                error="Redirect loop detected during safe website inspection.",
                inspected_url=current_url,
            )
        seen_urls.add(current_url)

        try:
            resp = http_fetcher(current_url, timeout, max_bytes)
        except requests.exceptions.Timeout:
            return _empty_result(
                status=UNAVAILABLE_STATUS,
                status_code_label="timeout",
                error=f"Website request timed out after {timeout:.1f}s. Inaccessible sites are not assumed to be phishing.",
                inspected_url=current_url,
            )
        except requests.exceptions.RequestException as exc:
            return _empty_result(
                status=UNAVAILABLE_STATUS,
                status_code_label="unreachable",
                error=f"Could not connect safely ({type(exc).__name__}). Inaccessible sites are not assumed to be phishing.",
                inspected_url=current_url,
            )
        except Exception as exc:
            return _empty_result(
                status=UNAVAILABLE_STATUS,
                status_code_label="error",
                error=f"Inspection error ({type(exc).__name__}).",
                inspected_url=current_url,
            )

        status_code = int(resp.get("status_code", 0))
        location = resp.get("location")
        if status_code in REDIRECT_STATUS_CODES and location:
            current_url = urljoin(current_url, str(location))
            continue

        if resp.get("oversized"):
            return _empty_result(
                status=UNAVAILABLE_STATUS,
                status_code_label="oversized",
                error=f"Response exceeded the safe HTML size cap ({max_bytes // 1024} KB) and was not downloaded.",
                inspected_url=current_url,
            )

        content_type = str(resp.get("content_type") or "").split(";", 1)[0].strip().lower()
        if content_type and content_type not in ALLOWED_HTML_CONTENT_TYPES:
            return _empty_result(
                status=UNAVAILABLE_STATUS,
                status_code_label="unsupported_content_type",
                error=f"Unsupported content type '{content_type}'. Only HTML pages are analyzed.",
                inspected_url=current_url,
            )

        html_body = str(resp.get("html") or "")
        return parse_html_content(
            html=html_body,
            page_url=current_url,
            domain_suspicious=domain_suspicious,
            hostname_unusual=hostname_unusual,
            redirected_suspicious=redirected_suspicious,
        )

    return _empty_result(
        status=UNAVAILABLE_STATUS,
        status_code_label="too_many_redirects",
        error=f"Stopped after exceeding the maximum limit of {max_hops} redirects.",
        inspected_url=current_url,
    )
