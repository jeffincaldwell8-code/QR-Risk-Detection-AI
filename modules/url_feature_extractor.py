"""URL Feature Extraction Module (Day 2).

Extracts basic structural, security-related, and domain features from a URL
strictly offline using Python's standard library and ``tldextract`` (bundled
Public Suffix List snapshot with zero network access).

Security note:
    This module NEVER sends HTTP requests, performs DNS lookups, downloads
    external pages, or executes URL content.
"""

import difflib
import ipaddress
import math
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

import tldextract

# Offline-only TLD extractor (uses bundled Public Suffix List snapshot, no network).
_OFFLINE_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

# Known URL shortening services (destinations are hidden until followed).
KNOWN_SHORTENERS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "cutt.ly",
    "rb.gy",
    "rebrand.ly",
    "shorturl.at",
    "tiny.cc",
    "bitly.com",
    "s.id",
    "short.io",
    "v.gd",
}

# Security-sensitive keywords commonly observed in phishing or credential URLs.
SUSPICIOUS_KEYWORDS = [
    "login",
    "signin",
    "sign-in",
    "log-in",
    "verify",
    "verification",
    "secure",
    "security",
    "account",
    "password",
    "passwd",
    "reset",
    "update",
    "payment",
    "billing",
    "invoice",
    "bank",
    "banking",
    "wallet",
    "kyc",
    "otp",
    "confirm",
    "credential",
    "auth",
    "webscr",
    "refund",
    "claim",
    "reward",
]

# Curated brand names commonly targeted in QR phishing, paired with official registered domains.
# Note: Only exact matches against official domains are treated as legitimate here.
KNOWN_BRANDS: Dict[str, List[str]] = {
    "paypal": ["paypal.com", "paypal.me"],
    "google": ["google.com", "google.co.in", "google.co.uk", "youtube.com", "gmail.com"],
    "microsoft": ["microsoft.com", "live.com", "outlook.com", "office.com", "microsoftonline.com"],
    "apple": ["apple.com", "icloud.com"],
    "amazon": ["amazon.com", "amazon.in", "amazon.co.uk", "aws.amazon.com"],
    "facebook": ["facebook.com", "fb.com", "meta.com"],
    "instagram": ["instagram.com"],
    "netflix": ["netflix.com"],
    "linkedin": ["linkedin.com"],
    "github": ["github.com"],
    "dropbox": ["dropbox.com"],
    "whatsapp": ["whatsapp.com", "whatsapp.net"],
    "zoom": ["zoom.us"],
    "adobe": ["adobe.com"],
    "chase": ["chase.com"],
    "citibank": ["citi.com", "citibank.com", "citibank.co.in"],
    "hdfcbank": ["hdfcbank.com"],
    "icicibank": ["icicibank.com"],
    "sbi": ["onlinesbi.sbi", "sbi.co.in", "statebankofindia.com"],
    "axisbank": ["axisbank.com"],
    "paytm": ["paytm.com"],
    "phonepe": ["phonepe.com"],
    "dhl": ["dhl.com"],
    "fedex": ["fedex.com"],
    "binance": ["binance.com"],
}

# Percent-encoding patterns that often signal obfuscation.
PERCENT_HEX_RE = re.compile(r"%[0-9A-Fa-f]{2}")
DOUBLE_ENCODING_RE = re.compile(r"%25[0-9A-Fa-f]{2}", re.IGNORECASE)
SUSPICIOUS_ENCODED_TOKENS = {
    "%00": "null byte (%00)",
    "%2f": "encoded slash (%2F)",
    "%5c": "encoded backslash (%5C)",
    "%40": "encoded '@' symbol (%40)",
    "%2e%2e": "encoded path traversal (%2E%2E)",
    "%0d": "encoded carriage return (%0D)",
    "%0a": "encoded newline (%0A)",
}

# Special character set counted in URL structural analysis (excludes alphanumeric chars).
SPECIAL_CHAR_RE = re.compile(r"[^A-Za-z0-9]")

# Day 5: Commonly abused low-cost/free TLDs (static offline heuristic signal only).
SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "top", "xyz", "icu", "buzz", "click",
    "rest", "cfd", "sbs", "shop", "live", "online", "site", "club", "zip",
    "mov", "work", "support", "loan", "win", "bid", "stream", "download",
}

# Day 5: Institutional/educational/government suffix markers (helps avoid FPs on schools/cities).
INSTITUTIONAL_SUFFIX_TOKENS = (".edu", ".gov", ".mil", "edu.", "gov.", "ac.", "sch.", "mil.")

# Day 5: Suspicious path/query patterns (redirect hooks, auth tokens, risky downloads).
SUSPICIOUS_PATH_QUERY_TOKENS = (
    "redirect=", "redirect_uri=", "next=", "return=", "url=", "dest=",
    "goto=", "continue=", "token=", "session=", "sessionid=", "auth=",
    "cmd=", "exec=", ".php", ".asp", ".aspx", ".exe", ".zip", ".rar", ".apk", ".scr",
)

_CONSONANT_RUN_RE = re.compile(r"[bcdfghjklmnpqrstvwxyz]+", re.IGNORECASE)

# Simple leetspeak / homoglyph normalizer for basic impersonation checks.
_CONFUSABLE_MAP = str.maketrans(
    {
        "0": "o",
        "1": "l",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
    }
)


def _calculate_entropy(value: str) -> float:
    """Compute Shannon entropy (bits per character) of a string."""
    if not value:
        return 0.0
    counts = Counter(value)
    length = len(value)
    return round(-sum((c / length) * math.log2(c / length) for c in counts.values()), 3)


def _is_ip_address(hostname: str) -> Tuple[bool, Optional[str]]:
    """Return (is_ip, version_label) for literal IPv4 or IPv6 hostnames."""
    cleaned = (hostname or "").strip("[]")
    if not cleaned:
        return False, None
    try:
        ip_obj = ipaddress.ip_address(cleaned)
        return True, f"IPv{ip_obj.version}"
    except ValueError:
        return False, None


def _normalize_confusables(text: str) -> str:
    """Normalize common ASCII look-alike substitutions (e.g., 'paypa1' -> 'paypal')."""
    normalized = text.lower().translate(_CONFUSABLE_MAP)
    normalized = normalized.replace("rn", "m").replace("vv", "w")
    return normalized


def _detect_suspicious_encoding(raw_url: str) -> Tuple[bool, int, List[str]]:
    """Detect obfuscating percent-encoding patterns in the raw URL string."""
    matches = PERCENT_HEX_RE.findall(raw_url)
    count = len(matches)
    details: List[str] = []
    lower = raw_url.lower()

    if DOUBLE_ENCODING_RE.search(raw_url):
        details.append("Contains double percent-encoding (e.g., %25XX).")

    for token, label in SUSPICIOUS_ENCODED_TOKENS.items():
        if token in lower:
            details.append(f"Contains {label}.")

    if count >= 6:
        details.append(f"High number of percent-encoded sequences ({count} found).")

    return bool(details), count, details


def _analyze_domain_patterns(
    hostname: str,
    domain_name: str,
    is_ip: bool,
) -> Tuple[bool, float, List[str]]:
    """Check for unusually long or complex domain name patterns."""
    notes: List[str] = []
    if is_ip or not hostname:
        return False, 0.0, notes

    entropy = _calculate_entropy(domain_name.replace("-", ""))

    if len(hostname) > 40:
        notes.append(f"Hostname is unusually long ({len(hostname)} characters).")

    labels = hostname.split(".")
    longest_label = max((len(lbl) for lbl in labels), default=0)
    if longest_label > 25:
        notes.append(f"Contains a very long DNS label ({longest_label} characters).")

    if "--" in domain_name and not domain_name.startswith("xn--"):
        notes.append("Domain name contains consecutive hyphens ('--').")

    alnum_domain = "".join(ch for ch in domain_name if ch.isalnum())
    if len(alnum_domain) >= 6:
        digit_ratio = sum(ch.isdigit() for ch in alnum_domain) / len(alnum_domain)
        if digit_ratio >= 0.35:
            notes.append(
                f"Domain contains a high proportion of digits ({round(digit_ratio * 100)}%)."
            )

    if len(domain_name) >= 12 and entropy >= 3.85:
        notes.append(
            f"Domain name has elevated character entropy ({entropy} bits/char), which can indicate random generation."
        )

    if domain_name.count("-") >= 3:
        notes.append(f"Domain name uses many hyphens ({domain_name.count('-')}).")

    return bool(notes), entropy, notes


def _detect_brand_impersonation(
    hostname: str,
    registered_domain: str,
    domain_name: str,
    subdomain: str,
    path_lower: str,
    is_ip: bool,
) -> Dict[str, object]:
    """Check for common brand impersonation heuristics using string similarity.

    Carefully avoids flagging official brand domains themselves.
    """
    if is_ip or not hostname:
        return {"detected": False, "suspected_brands": []}

    suspected: List[Dict[str, object]] = []
    seen_brands = set()

    reg_lower = registered_domain.lower()
    dom_lower = domain_name.lower()
    sub_lower = subdomain.lower()

    # Strip hyphens when checking leetspeak/token inclusion.
    dom_compact = _normalize_confusables(dom_lower.replace("-", ""))
    sub_tokens = set(re.split(r"[.-]+", sub_lower)) if sub_lower else set()
    dom_tokens = set(re.split(r"-+", dom_lower)) if dom_lower else set()

    for brand, official_domains in KNOWN_BRANDS.items():
        # Skip if the registered domain IS an official domain for this brand.
        if reg_lower in official_domains:
            continue

        # 1. Brand keyword placed inside subdomain of an unrelated domain.
        if brand in sub_tokens or (len(brand) >= 5 and brand in sub_lower.replace("-", "")):
            suspected.append(
                {
                    "brand": brand,
                    "match_type": "subdomain_brand_abuse",
                    "target_part": subdomain,
                    "similarity": 1.0,
                    "detail": (
                        f"Brand term '{brand}' appears in the subdomain '{subdomain}' "
                        f"of an unrelated registered domain '{registered_domain}'."
                    ),
                }
            )
            seen_brands.add(brand)
            continue

        # 2. Exact brand embedded in a different hyphenated/compound registered domain name.
        if len(brand) >= 4 and (brand in dom_tokens or (brand in dom_lower and dom_lower != brand)):
            suspected.append(
                {
                    "brand": brand,
                    "match_type": "compound_domain",
                    "target_part": registered_domain,
                    "similarity": 1.0,
                    "detail": (
                        f"Registered domain '{registered_domain}' embeds brand term '{brand}' "
                        "alongside extra text."
                    ),
                }
            )
            seen_brands.add(brand)
            continue

        # 3. Homoglyph / leetspeak match on the domain name (e.g., paypa1 -> paypal).
        if len(brand) >= 4 and dom_compact == brand and dom_lower != brand:
            suspected.append(
                {
                    "brand": brand,
                    "match_type": "homoglyph_substitution",
                    "target_part": registered_domain,
                    "similarity": 0.95,
                    "detail": (
                        f"Domain '{registered_domain}' uses look-alike character substitutions "
                        f"resembling '{brand}'."
                    ),
                }
            )
            seen_brands.add(brand)
            continue

        # 4. Typosquatting via SequenceMatcher (skip very short brand names <= 4 chars).
        if len(brand) >= 5 and abs(len(dom_compact) - len(brand)) <= 2:
            ratio = round(difflib.SequenceMatcher(None, dom_compact, brand).ratio(), 2)
            if 0.80 <= ratio < 1.0:
                suspected.append(
                    {
                        "brand": brand,
                        "match_type": "typosquatting_similarity",
                        "target_part": registered_domain,
                        "similarity": ratio,
                        "detail": (
                            f"Domain label '{domain_name}' is {int(ratio * 100)}% similar to "
                            f"'{brand}' (possible look-alike/typosquat domain)."
                        ),
                    }
                )
                seen_brands.add(brand)
                continue

        # 5. Brand mentioned in URL path on an unrelated domain (lower-confidence signal).
        if brand not in seen_brands and len(brand) >= 5 and re.search(rf"[/._-]{brand}[/._-]", path_lower):
            suspected.append(
                {
                    "brand": brand,
                    "match_type": "path_brand_mention",
                    "target_part": path_lower,
                    "similarity": 1.0,
                    "detail": (
                        f"URL path references brand '{brand}' while hosted on '{registered_domain}'."
                    ),
                }
            )
            seen_brands.add(brand)

    return {"detected": bool(suspected), "suspected_brands": suspected}


def _find_suspicious_keywords(hostname: str, path: str, query: str) -> List[str]:
    """Identify suspicious credential or payment keywords present in the URL."""
    haystack = f"{hostname} {path} {query}".lower()
    matched: List[str] = []
    for kw in SUSPICIOUS_KEYWORDS:
        if kw in haystack and kw not in matched:
            matched.append(kw)
    return matched


def extract_url_features(raw_url: str) -> Dict[str, object]:
    """Extract offline basic, security, and domain features from a URL string.

    Args:
        raw_url: Decoded URL string (with or without explicit http(s) scheme).

    Returns:
        Structured dictionary with keys:
            - is_parseable (bool)
            - raw_url (str)
            - normalized_url (Optional[str])
            - parse_error (Optional[str])
            - basic_features (dict)
            - security_features (dict)
            - domain_features (dict)
    """
    text = (raw_url or "").strip()
    if not text:
        return {
            "is_parseable": False,
            "raw_url": "",
            "normalized_url": None,
            "parse_error": "URL string is empty.",
            "basic_features": {},
            "security_features": {},
            "domain_features": {},
        }

    # Add temporary http:// only if text looks like a bare domain without any scheme.
    has_scheme = bool(re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", text))
    assumed_scheme = False
    candidate = text
    if not has_scheme and not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", text):
        candidate = f"http://{text}"
        assumed_scheme = True

    try:
        parsed = urlsplit(candidate)
        port = parsed.port  # Validates numeric port range (0..65535).
    except ValueError:
        return {
            "is_parseable": False,
            "raw_url": text,
            "normalized_url": None,
            "parse_error": "URL contains a malformed authority or invalid port number.",
            "basic_features": {
                "url_length": len(text),
                "domain_length": 0,
                "subdomain_count": 0,
                "dot_count": 0,
                "hyphen_count": text.count("-"),
                "digit_count": sum(ch.isdigit() for ch in text),
                "special_char_count": len(SPECIAL_CHAR_RE.findall(text)),
                "path_segment_count": 0,
                "query_param_count": 0,
                "has_fragment": "#" in text,
            },
            "security_features": {
                "uses_https": False,
                "scheme": "",
                "assumed_scheme": assumed_scheme,
                "is_ip_address": False,
                "ip_version": None,
                "has_at_symbol": "@" in text,
                "at_in_authority": False,
                "has_suspicious_encoding": False,
                "percent_encoded_count": len(PERCENT_HEX_RE.findall(text)),
                "encoding_details": [],
                "is_punycode": "xn--" in text.lower(),
                "has_suspicious_domain_pattern": False,
                "domain_entropy": 0.0,
                "domain_pattern_notes": [],
                "uses_non_standard_port": False,
                "port": None,
                "is_shortener": False,
                "suspicious_keywords": _find_suspicious_keywords("", text, ""),
                "keyword_count": len(_find_suspicious_keywords("", text, "")),
                "has_double_slash_in_path": False,
                "has_whitespace_or_control": any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in text),
            },
            "domain_features": {
                "hostname": "",
                "subdomain": "",
                "subdomain_labels": [],
                "registered_domain": "",
                "domain_name": "",
                "public_suffix": "",
                "is_private_or_local": False,
                "tld_library": "tldextract (offline bundled PSL snapshot)",
                "brand_impersonation": {"detected": False, "suspected_brands": []},
            },
        }

    scheme = (parsed.scheme or "").lower()
    hostname = (parsed.hostname or "").lower().rstrip(".")
    path = parsed.path or ""
    query = parsed.query or ""
    fragment = parsed.fragment or ""

    is_ip, ip_version = _is_ip_address(hostname)
    is_local = hostname == "localhost"
    if not is_ip and not is_local and hostname:
        try:
            ext = _OFFLINE_EXTRACTOR(hostname)
            subdomain = ext.subdomain or ""
            domain_name = ext.domain or ""
            public_suffix = ext.suffix or ""
            registered_domain = (
                f"{domain_name}.{public_suffix}" if domain_name and public_suffix else hostname
            )
        except Exception:
            subdomain = ""
            domain_name = hostname
            public_suffix = ""
            registered_domain = hostname
    else:
        subdomain = ""
        domain_name = hostname
        public_suffix = ""
        registered_domain = hostname

    subdomain_labels = [lbl for lbl in subdomain.split(".") if lbl] if subdomain else []
    path_segments = [seg for seg in path.split("/") if seg]
    query_params = parse_qs(query, keep_blank_values=True) if query else {}

    has_suspicious_enc, percent_count, enc_details = _detect_suspicious_encoding(text)
    has_domain_pattern, domain_entropy, pattern_notes = _analyze_domain_patterns(
        hostname, domain_name, is_ip
    )
    brand_info = _detect_brand_impersonation(
        hostname=hostname,
        registered_domain=registered_domain,
        domain_name=domain_name,
        subdomain=subdomain,
        path_lower=path.lower(),
        is_ip=is_ip,
    )
    matched_keywords = _find_suspicious_keywords(hostname, path, query)

    # Shortener check against extracted registered domain (with www. fallback).
    shortener_candidate = registered_domain.lower()
    if shortener_candidate.startswith("www."):
        shortener_candidate = shortener_candidate[4:]
    is_shortener = shortener_candidate in KNOWN_SHORTENERS

    is_private_or_local = is_local
    if is_ip:
        try:
            ip_obj = ipaddress.ip_address(hostname.strip("[]"))
            is_private_or_local = ip_obj.is_private or ip_obj.is_loopback
        except ValueError:
            pass

    is_punycode = any(label.startswith("xn--") for label in hostname.split(".")) if hostname else False
    uses_https = scheme == "https" and not assumed_scheme
    uses_non_standard_port = port is not None and port not in (80, 443)
    has_whitespace_or_control = any(
        ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in text
    )

    basic_features: Dict[str, object] = {
        "url_length": len(text),
        "domain_length": len(hostname),
        "subdomain_count": len(subdomain_labels),
        "dot_count": hostname.count("."),
        "hyphen_count": hostname.count("-"),
        "total_hyphen_count": text.count("-"),
        "digit_count": sum(ch.isdigit() for ch in text),
        "domain_digit_count": sum(ch.isdigit() for ch in hostname),
        "special_char_count": len(SPECIAL_CHAR_RE.findall(text)),
        "path_segment_count": len(path_segments),
        "query_param_count": len(query_params),
        "has_fragment": bool(fragment),
    }

    security_features: Dict[str, object] = {
        "uses_https": uses_https,
        "scheme": scheme,
        "assumed_scheme": assumed_scheme,
        "is_ip_address": is_ip,
        "ip_version": ip_version,
        "has_at_symbol": "@" in text,
        "at_in_authority": "@" in (parsed.netloc or ""),
        "has_suspicious_encoding": has_suspicious_enc,
        "percent_encoded_count": percent_count,
        "encoding_details": enc_details,
        "is_punycode": is_punycode,
        "has_suspicious_domain_pattern": has_domain_pattern,
        "domain_entropy": domain_entropy,
        "domain_pattern_notes": pattern_notes,
        "uses_non_standard_port": uses_non_standard_port,
        "port": port,
        "is_shortener": is_shortener,
        "suspicious_keywords": matched_keywords,
        "keyword_count": len(matched_keywords),
        "has_double_slash_in_path": "//" in path,
        "has_whitespace_or_control": has_whitespace_or_control,
    }

    domain_features: Dict[str, object] = {
        "hostname": hostname,
        "subdomain": subdomain,
        "subdomain_labels": subdomain_labels,
        "registered_domain": registered_domain,
        "domain_name": domain_name,
        "public_suffix": public_suffix,
        "is_private_or_local": is_private_or_local,
        "tld_library": "tldextract (offline bundled PSL snapshot)",
        "brand_impersonation": brand_info,
    }

    # Day 5: Additional structural, path/query, and domain-composition features (strictly offline).
    suffix_check = f".{public_suffix.lower()}" if public_suffix else ""
    path_query_lower = f"{path}?{query}".lower() if query else path.lower()
    matched_pq_tokens = [tok for tok in SUSPICIOUS_PATH_QUERY_TOKENS if tok in path_query_lower]
    dom_alnum = "".join(ch for ch in domain_name if ch.isalnum())
    domain_digit_ratio = (
        round(sum(ch.isdigit() for ch in dom_alnum) / len(dom_alnum), 4) if dom_alnum else 0.0
    )
    url_special_char_ratio = (
        round(basic_features["special_char_count"] / max(len(text), 1), 4)
    )
    consonant_runs = _CONSONANT_RUN_RE.findall(domain_name)
    max_consonant_run = max((len(r) for r in consonant_runs), default=0)

    structure_features: Dict[str, object] = {
        "path_length": len(path),
        "query_length": len(query),
        "url_entropy": _calculate_entropy(text),
        "domain_digit_ratio": domain_digit_ratio,
        "url_special_char_ratio": url_special_char_ratio,
        "has_suspicious_path_or_query": bool(matched_pq_tokens),
        "suspicious_path_query_tokens": matched_pq_tokens,
        "has_suspicious_tld": public_suffix.lower() in SUSPICIOUS_TLDS if public_suffix else False,
        "is_institutional_tld": any(tok in suffix_check for tok in INSTITUTIONAL_SUFFIX_TOKENS),
        "max_consonant_run": max_consonant_run,
        "has_www_prefix": hostname.startswith("www."),
    }

    return {
        "is_parseable": True,
        "raw_url": text,
        "normalized_url": candidate,
        "parse_error": None,
        "basic_features": basic_features,
        "security_features": security_features,
        "domain_features": domain_features,
        "structure_features": structure_features,
    }
