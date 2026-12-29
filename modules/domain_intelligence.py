"""Domain Intelligence Module (Day 6).

Performs strictly offline domain and hostname analysis by reusing Day 2/5's
``modules.url_feature_extractor.extract_url_features`` so feature extraction
logic is never duplicated and the Day 5 ML feature schema stays unchanged.

Security & honesty note:
    - Zero external network calls or paid APIs required.
    - Never claims a domain is malicious solely from its name or naming pattern.
    - Keeps domain intelligence indicators separate from ML probability and
      rule-based URL scores to avoid double-counting.
"""

from typing import Dict, List, Optional

from modules.url_feature_extractor import extract_url_features


def _make_indicator(name: str, severity: str, detail: str) -> Dict[str, str]:
    """Create a structured domain intelligence indicator dictionary."""
    return {"name": name, "severity": severity, "detail": detail}


def analyze_domain_intelligence(
    raw_url: str,
    extracted_features: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Analyze domain and hostname characteristics strictly offline.

    Args:
        raw_url: Decoded URL string from the QR code.
        extracted_features: Optional pre-computed output from
            ``modules.url_feature_extractor.extract_url_features()``.

    Returns:
        Dictionary containing:
            - domain (str): Registered domain (e.g., 'example.co.uk') or IP literal.
            - normalized_hostname (str): Lowercase normalized hostname.
            - domain_features (dict): Extracted domain & hostname attributes.
            - suspicious_indicators (List[dict]): Heuristic domain observations.
            - indicator_count (int)
            - domain_analysis_status (str): 'completed' | 'invalid_url' | 'not_applicable'
            - domain_risk_level (str): 'low' | 'moderate' | 'high' | 'info'
            - summary (str): Plain-language explanation without claiming certainty.
    """
    text = (raw_url or "").strip()
    if not text:
        return {
            "domain": "",
            "normalized_hostname": "",
            "domain_features": {},
            "suspicious_indicators": [],
            "indicator_count": 0,
            "domain_analysis_status": "not_applicable",
            "domain_risk_level": "info",
            "summary": "No URL provided for domain intelligence analysis.",
        }

    feats = (
        extracted_features
        if extracted_features is not None
        else extract_url_features(text)
    )

    if not feats.get("is_parseable", False):
        return {
            "domain": "",
            "normalized_hostname": "",
            "domain_features": {},
            "suspicious_indicators": [
                _make_indicator(
                    "Unparseable Hostname",
                    "moderate",
                    str(feats.get("parse_error") or "URL hostname could not be parsed cleanly."),
                )
            ],
            "indicator_count": 1,
            "domain_analysis_status": "invalid_url",
            "domain_risk_level": "moderate",
            "summary": "Domain intelligence could not parse a valid hostname from this input.",
        }

    basic = feats.get("basic_features") or {}
    sec = feats.get("security_features") or {}
    dom = feats.get("domain_features") or {}
    struct = feats.get("structure_features") or {}
    brand = dom.get("brand_impersonation") or {}

    hostname = str(dom.get("hostname") or "").lower().rstrip(".")
    registered_domain = str(dom.get("registered_domain") or hostname)
    subdomain = str(dom.get("subdomain") or "")
    public_suffix = str(dom.get("public_suffix") or "")

    domain_features: Dict[str, object] = {
        "hostname": hostname,
        "subdomain": subdomain,
        "subdomain_count": int(basic.get("subdomain_count", 0)),
        "registered_domain": registered_domain,
        "public_suffix": public_suffix,
        "domain_length": len(registered_domain),
        "hostname_length": len(hostname),
        "dot_count": int(basic.get("dot_count", 0)),
        "hyphen_count": int(basic.get("hyphen_count", 0)),
        "digit_count": int(basic.get("domain_digit_count", 0)),
        "domain_digit_ratio": float(struct.get("domain_digit_ratio", 0.0)),
        "domain_entropy": float(sec.get("domain_entropy", 0.0)),
        "max_consonant_run": int(struct.get("max_consonant_run", 0)),
        "is_ip_address": bool(sec.get("is_ip_address", False)),
        "ip_version": sec.get("ip_version"),
        "is_private_or_local": bool(dom.get("is_private_or_local", False)),
        "is_punycode": bool(sec.get("is_punycode", False)),
        "is_shortener": bool(sec.get("is_shortener", False)),
        "uses_https": bool(sec.get("uses_https", False)),
        "has_www_prefix": bool(struct.get("has_www_prefix", False)),
        "has_suspicious_tld": bool(struct.get("has_suspicious_tld", False)),
        "is_institutional_tld": bool(struct.get("is_institutional_tld", False)),
        "has_suspicious_path_or_query": bool(struct.get("has_suspicious_path_or_query", False)),
        "brand_impersonation_detected": bool(brand.get("detected", False)),
        "suspected_brands": list(brand.get("suspected_brands") or []),
    }

    indicators: List[Dict[str, str]] = []

    if domain_features["is_ip_address"]:
        ip_label = domain_features["ip_version"] or "IP"
        indicators.append(
            _make_indicator(
                "IP-Based Destination",
                "moderate",
                f"Hostname is a direct {ip_label} address ({hostname}) instead of a registered domain name.",
            )
        )

    if domain_features["is_private_or_local"]:
        indicators.append(
            _make_indicator(
                "Local / Private Network Host",
                "high",
                f"Host '{hostname}' refers to localhost or a private/loopback network address.",
            )
        )

    if domain_features["is_punycode"]:
        indicators.append(
            _make_indicator(
                "Punycode / IDN Hostname",
                "moderate",
                f"Hostname '{hostname}' contains 'xn--' punycode encoding, which can mask look-alike characters.",
            )
        )

    if domain_features["is_shortener"]:
        indicators.append(
            _make_indicator(
                "URL Shortening Service",
                "moderate",
                f"'{registered_domain}' is a known URL shortener that conceals the final destination domain.",
            )
        )

    if domain_features["hostname_length"] > 40:
        indicators.append(
            _make_indicator(
                "Unusually Long Hostname",
                "low",
                f"Hostname is {domain_features['hostname_length']} characters long (heuristic threshold: 40).",
            )
        )

    if domain_features["subdomain_count"] >= 3 and not domain_features["is_institutional_tld"]:
        indicators.append(
            _make_indicator(
                "Multiple Subdomain Levels",
                "low",
                f"Hostname uses {domain_features['subdomain_count']} subdomain levels ('{subdomain}'). Verify the registered domain '{registered_domain}'.",
            )
        )

    if domain_features["hyphen_count"] >= 2:
        indicators.append(
            _make_indicator(
                "Excessive Hyphens in Hostname",
                "low",
                f"Hostname contains {domain_features['hyphen_count']} hyphens, which sometimes appears in spoofed domain names.",
            )
        )

    if domain_features["domain_digit_ratio"] >= 0.35 and domain_features["digit_count"] >= 3:
        indicators.append(
            _make_indicator(
                "High Digit Ratio in Domain",
                "low",
                f"Digits make up {domain_features['domain_digit_ratio'] * 100:.0f}% of the domain label ({domain_features['digit_count']} digits).",
            )
        )

    if domain_features["max_consonant_run"] >= 6 and not domain_features["is_institutional_tld"]:
        indicators.append(
            _make_indicator(
                "Complex / Consonant-Heavy Domain",
                "low",
                f"Domain label has {domain_features['max_consonant_run']} consecutive consonants, a pattern sometimes seen in auto-generated domains.",
            )
        )

    if domain_features["has_suspicious_tld"]:
        indicators.append(
            _make_indicator(
                "Commonly Abused TLD Notice",
                "low",
                f"Public suffix '.{public_suffix}' appears frequently in low-cost disposable registrations. Naming alone does not confirm malicious intent.",
            )
        )

    if not domain_features["uses_https"]:
        indicators.append(
            _make_indicator(
                "Non-HTTPS Scheme",
                "low",
                "URL does not explicitly use HTTPS encryption.",
            )
        )

    if domain_features["has_suspicious_path_or_query"] and int(basic.get("path_segment_count", 0)) > 0:
        indicators.append(
            _make_indicator(
                "Unusual Path or Query Structure",
                "low",
                "Path or query includes redirect, auth-token, or executable file patterns.",
            )
        )

    if domain_features["brand_impersonation_detected"]:
        for match in domain_features["suspected_brands"]:
            indicators.append(
                _make_indicator(
                    f"Brand Naming Pattern ({str(match.get('brand', '')).title()})",
                    "high" if match.get("match_type") in ("homoglyph_substitution", "typosquatting_similarity", "subdomain_brand_abuse", "compound_domain") else "low",
                    str(match.get("detail", "Domain resembles a known brand name outside its official domain.")),
                )
            )

    high_cnt = sum(1 for i in indicators if i["severity"] == "high")
    mod_cnt = sum(1 for i in indicators if i["severity"] == "moderate")

    if high_cnt > 0:
        risk_level = "high"
    elif mod_cnt > 0 or len(indicators) >= 3:
        risk_level = "moderate"
    else:
        risk_level = "low"

    if not indicators:
        summary = (
            f"Offline domain inspection of '{hostname}' found no notable naming anomalies. "
            "Domain naming alone cannot guarantee a website is safe or malicious."
        )
    else:
        summary = (
            f"Observed {len(indicators)} domain/hostname indicator(s) for '{hostname}'. "
            "These are heuristic observations only — a domain cannot be proven malicious from its name alone."
        )

    return {
        "domain": registered_domain,
        "normalized_hostname": hostname,
        "domain_features": domain_features,
        "suspicious_indicators": indicators,
        "indicator_count": len(indicators),
        "domain_analysis_status": "completed",
        "domain_risk_level": risk_level,
        "summary": summary,
    }
