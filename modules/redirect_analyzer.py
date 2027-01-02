"""Safe URL Redirect Analyzer Module (Day 6).

Performs strictly controlled, SSRF-hardened hop-by-hop redirect inspection
without executing JavaScript or downloading arbitrary file bodies.

Security controls implemented:
    - HTTP and HTTPS schemes only
    - Strict request timeout (default 4 seconds per hop)
    - Maximum redirect hops cap (default 5 hops)
    - Streaming response size cap (default 16 KB, body never saved/executed)
    - Pre-flight hostname validation & DNS resolution on EVERY hop before connecting
    - Blocks localhost, private/RFC1918 IPs, loopback, link-local, multicast,
      reserved/unspecified ranges, IPv4-mapped IPv6 private addresses, and
      known cloud metadata endpoints (e.g., 169.254.169.254, metadata.google.internal)
    - Unreachable sites or timeouts are NOT treated as automatically malicious

DNS rebinding note:
    Resolving and validating every IP immediately before each hop substantially
    reduces SSRF and DNS rebinding risk. In production deployments, an outbound
    egress firewall/proxy enforcing IP pinning provides an additional layer.
"""

import ipaddress
import socket
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlsplit

import requests

from modules.url_feature_extractor import KNOWN_SHORTENERS

DEFAULT_TIMEOUT_SECONDS = 4.0
MAX_REDIRECT_HOPS = 5
MAX_RESPONSE_BYTES = 16384  # 16 KB cap
REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}

BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
}

BLOCKED_HOSTNAME_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")

USER_AGENT = "QCRCL-SafeRedirectCheck/1.0 (+academic-project-no-js)"


def _default_dns_resolver(hostname: str, port: int) -> List[str]:
    """Resolve hostname to all IPv4/IPv6 addresses via stdlib socket.getaddrinfo."""
    infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    ips: List[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr and isinstance(sockaddr[0], str):
            ip_str = sockaddr[0].split("%", 1)[0]
            if ip_str not in ips:
                ips.append(ip_str)
    return ips


def _is_unsafe_ip(ip_str: str) -> Tuple[bool, str]:
    """Return (is_unsafe, reason) for an IPv4 or IPv6 address string."""
    try:
        ip_obj = ipaddress.ip_address(ip_str.strip("[]"))
    except ValueError:
        return True, f"Invalid IP address '{ip_str}'."

    # Unwrap IPv4-mapped IPv6 addresses (e.g., ::ffff:127.0.0.1).
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped

    if ip_obj.is_loopback:
        return True, f"Blocked loopback address ({ip_obj})."
    if ip_obj.is_link_local:
        return True, f"Blocked link-local / metadata address ({ip_obj})."
    if ip_obj.is_private:
        return True, f"Blocked private/internal network address ({ip_obj})."
    if ip_obj.is_multicast:
        return True, f"Blocked multicast address ({ip_obj})."
    if ip_obj.is_reserved:
        return True, f"Blocked reserved address ({ip_obj})."
    if ip_obj.is_unspecified:
        return True, f"Blocked unspecified address ({ip_obj})."
    if not ip_obj.is_global:
        return True, f"Blocked non-global address ({ip_obj})."

    # Explicit cloud metadata guard (AWS/Azure/GCP link-local).
    if str(ip_obj) in ("169.254.169.254", "100.100.100.200", "fd00:ec2::254"):
        return True, f"Blocked cloud metadata endpoint ({ip_obj})."

    return False, ""


def validate_safe_target_url(
    url: str,
    dns_resolver: Callable[[str, int], List[str]] = _default_dns_resolver,
) -> Tuple[bool, Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Validate that a target URL is safe to probe (scheme, hostname, DNS IPs).

    Returns:
        Tuple of (is_safe, normalized_scheme, normalized_hostname, block_reason, status_hint).
    """
    text = (url or "").strip()
    if not text:
        return False, None, None, "URL is empty.", "invalid_url"

    # Reject ASCII control characters / CRLF / null bytes before parsing or probing.
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        return (
            False,
            None,
            None,
            "URL contains invalid control characters and was blocked for safety.",
            "blocked_for_safety",
        )

    try:
        parsed = urlsplit(text)
        port = parsed.port
    except ValueError:
        return False, None, None, "URL syntax or port number is invalid.", "invalid_url"

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return (
            False,
            scheme or None,
            None,
            f"Unsupported scheme '{scheme or 'none'}'. Only HTTP and HTTPS are permitted.",
            "blocked_for_safety",
        )

    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        return False, scheme, None, "URL is missing a hostname.", "invalid_url"

    if hostname in BLOCKED_HOSTNAMES or hostname.endswith(BLOCKED_HOSTNAME_SUFFIXES):
        return (
            False,
            scheme,
            hostname,
            f"Blocked local or internal hostname '{hostname}' for safety.",
            "blocked_for_safety",
        )

    # Check if hostname itself is a literal IP address.
    try:
        ipaddress.ip_address(hostname.strip("[]"))
        is_literal_ip = True
    except ValueError:
        is_literal_ip = False

    if is_literal_ip:
        unsafe, reason = _is_unsafe_ip(hostname)
        if unsafe:
            return False, scheme, hostname, reason, "blocked_for_safety"
        return True, scheme, hostname, None, None

    # Resolve DNS and validate EVERY returned IP before allowing any connection.
    effective_port = port if port is not None else (443 if scheme == "https" else 80)
    try:
        resolved_ips = dns_resolver(hostname, effective_port)
    except (socket.gaierror, OSError):
        return (
            False,
            scheme,
            hostname,
            f"Could not resolve hostname '{hostname}' (DNS lookup failed).",
            "unreachable",
        )

    if not resolved_ips:
        return (
            False,
            scheme,
            hostname,
            f"Hostname '{hostname}' resolved to no IP addresses.",
            "unreachable",
        )

    for ip_str in resolved_ips:
        unsafe, reason = _is_unsafe_ip(ip_str)
        if unsafe:
            return (
                False,
                scheme,
                hostname,
                f"Hostname '{hostname}' resolved to unsafe target: {reason}",
                "blocked_for_safety",
            )

    return True, scheme, hostname, None, None


def _default_http_requester(
    method: str,
    url: str,
    timeout: float,
    max_bytes: int,
) -> Dict[str, object]:
    """Perform one safe non-redirecting HTTP request with strict timeout and byte cap."""
    headers = {"User-Agent": USER_AGENT, "Accept": "text/html,*/*;q=0.1"}
    with requests.request(
        method=method,
        url=url,
        headers=headers,
        timeout=timeout,
        allow_redirects=False,
        stream=True,
    ) as resp:
        # Read at most max_bytes (never save, parse, or execute response body).
        if method.upper() == "GET":
            bytes_read = 0
            for chunk in resp.iter_content(chunk_size=4096):
                bytes_read += len(chunk)
                if bytes_read >= max_bytes:
                    break
        location = resp.headers.get("Location")
        return {
            "status_code": int(resp.status_code),
            "location": location.strip() if isinstance(location, str) else None,
        }


def _registered_shortener_check(hostname: str) -> bool:
    h = (hostname or "").lower().strip(".")
    if h.startswith("www."):
        h = h[4:]
    return h in KNOWN_SHORTENERS


def _make_indicator(name: str, severity: str, detail: str) -> Dict[str, str]:
    return {"name": name, "severity": severity, "detail": detail}


def _disabled_result(raw_url: str, reason: str) -> Dict[str, object]:
    try:
        parsed = urlsplit(raw_url or "")
        orig_host = (parsed.hostname or "").lower().rstrip(".")
    except ValueError:
        orig_host = ""
    return {
        "status": "disabled",
        "status_label": "Not Run (Offline Mode)",
        "enabled": False,
        "original_url": raw_url or "",
        "original_hostname": orig_host,
        "final_url": None,
        "final_hostname": None,
        "redirects_detected": False,
        "redirect_count": 0,
        "excessive_redirects": False,
        "hostname_changed": False,
        "shortener_redirect_detected": False,
        "https_downgrade": False,
        "redirect_chain": [],
        "indicators": [],
        "summary": reason,
        "error": None,
    }


def analyze_redirects(
    raw_url: str,
    enabled: bool = True,
    max_hops: int = MAX_REDIRECT_HOPS,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_bytes: int = MAX_RESPONSE_BYTES,
    dns_resolver: Callable[[str, int], List[str]] = _default_dns_resolver,
    http_requester: Callable[[str, str, float, int], Dict[str, object]] = _default_http_requester,
) -> Dict[str, object]:
    """Safely trace HTTP/HTTPS redirects hop-by-hop with strict SSRF protections.

    Args:
        raw_url: Starting URL string decoded from QR code.
        enabled: When False, returns a clean 'disabled' offline status without networking.
        max_hops: Maximum number of redirect hops allowed before halting.
        timeout: Timeout in seconds per request.
        max_bytes: Maximum bytes read if falling back to streaming GET.
        dns_resolver: Injectable resolver for unit testing.
        http_requester: Injectable HTTP requester for mocked unit testing.

    Returns:
        Structured dictionary describing redirect chain, hostname changes,
        HTTPS downgrade warnings, and analysis status.
    """
    # Enforce safe operational bounds even if a caller passes extreme values.
    max_hops = max(0, min(int(max_hops), 10))
    timeout = max(0.5, min(float(timeout), 10.0))
    max_bytes = max(1024, min(int(max_bytes), 1_048_576))

    text = (raw_url or "").strip()
    if not enabled:
        return _disabled_result(
            text,
            "Redirect inspection is opt-in and was skipped to keep this scan fully offline.",
        )

    is_safe, orig_scheme, orig_host, block_reason, status_hint = validate_safe_target_url(
        text, dns_resolver=dns_resolver
    )
    if not is_safe:
        status = status_hint or "blocked_for_safety"
        if status == "unreachable":
            label = "Destination unreachable"
            summary = (
                f"{block_reason} An unreachable website is not automatically considered malicious."
            )
        elif status == "invalid_url":
            label = "Invalid URL"
            summary = block_reason or "URL is invalid and cannot be inspected."
        else:
            label = "Analysis unavailable or blocked for safety"
            summary = f"{block_reason} Unsafe destinations are never contacted."

        return {
            "status": status,
            "status_label": label,
            "enabled": True,
            "original_url": text,
            "original_hostname": orig_host or "",
            "final_url": None,
            "final_hostname": None,
            "redirects_detected": False,
            "redirect_count": 0,
            "excessive_redirects": False,
            "hostname_changed": False,
            "shortener_redirect_detected": False,
            "https_downgrade": False,
            "redirect_chain": [],
            "indicators": (
                [_make_indicator("Unsafe Redirect Target Blocked", "high", block_reason or "Blocked for safety.")]
                if status == "blocked_for_safety"
                else []
            ),
            "summary": summary,
            "error": block_reason,
        }

    chain: List[Dict[str, object]] = []
    indicators: List[Dict[str, str]] = []
    current_url = text
    current_scheme = orig_scheme or "http"
    current_host = orig_host or ""
    final_url = current_url
    final_host = current_host
    https_downgrade = False
    excessive_redirects = False
    redirect_count = 0
    seen_urls = {current_url}
    final_status = "no_redirect"
    status_label = "No Redirect Detected"
    error_msg: Optional[str] = None

    for hop_index in range(max_hops + 1):
        try:
            resp = http_requester("HEAD", current_url, timeout, max_bytes)
            status_code = int(resp.get("status_code", 0))
            location = resp.get("location")
            # Some servers block HEAD; retry once with capped streaming GET.
            if status_code in (403, 405, 501):
                resp = http_requester("GET", current_url, timeout, max_bytes)
                status_code = int(resp.get("status_code", 0))
                location = resp.get("location")
        except requests.exceptions.Timeout:
            final_status = "timeout"
            status_label = "Analysis timed out"
            error_msg = f"Request to '{current_host}' timed out after {timeout:.1f}s."
            break
        except requests.exceptions.RequestException as exc:
            final_status = "unreachable"
            status_label = "Destination unreachable"
            error_msg = f"Could not reach '{current_host}': {type(exc).__name__}."
            break
        except Exception as exc:
            final_status = "error"
            status_label = "Analysis unavailable or blocked for safety"
            error_msg = f"Redirect inspection error on '{current_host}': {type(exc).__name__}."
            break

        chain.append(
            {
                "hop": hop_index,
                "url": current_url,
                "hostname": current_host,
                "scheme": current_scheme,
                "status_code": status_code,
                "location": location if status_code in REDIRECT_STATUS_CODES else None,
            }
        )

        # Terminal (non-redirect) response.
        if status_code not in REDIRECT_STATUS_CODES or not location:
            final_url = current_url
            final_host = current_host
            final_status = "completed" if redirect_count > 0 else "no_redirect"
            status_label = "Redirects Detected" if redirect_count > 0 else "No Redirect Detected"
            break

        # Enforce hop limit.
        if redirect_count >= max_hops:
            excessive_redirects = True
            final_url = current_url
            final_host = current_host
            final_status = "completed"
            status_label = "Excessive Redirects Halted"
            indicators.append(
                _make_indicator(
                    "Excessive Redirect Chain",
                    "moderate",
                    f"Stopped after reaching the maximum limit of {max_hops} redirect hop(s).",
                )
            )
            break

        next_url = urljoin(current_url, location)

        # Loop protection.
        if next_url in seen_urls:
            excessive_redirects = True
            final_url = next_url
            final_status = "completed"
            status_label = "Redirect Loop Detected"
            indicators.append(
                _make_indicator(
                    "Redirect Loop Detected",
                    "moderate",
                    "The destination redirected back to a previously visited URL.",
                )
            )
            break

        # Validate the next hop BEFORE connecting!
        hop_safe, next_scheme, next_host, hop_reason, hop_hint = validate_safe_target_url(
            next_url, dns_resolver=dns_resolver
        )
        if not hop_safe:
            final_url = next_url
            final_host = next_host or ""
            final_status = hop_hint or "blocked_for_safety"
            status_label = "Analysis unavailable or blocked for safety"
            error_msg = hop_reason
            indicators.append(
                _make_indicator(
                    "Unsafe Redirect Hop Blocked",
                    "high",
                    f"Halted redirect hop to '{next_url}': {hop_reason}",
                )
            )
            break

        # Detect HTTPS -> HTTP downgrade.
        if current_scheme == "https" and next_scheme == "http":
            https_downgrade = True
            indicators.append(
                _make_indicator(
                    "HTTPS-to-HTTP Downgrade",
                    "high",
                    f"Redirect downgraded transport encryption from HTTPS ({current_host}) to plain HTTP ({next_host}).",
                )
            )

        redirect_count += 1
        seen_urls.add(next_url)
        current_url = next_url
        current_scheme = next_scheme or "http"
        current_host = next_host or ""
        final_url = current_url
        final_host = current_host

    hostname_changed = bool(orig_host and final_host and orig_host != final_host)
    shortener_redirect = bool(
        orig_host and _registered_shortener_check(orig_host) and redirect_count > 0 and hostname_changed
    )

    if hostname_changed:
        indicators.append(
            _make_indicator(
                "Destination Hostname Changed",
                "moderate",
                f"Hostname changed during redirection from '{orig_host}' to '{final_host}'.",
            )
        )

    if shortener_redirect:
        indicators.append(
            _make_indicator(
                "Shortened URL Redirected",
                "moderate",
                f"Shortener '{orig_host}' redirected to a different destination host '{final_host}'.",
            )
        )

    if redirect_count >= 3 and not excessive_redirects:
        indicators.append(
            _make_indicator(
                "Multi-Hop Redirect Chain",
                "low",
                f"URL traversed {redirect_count} redirect hops before reaching '{final_host}'.",
            )
        )

    if final_status == "timeout":
        summary = f"{error_msg} A timeout does not automatically mean the website is malicious."
    elif final_status == "unreachable":
        summary = f"{error_msg} An unreachable website is not automatically considered malicious."
    elif final_status == "blocked_for_safety":
        summary = f"Redirect chain halted for safety: {error_msg}"
    elif redirect_count > 0:
        summary = (
            f"Detected {redirect_count} redirect hop(s) from '{orig_host}' to '{final_host}'."
        )
    else:
        summary = f"No redirects observed for '{orig_host}'."

    return {
        "status": final_status,
        "status_label": status_label,
        "enabled": True,
        "original_url": text,
        "original_hostname": orig_host or "",
        "final_url": final_url,
        "final_hostname": final_host,
        "redirects_detected": redirect_count > 0,
        "redirect_count": redirect_count,
        "excessive_redirects": excessive_redirects,
        "hostname_changed": hostname_changed,
        "shortener_redirect_detected": shortener_redirect,
        "https_downgrade": https_downgrade,
        "redirect_chain": chain,
        "indicators": indicators,
        "summary": summary,
        "error": error_msg,
    }
