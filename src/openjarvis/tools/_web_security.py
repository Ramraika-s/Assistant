"""Security helpers for web search and web fetch: nonce delimiters & SSRF checks."""

from __future__ import annotations

import secrets
from typing import Optional
from urllib.parse import urlparse

from openjarvis.security.ssrf import check_ssrf

_ALLOWED_WEB_SCHEMES = frozenset({"http", "https"})


def _escape_attr(value: str) -> str:
    """Sanitize an XML-like attribute value so it cannot break tag structure."""
    return (
        (value or "")
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def wrap_untrusted_web_content(
    body: str,
    *,
    url: str = "",
    title: str = "",
    fetched_at: str = "",
    tier: str = "",
    mode: str = "",
    nonce: Optional[str] = None,
) -> str:
    """Wrap external web text in per-call random hex-nonce delimiters.

    Neutralizes any occurrence of the generated tag name inside *body* so
    attacker-controlled page text cannot forge a closing delimiter.
    Uses lowercase hex nonces only and never emits ``<|...|>`` or
    ```` ```system ```` patterns that could false-positive ``InjectionScanner``.
    """
    tag_nonce = (nonce or secrets.token_hex(6)).lower()
    # Keep strictly hex characters if a caller supplied a custom nonce in tests
    if not all(c in "0123456789abcdef" for c in tag_nonce):
        tag_nonce = secrets.token_hex(6)

    tag_name = f"untrusted_web_content_{tag_nonce}"
    safe_body = (body or "").replace(tag_name, "untrusted_web_content_redacted")

    attrs: list[str] = []
    if url:
        attrs.append(f'url="{_escape_attr(url)}"')
    if title:
        attrs.append(f'title="{_escape_attr(title)}"')
    if fetched_at:
        attrs.append(f'fetched_at="{_escape_attr(fetched_at)}"')
    if tier:
        attrs.append(f'tier="{_escape_attr(tier)}"')
    if mode:
        attrs.append(f'mode="{_escape_attr(mode)}"')

    attr_str = (" " + " ".join(attrs)) if attrs else ""
    return f"<{tag_name}{attr_str}>\n{safe_body}\n</{tag_name}>"


def ssrf_safe_check(url: str) -> Optional[str]:
    """Validate that *url* uses ``http``/``https`` and passes ``check_ssrf()``.

    Returns an error description string if blocked, or ``None`` if safe.
    """
    if not url or not isinstance(url, str):
        return "Empty or invalid URL"
    stripped = url.strip()
    parsed = urlparse(stripped)
    scheme = (parsed.scheme or "").lower()
    if scheme not in _ALLOWED_WEB_SCHEMES:
        return f"Blocked URL scheme '{scheme or '<missing>'}': only http and https are allowed"
    if not parsed.hostname:
        return "No hostname in URL"
    return check_ssrf(stripped)


__all__ = ["ssrf_safe_check", "wrap_untrusted_web_content"]
