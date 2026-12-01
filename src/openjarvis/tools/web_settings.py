"""Persistent web settings, region presets, proxy validation, and Online/Offline control plane.

Persists global settings atomically in ``<OPENJARVIS_HOME>/web_settings.json``
(default ``.assistant/web_settings.json``) and reads per-agent ``offline_only``
flags from ``AgentManager``'s SQLite database (``.assistant/agents.db``) with a
short TTL cache invalidated immediately on writes.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import sqlite3
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional
from urllib.parse import urlparse, urlunparse

from openjarvis.core.paths import get_config_dir

logger = logging.getLogger(__name__)

# All network-capable web and browser tools omitted when Offline is active.
ONLINE_WEB_TOOLS: frozenset[str] = frozenset(
    {
        "web_search",
        "web_fetch",
        "save_web_page",
        "browser_navigate",
        "browser_click",
        "browser_type",
        "browser_screenshot",
        "browser_extract",
        "browser_axtree",
    }
)

# Unified region presets mapping UI labels, SearXNG language, ddgs region, and Camoufox locale.
REGION_PRESETS: Dict[str, Dict[str, str]] = {
    "in-en": {
        "key": "in-en",
        "label": "India (Default)",
        "searxng_language": "en-IN",
        "ddgs_region": "in-en",
        "browser_locale": "en-IN",
    },
    "global": {
        "key": "global",
        "label": "Global / Worldwide",
        "searxng_language": "all",
        "ddgs_region": "wt-wt",
        "browser_locale": "en-US",
    },
    "us-en": {
        "key": "us-en",
        "label": "United States",
        "searxng_language": "en-US",
        "ddgs_region": "us-en",
        "browser_locale": "en-US",
    },
    "uk-en": {
        "key": "uk-en",
        "label": "United Kingdom",
        "searxng_language": "en-GB",
        "ddgs_region": "uk-en",
        "browser_locale": "en-GB",
    },
    "de-de": {
        "key": "de-de",
        "label": "Germany (German)",
        "searxng_language": "de-DE",
        "ddgs_region": "de-de",
        "browser_locale": "de-DE",
    },
    "jp-jp": {
        "key": "jp-jp",
        "label": "Japan (Japanese)",
        "searxng_language": "ja-JP",
        "ddgs_region": "jp-jp",
        "browser_locale": "ja-JP",
    },
    "sg-en": {
        "key": "sg-en",
        "label": "Singapore",
        "searxng_language": "en-SG",
        "ddgs_region": "sg-en",
        "browser_locale": "en-SG",
    },
    "au-en": {
        "key": "au-en",
        "label": "Australia",
        "searxng_language": "en-AU",
        "ddgs_region": "au-en",
        "browser_locale": "en-AU",
    },
    "ca-en": {
        "key": "ca-en",
        "label": "Canada",
        "searxng_language": "en-CA",
        "ddgs_region": "ca-en",
        "browser_locale": "en-CA",
    },
}

_ALLOWED_PROXY_SCHEMES = frozenset({"http", "https", "socks5", "socks5h"})
_PROXY_BLOCKED_HOSTS = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
        "metadata.google.com",
        "100.100.100.200",
    }
)
_PROXY_BLOCKED_NETWORKS = (
    ipaddress.ip_network("169.254.0.0/16"),  # link-local / cloud metadata
    ipaddress.ip_network("fe80::/10"),  # IPv6 link-local
)
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})
_DOMAIN_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


@dataclass
class WebSettings:
    """Global web access and search configuration."""

    online_enabled: bool = True
    default_region: str = "in-en"
    blocked_domains: List[str] = field(default_factory=list)
    proxy_url: Optional[str] = None

    def to_dict(self, *, mask_proxy: bool = False) -> Dict[str, Any]:
        data = asdict(self)
        if mask_proxy:
            data["proxy_url"] = mask_proxy_url(self.proxy_url)
        return data


def normalize_domain(raw: str) -> Optional[str]:
    """Normalize a domain entry to a bare lowercase hostname, or ``None`` if invalid.

    Strips schemes (``http://``, ``https://``), wildcards (``*.``, ``*``),
    ``www.``, paths, query strings, fragments, and ports.
    """
    if not isinstance(raw, str):
        return None
    val = raw.strip().lower()
    if not val:
        return None
    if "://" in val:
        parsed = urlparse(val)
        val = (parsed.hostname or "").lower()
    else:
        # Strip leading wildcards before parsing path/port
        val = val.lstrip("*.")
        val = val.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
        if ":" in val and not val.startswith("["):
            val = val.split(":", 1)[0]
    val = val.strip().strip(".")
    if val.startswith("www."):
        val = val[4:]
    if not val or "." not in val or len(val) > 253:
        return None
    labels = val.split(".")
    if any(not _DOMAIN_LABEL_RE.match(label) for label in labels):
        return None
    return val


def normalize_domain_list(domains: Optional[List[str]]) -> List[str]:
    """Normalize, deduplicate, and preserve order of a domain list."""
    if not domains:
        return []
    seen: set[str] = set()
    out: List[str] = []
    for raw in domains:
        norm = normalize_domain(raw)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def host_matches_domain(host: str, domain: str) -> bool:
    """Return True if *host* equals *domain* or is a subdomain of *domain*."""
    h = (host or "").strip().lower().rstrip(".")
    if h.startswith("www."):
        h = h[4:]
    d = (domain or "").strip().lower().rstrip(".")
    if d.startswith("www."):
        d = d[4:]
    if not h or not d:
        return False
    return h == d or h.endswith("." + d)


def find_blocked_domain(url: str, blocked_domains: List[str]) -> Optional[str]:
    """Return the matching blocked domain if *url*'s host is blocked, else ``None``."""
    if not blocked_domains or not url:
        return None
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return None
    for domain in blocked_domains:
        if host_matches_domain(host, domain):
            return domain
    return None


def is_local_url(url: str) -> bool:
    """Return True if *url* targets loopback (``127.0.0.1``, ``localhost``, ``::1``)."""
    host = (urlparse(url or "").hostname or "").lower()
    if host in _LOCAL_HOSTS:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_proxy_url(url: Optional[str]) -> Optional[str]:
    """Validate an optional outbound proxy URL.

    Allows ``http``, ``https``, ``socks5``, ``socks5h`` and permits local/LAN
    proxy hosts (e.g. ``127.0.0.1``, ``localhost``, ``::1``, RFC1918) while
    rejecting missing/invalid hosts, bad ports, and cloud metadata / link-local
    addresses (``169.254.0.0/16``, ``fe80::/10``, ``metadata.google.*``,
    ``100.100.100.200``).
    """
    if url is None:
        return None
    if not isinstance(url, str):
        raise ValueError("Proxy URL must be a string")
    cleaned = url.strip()
    if not cleaned:
        return None

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in _ALLOWED_PROXY_SCHEMES:
        raise ValueError(
            f"Unsupported proxy scheme '{scheme or '<missing>'}'. "
            "Allowed schemes: http, https, socks5, socks5h."
        )
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise ValueError("Proxy URL must include a hostname.")

    # Accessing parsed.port raises ValueError on invalid/out-of-range ports
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid proxy port: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("Proxy port must be between 1 and 65535.")

    if hostname in _PROXY_BLOCKED_HOSTS:
        raise ValueError(
            f"Proxy host '{hostname}' is blocked (cloud metadata endpoint)."
        )

    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        ip = None

    if ip is not None:
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if str(ip) in _PROXY_BLOCKED_HOSTS:
            raise ValueError(
                f"Proxy host '{hostname}' is blocked (cloud metadata endpoint)."
            )
        for net in _PROXY_BLOCKED_NETWORKS:
            if ip in net:
                raise ValueError(
                    f"Proxy IP '{hostname}' is in a blocked link-local/metadata range."
                )

    return cleaned


def mask_proxy_url(url: Optional[str]) -> Optional[str]:
    """Mask password credentials in *url* before returning to UI or logs."""
    if not url:
        return None
    try:
        parsed = urlparse(url)
    except Exception:
        return "***"
    if not parsed.username and not parsed.password:
        return url
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port_part = f":{parsed.port}" if parsed.port else ""
    if parsed.username and parsed.password is not None:
        netloc = f"{parsed.username}:***@{host}{port_part}"
    elif parsed.username:
        netloc = f"{parsed.username}@{host}{port_part}"
    else:
        netloc = f":***@{host}{port_part}"
    return urlunparse(
        (
            parsed.scheme,
            netloc,
            parsed.path,
            parsed.params,
            parsed.query,
            parsed.fragment,
        )
    )


def get_region_preset(region: Optional[str]) -> Dict[str, str]:
    """Return the unified region preset dict, defaulting to ``in-en``."""
    key = (region or "").strip().lower()
    if key in REGION_PRESETS:
        return REGION_PRESETS[key]
    return REGION_PRESETS["in-en"]


# ---------------------------------------------------------------------------
# Atomic Persistence + Listener Registry
# ---------------------------------------------------------------------------

SettingsListener = Callable[[WebSettings, WebSettings], None]

if "_SETTINGS_LOCK" not in globals():
    _SETTINGS_LOCK = threading.RLock()
    _CACHED_SETTINGS: Optional[WebSettings] = None
    _CACHED_PATH: Optional[Path] = None
    _CACHED_MTIME_NS: int = -1
    _LISTENERS: List[SettingsListener] = []
    # Short-TTL cache for per-agent offline_only lookups from agents.db
    _AGENT_OFFLINE_CACHE: Dict[str, tuple[bool, float]] = {}

_AGENT_OFFLINE_TTL_S = 1.0


def _settings_path() -> Path:
    return get_config_dir() / "web_settings.json"


def register_settings_listener(callback: SettingsListener) -> None:
    """Register ``callback(old_settings, new_settings)`` fired on setting updates."""
    with _SETTINGS_LOCK:
        if callback not in _LISTENERS:
            _LISTENERS.append(callback)


def invalidate_agent_offline_cache(agent_id: Optional[str] = None) -> None:
    """Invalidate cached per-agent ``offline_only`` status immediately."""
    with _SETTINGS_LOCK:
        if agent_id is None:
            _AGENT_OFFLINE_CACHE.clear()
        else:
            _AGENT_OFFLINE_CACHE.pop(agent_id, None)


def reset_web_settings_cache() -> None:
    """Clear in-memory settings cache (used by tests when changing OPENJARVIS_HOME)."""
    global _CACHED_SETTINGS, _CACHED_PATH, _CACHED_MTIME_NS
    with _SETTINGS_LOCK:
        _CACHED_SETTINGS = None
        _CACHED_PATH = None
        _CACHED_MTIME_NS = -1
        _AGENT_OFFLINE_CACHE.clear()


def _load_settings_from_disk(path: Path) -> WebSettings:
    if not path.is_file():
        return WebSettings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return WebSettings()
        online = bool(raw.get("online_enabled", True))
        region = str(raw.get("default_region", "in-en")).strip().lower()
        if region not in REGION_PRESETS:
            region = "in-en"
        blocked = normalize_domain_list(raw.get("blocked_domains"))
        proxy_raw = raw.get("proxy_url")
        try:
            proxy = validate_proxy_url(proxy_raw) if proxy_raw else None
        except ValueError:
            proxy = None
        return WebSettings(
            online_enabled=online,
            default_region=region,
            blocked_domains=blocked,
            proxy_url=proxy,
        )
    except Exception:
        logger.debug("Failed to parse %s; using defaults", path, exc_info=True)
        return WebSettings()


def get_web_settings() -> WebSettings:
    """Return the current ``WebSettings``, reloading automatically if file changed."""
    global _CACHED_SETTINGS, _CACHED_PATH, _CACHED_MTIME_NS
    path = _settings_path()
    with _SETTINGS_LOCK:
        try:
            mtime_ns = path.stat().st_mtime_ns if path.is_file() else -1
        except OSError:
            mtime_ns = -1

        if (
            _CACHED_SETTINGS is not None
            and _CACHED_PATH == path
            and _CACHED_MTIME_NS == mtime_ns
        ):
            return WebSettings(
                online_enabled=_CACHED_SETTINGS.online_enabled,
                default_region=_CACHED_SETTINGS.default_region,
                blocked_domains=list(_CACHED_SETTINGS.blocked_domains),
                proxy_url=_CACHED_SETTINGS.proxy_url,
            )

        loaded = _load_settings_from_disk(path)
        _CACHED_SETTINGS = loaded
        _CACHED_PATH = path
        _CACHED_MTIME_NS = mtime_ns
        return WebSettings(
            online_enabled=loaded.online_enabled,
            default_region=loaded.default_region,
            blocked_domains=list(loaded.blocked_domains),
            proxy_url=loaded.proxy_url,
        )


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=".web_settings.", suffix=".tmp"
    )
    try:
        if os.name == "posix":
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
        if os.name == "posix":
            os.chmod(path, 0o600)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def update_web_settings(
    *,
    online_enabled: Optional[bool] = None,
    default_region: Optional[str] = None,
    blocked_domains: Optional[List[str]] = None,
    proxy_url: Any = ...,
) -> WebSettings:
    """Validate, atomically persist, and broadcast updated global web settings."""
    global _CACHED_SETTINGS, _CACHED_PATH, _CACHED_MTIME_NS
    path = _settings_path()
    with _SETTINGS_LOCK:
        old = get_web_settings()
        new_online = (
            old.online_enabled if online_enabled is None else bool(online_enabled)
        )

        if default_region is not None:
            reg = str(default_region).strip().lower()
            if reg not in REGION_PRESETS:
                raise ValueError(
                    f"Unknown region '{default_region}'. "
                    f"Choose from: {', '.join(REGION_PRESETS)}."
                )
            new_region = reg
        else:
            new_region = old.default_region

        new_blocked = (
            list(old.blocked_domains)
            if blocked_domains is None
            else normalize_domain_list(blocked_domains)
        )

        if proxy_url is ...:
            new_proxy = old.proxy_url
        elif proxy_url is None or (
            isinstance(proxy_url, str) and not proxy_url.strip()
        ):
            new_proxy = None
        else:
            # Preserve stored secret if caller echoed the masked value unchanged
            if old.proxy_url and proxy_url == mask_proxy_url(old.proxy_url):
                new_proxy = old.proxy_url
            else:
                new_proxy = validate_proxy_url(proxy_url)

        updated = WebSettings(
            online_enabled=new_online,
            default_region=new_region,
            blocked_domains=new_blocked,
            proxy_url=new_proxy,
        )
        _atomic_write_json(path, updated.to_dict(mask_proxy=False))
        try:
            mtime_ns = path.stat().st_mtime_ns
        except OSError:
            mtime_ns = -1
        _CACHED_SETTINGS = updated
        _CACHED_PATH = path
        _CACHED_MTIME_NS = mtime_ns
        listeners = list(_LISTENERS)

    for cb in listeners:
        try:
            cb(old, updated)
        except Exception:
            logger.debug("Web settings listener error", exc_info=True)

    return WebSettings(
        online_enabled=updated.online_enabled,
        default_region=updated.default_region,
        blocked_domains=list(updated.blocked_domains),
        proxy_url=updated.proxy_url,
    )


def _is_agent_offline_only(agent_id: str) -> bool:
    """Read ``managed_agents.config_json['offline_only']`` with a short TTL cache."""
    if not agent_id:
        return False
    now = time.monotonic()
    with _SETTINGS_LOCK:
        cached = _AGENT_OFFLINE_CACHE.get(agent_id)
        if cached is not None and (now - cached[1]) < _AGENT_OFFLINE_TTL_S:
            return cached[0]

    db_path = get_config_dir() / "agents.db"
    offline_only = False
    if db_path.is_file():
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(str(db_path), timeout=2.0)
            row = conn.execute(
                "SELECT config_json FROM managed_agents WHERE id = ?",
                (agent_id,),
            ).fetchone()
            if row and row[0]:
                cfg = json.loads(row[0])
                if isinstance(cfg, dict):
                    offline_only = bool(cfg.get("offline_only", False))
        except Exception:
            offline_only = False
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    with _SETTINGS_LOCK:
        _AGENT_OFFLINE_CACHE[agent_id] = (offline_only, now)
    return offline_only


def is_web_access_enabled(
    agent_id: Optional[str] = None,
    agent_config: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Return True iff global online mode is on AND the agent is not ``offline_only``."""
    settings = get_web_settings()
    if not settings.online_enabled:
        return False
    if agent_config is not None:
        if bool(agent_config.get("offline_only", False)):
            return False
        return True
    if agent_id:
        if _is_agent_offline_only(agent_id):
            return False
    return True


def should_hide_tool(
    tool_name: str,
    *,
    agent_id: Optional[str] = None,
    agent_config: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Return True if *tool_name* is an online tool and web access is disabled."""
    if tool_name not in ONLINE_WEB_TOOLS:
        return False
    return not is_web_access_enabled(agent_id=agent_id, agent_config=agent_config)


__all__ = [
    "ONLINE_WEB_TOOLS",
    "REGION_PRESETS",
    "WebSettings",
    "find_blocked_domain",
    "get_region_preset",
    "get_web_settings",
    "host_matches_domain",
    "invalidate_agent_offline_cache",
    "is_local_url",
    "is_web_access_enabled",
    "mask_proxy_url",
    "normalize_domain",
    "normalize_domain_list",
    "register_settings_listener",
    "reset_web_settings_cache",
    "should_hide_tool",
    "update_web_settings",
    "validate_proxy_url",
]
