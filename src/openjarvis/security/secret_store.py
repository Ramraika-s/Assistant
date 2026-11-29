"""OS keyring-backed secret storage with 0o600 file fallback for headless hosts.

On Fedora desktop sessions (GNOME Keyring / KWallet via SecretStorage / D-Bus),
OAuth tokens and client secrets are stored encrypted in the OS keyring rather
than plaintext JSON on disk.  Headless hosts or explicit ``OPENJARVIS_SECRET_STORE=file``
configurations fall back to ``0o600`` owner-only JSON files.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)
_SERVICE_NAME = "openjarvis"


def _keyring_available() -> bool:
    if os.environ.get("OPENJARVIS_SECRET_STORE", "auto").strip().lower() == "file":
        return False
    try:
        import keyring
        from keyring.backends import fail, null

        backend = keyring.get_keyring()
        if isinstance(backend, (fail.Keyring, null.Keyring)):
            return False
        return True
    except Exception:
        return False


class SecretStore:
    """Unified secret store backed by OS keyring with 0o600 file fallback."""

    def __init__(self, service: str = _SERVICE_NAME) -> None:
        self._service = service

    def save_json(self, key: str, payload: Dict[str, Any], fallback_path: Optional[Path] = None) -> None:
        raw = json.dumps(payload, indent=2)
        if _keyring_available():
            try:
                import keyring

                keyring.set_password(self._service, key, raw)
                if fallback_path and fallback_path.exists():
                    try:
                        fallback_path.unlink()
                    except OSError:
                        pass
                return
            except Exception as exc:
                logger.warning("Keyring write failed for %s (%s); falling back to 0o600 file", key, exc)

        if fallback_path is None:
            raise RuntimeError(f"Keyring unavailable and no fallback_path provided for '{key}'")
        from openjarvis.security.file_utils import secure_write_json

        secure_write_json(fallback_path, payload)

    def load_json(self, key: str, fallback_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
        if _keyring_available():
            try:
                import keyring

                raw = keyring.get_password(self._service, key)
                if raw:
                    return json.loads(raw)
            except Exception as exc:
                logger.debug("Keyring read failed for %s: %s", key, exc)

        if fallback_path and fallback_path.exists():
            try:
                return json.loads(fallback_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
        return None

    def delete(self, key: str, fallback_path: Optional[Path] = None) -> None:
        if _keyring_available():
            try:
                import keyring

                keyring.delete_password(self._service, key)
            except Exception:
                pass
        if fallback_path and fallback_path.exists():
            try:
                fallback_path.unlink()
            except OSError:
                pass


_DEFAULT_STORE = SecretStore()


def get_secret_store() -> SecretStore:
    return _DEFAULT_STORE


__all__ = ["SecretStore", "get_secret_store"]
