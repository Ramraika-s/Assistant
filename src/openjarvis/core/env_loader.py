"""Zero-dependency repo-root .env loader and permission checker."""

from __future__ import annotations

import logging
import os
import stat
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)
_LOADED = False


def find_repo_root(start: Optional[Path] = None) -> Path:
    """Locate the Assistant repository root (containing pyproject.toml or workspace/)."""
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "pyproject.toml").exists() or (candidate / "sensitive-paths.toml").exists():
            return candidate
    # Fallback relative to this source file: src/openjarvis/core/env_loader.py -> repo root
    src_root = Path(__file__).resolve().parents[3]
    if (src_root / "pyproject.toml").exists():
        return src_root
    return cur


def _strip_quotes(val: str) -> str:
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    return val


def load_repo_dotenv(repo_root: Optional[Path] = None, *, force: bool = False) -> Optional[Path]:
    """Load key=value pairs from ``<repo_root>/.env`` into ``os.environ``.

    Never overwrites variables already present in the shell environment.
    Warns if ``.env`` is readable by group/others on POSIX systems.
    """
    global _LOADED
    if _LOADED and not force:
        return None
    _LOADED = True

    root = repo_root or find_repo_root()
    env_path = root / ".env"

    # Ensure repo-local state directory (.assistant) has 0o700 if it exists
    state_dir = root / ".assistant"
    if state_dir.exists() and os.name == "posix":
        try:
            mode = stat.S_IMODE(state_dir.stat().st_mode)
            if mode & 0o077:
                os.chmod(state_dir, 0o700)
        except OSError:
            pass

    if not env_path.is_file():
        return None

    if os.name == "posix":
        try:
            mode = stat.S_IMODE(env_path.stat().st_mode)
            if mode & 0o077:
                logger.warning(
                    "Security warning: %s has permissions %o (should be 0600). "
                    "Run: chmod 600 %s",
                    env_path,
                    mode,
                    env_path,
                )
        except OSError:
            pass

    lines = env_path.read_text(encoding="utf-8", errors="replace").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        val_stripped = value.strip()
        if val_stripped and val_stripped[0] in ("'", '"'):
            quote = val_stripped[0]
            buf = val_stripped[1:]
            if buf.endswith(quote) and not buf.endswith(f"\\{quote}"):
                final_val = buf[:-1]
            else:
                parts = [buf]
                while i < len(lines):
                    next_line = lines[i]
                    i += 1
                    rstripped = next_line.rstrip()
                    if rstripped.endswith(quote) and not rstripped.endswith(f"\\{quote}"):
                        parts.append(rstripped[:-1])
                        break
                    parts.append(next_line)
                final_val = "\n".join(parts)
        else:
            final_val = _strip_quotes(value)
        if not key or key in os.environ:
            continue
        os.environ[key] = final_val

    return env_path


__all__ = ["find_repo_root", "load_repo_dotenv"]
