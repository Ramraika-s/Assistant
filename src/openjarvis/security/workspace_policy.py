"""Model-aware workspace access policy, per-chat approvals & cloud secret gate.

Rules enforced dynamically per tool call:
1. Paths matching ``./sensitive-paths.toml`` (blocked dirs or globs) are ALWAYS
   hard-denied for both local and cloud models.
2. Inside ``./workspace``: local and cloud models can read/write/patch freely.
3. Outside ``./workspace``:
   - Local models (``is_cloud=False``): free READ; explicit approval required
     for WRITE/EDIT/PATCH (``approve_once`` or ``approve_chat``).
   - Cloud/API models (``is_cloud=True``): explicit approval required for BOTH
     READ and WRITE/EDIT/PATCH, with grants isolated by ``(chat_id, path, op, is_cloud)``.
   - Approved cloud reads run ``SecretScanner`` and let the user choose
     ``redact``, ``send_raw``, or ``cancel`` if secrets are detected.
4. Host ``shell_exec`` ALWAYS requires ``approve_once`` (never chat-scoped) and
   blocks commands referencing paths in ``sensitive-paths.toml``.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import os
import threading
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Set, Tuple

from openjarvis.core.env_loader import find_repo_root, load_repo_dotenv

logger = logging.getLogger(__name__)

ApprovalDecision = Literal["approve_once", "approve_chat", "deny"]
SecretDecision = Literal["redact", "send_raw", "cancel"]


@dataclass(frozen=True)
class PolicyEvaluation:
    allowed: bool
    needs_approval: bool = False
    allow_chat_scope: bool = True
    reason: str = ""
    resolved_path: Optional[Path] = None


class WorkspaceAccessPolicy:
    """Enforces workspace boundaries, sensitive-paths.toml, and per-chat grants."""

    def __init__(
        self,
        *,
        repo_root: Optional[Path] = None,
        workspace_dir: Optional[Path] = None,
        sensitive_paths_file: Optional[Path] = None,
        audit_log_path: Optional[Path] = None,
    ) -> None:
        load_repo_dotenv()
        self._root = (repo_root or find_repo_root()).resolve()
        env_ws = os.environ.get("OPENJARVIS_WORKSPACE_DIR", "").strip()
        self._workspace = (
            Path(workspace_dir)
            if workspace_dir
            else (self._root / env_ws if env_ws else self._root / "workspace")
        ).resolve()
        env_sp = os.environ.get("OPENJARVIS_SENSITIVE_PATHS_FILE", "").strip()
        self._sensitive_file = (
            Path(sensitive_paths_file)
            if sensitive_paths_file
            else (self._root / env_sp if env_sp else self._root / "sensitive-paths.toml")
        ).resolve()
        self._audit_path = (
            Path(audit_log_path)
            if audit_log_path
            else (self._root / ".assistant" / "audit_approvals.jsonl")
        ).resolve()

        self._lock = threading.Lock()
        # Per-chat grants: (chat_id, resolved_path_str, op, is_cloud)
        self._chat_grants: Set[Tuple[str, str, str, bool]] = set()

    @property
    def workspace_dir(self) -> Path:
        return self._workspace

    def _load_sensitive_rules(self) -> Tuple[List[Path], List[str]]:
        blocked_dirs: List[Path] = []
        blocked_globs: List[str] = []
        if not self._sensitive_file.is_file():
            # Fail safe with minimal baseline if file was accidentally deleted
            return (
                [Path.home() / ".ssh", self._root / ".assistant"],
                [".env", ".env.*", "*.pem", "*.key", "id_rsa*", "server_api_key"],
            )
        try:
            data = tomllib.loads(self._sensitive_file.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", self._sensitive_file, exc)
            return ([Path.home() / ".ssh", self._root / ".assistant"], [".env", ".env.*", "*.pem", "*.key"])

        blk = data.get("blocked", {})
        for raw_dir in blk.get("dirs", []):
            if not isinstance(raw_dir, str) or not raw_dir.strip():
                continue
            p = Path(raw_dir).expanduser()
            if not p.is_absolute():
                p = self._root / p
            blocked_dirs.append(p.resolve())
        for g in blk.get("globs", []):
            if isinstance(g, str) and g.strip():
                blocked_globs.append(g.strip())
        return blocked_dirs, blocked_globs

    def is_blocked_sensitive_path(self, target: Path) -> Optional[str]:
        resolved = target.expanduser().resolve()
        blocked_dirs, blocked_globs = self._load_sensitive_rules()
        for bdir in blocked_dirs:
            if resolved == bdir or resolved.is_relative_to(bdir):
                return f"Blocked by sensitive-paths.toml directory rule: {bdir}"
        name = resolved.name
        for glob in blocked_globs:
            if fnmatch.fnmatch(name, glob):
                return f"Blocked by sensitive-paths.toml glob rule: {glob}"
        return None

    def is_in_workspace(self, target: Path) -> bool:
        resolved = target.expanduser().resolve()
        return resolved == self._workspace or resolved.is_relative_to(self._workspace)

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path).expanduser()
        if not p.is_absolute():
            p = self._workspace / p
        return p.resolve()

    def record_chat_grant(self, chat_id: str, path: Path, op: str, is_cloud: bool) -> None:
        if not chat_id:
            return
        with self._lock:
            self._chat_grants.add((chat_id, str(path.resolve()), op, bool(is_cloud)))

    def has_chat_grant(self, chat_id: str, path: Path, op: str, is_cloud: bool) -> bool:
        if not chat_id:
            return False
        resolved = path.resolve()
        with self._lock:
            for gid, gpath, gop, gcloud in self._chat_grants:
                if gid != chat_id or gop != op or gcloud != bool(is_cloud):
                    continue
                gp = Path(gpath)
                if resolved == gp or resolved.is_relative_to(gp):
                    return True
        return False

    def clear_chat(self, chat_id: str) -> None:
        with self._lock:
            self._chat_grants = {g for g in self._chat_grants if g[0] != chat_id}

    def audit(
        self,
        *,
        chat_id: str,
        model: str,
        is_cloud: bool,
        tool: str,
        target: str,
        decision: str,
    ) -> None:
        try:
            self._audit_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            entry = {
                "ts": time.time(),
                "chat_id": chat_id,
                "model": model,
                "is_cloud": bool(is_cloud),
                "tool": tool,
                "target": target,
                "decision": decision,
            }
            fd = os.open(str(self._audit_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, (json.dumps(entry) + "\n").encode("utf-8"))
            finally:
                os.close(fd)
        except OSError:
            pass

    def evaluate_file_access(
        self,
        *,
        raw_path: str,
        op: Literal["read", "write"],
        is_cloud: bool,
        chat_id: str = "",
    ) -> PolicyEvaluation:
        resolved = self.resolve_path(raw_path)

        # 1. Hard-block sensitive-paths.toml for ALL models (local & cloud)
        blocked_reason = self.is_blocked_sensitive_path(resolved)
        if blocked_reason:
            return PolicyEvaluation(
                allowed=False,
                needs_approval=False,
                reason=blocked_reason,
                resolved_path=resolved,
            )

        # 2. Primary ./workspace is freely accessible (R/W) for local & cloud
        if self.is_in_workspace(resolved):
            return PolicyEvaluation(allowed=True, needs_approval=False, resolved_path=resolved)

        # 3. Outside ./workspace — local models may READ freely
        if not is_cloud and op == "read":
            return PolicyEvaluation(allowed=True, needs_approval=False, resolved_path=resolved)

        # 4. Outside ./workspace — local WRITE or cloud READ/WRITE requires approval
        if self.has_chat_grant(chat_id, resolved, op, is_cloud):
            return PolicyEvaluation(allowed=True, needs_approval=False, resolved_path=resolved)

        actor = "Cloud/API model" if is_cloud else "Local model"
        return PolicyEvaluation(
            allowed=False,
            needs_approval=True,
            allow_chat_scope=True,
            reason=f"{actor} requests {op.upper()} outside workspace: {resolved}",
            resolved_path=resolved,
        )

    def evaluate_host_shell(self, *, command: str, is_cloud: bool) -> PolicyEvaluation:
        """Host shell_exec always requires approve_once and blocks sensitive paths."""
        blocked_dirs, blocked_globs = self._load_sensitive_rules()
        for bdir in blocked_dirs:
            if str(bdir) in command or (bdir.name and f"/{bdir.name}" in command):
                return PolicyEvaluation(
                    allowed=False,
                    needs_approval=False,
                    allow_chat_scope=False,
                    reason=f"Host shell command references blocked sensitive path: {bdir}",
                )
        for glob in blocked_globs:
            literal = glob.replace("*", "")
            if literal and literal in (".env", "id_rsa", "id_ed25519", "server_api_key") and literal in command:
                return PolicyEvaluation(
                    allowed=False,
                    needs_approval=False,
                    allow_chat_scope=False,
                    reason=f"Host shell command references blocked sensitive file pattern: {glob}",
                )
        actor = "Cloud/API model" if is_cloud else "Local model"
        return PolicyEvaluation(
            allowed=False,
            needs_approval=True,
            allow_chat_scope=False,
            reason=f"{actor} requests host shell execution: {command}",
        )

    def check_cloud_read_secrets(
        self,
        *,
        content: str,
        path: Path,
        chat_id: str,
        model: str,
        decision_callback: Optional[Callable[[Path, List[str]], SecretDecision]] = None,
    ) -> Tuple[bool, str]:
        """Scan approved cloud read content for secrets; warn and let user decide."""
        try:
            from openjarvis.security.scanner import SecretScanner

            scanner = SecretScanner()
            scan = scanner.scan(content)
            findings = list(getattr(scan, "findings", []))
        except Exception:
            findings = []

        if not findings:
            return True, content

        descriptions = [
            str(getattr(f, "pattern_name", getattr(f, "description", f))) for f in findings
        ]
        if decision_callback is None:
            self.audit(
                chat_id=chat_id,
                model=model,
                is_cloud=True,
                tool="file_read:secret_gate",
                target=str(path),
                decision="cancel_no_callback",
            )
            return False, (
                f"SecretScanner detected potential secret(s) ({', '.join(descriptions[:3])}) "
                f"in {path}. Transfer to cloud model cancelled (no user decision callback)."
            )

        choice = decision_callback(path, descriptions)
        self.audit(
            chat_id=chat_id,
            model=model,
            is_cloud=True,
            tool="file_read:secret_gate",
            target=str(path),
            decision=choice,
        )
        if choice == "send_raw":
            return True, content
        if choice == "redact":
            return True, scanner.redact(content)
        return False, f"Cloud read of {path} cancelled by user after secret warning."


_DEFAULT_POLICY: Optional[WorkspaceAccessPolicy] = None


def get_workspace_policy() -> WorkspaceAccessPolicy:
    global _DEFAULT_POLICY
    if _DEFAULT_POLICY is None:
        _DEFAULT_POLICY = WorkspaceAccessPolicy()
    return _DEFAULT_POLICY


__all__ = [
    "ApprovalDecision",
    "PolicyEvaluation",
    "SecretDecision",
    "WorkspaceAccessPolicy",
    "get_workspace_policy",
]
