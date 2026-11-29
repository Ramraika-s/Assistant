"""Persistent Python REPL tool — container-isolated via Podman/Docker.

All user/LLM code executes inside an unprivileged, network-disabled, read-only
container managed by :class:`openjarvis.sandbox.repl_backend.ContainerReplBackend`.
In-process ``eval()`` / ``exec()`` is permanently removed.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.sandbox.repl_backend import ContainerReplBackend
from openjarvis.tools._stubs import BaseTool, ToolSpec


@dataclass
class _ReplSession:
    session_id: str
    backend: ContainerReplBackend
    created_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    execution_count: int = 0


@ToolRegistry.register("repl")
class ReplTool(BaseTool):
    """Persistent container-isolated Python REPL with session management."""

    tool_id = "repl"

    def __init__(
        self,
        timeout: int = 30,
        max_output: int = 10000,
        max_sessions: int = 16,
    ) -> None:
        self._timeout = timeout
        self._max_output = max_output
        self._max_sessions = max_sessions
        self._sessions: Dict[str, _ReplSession] = {}
        self._lock = threading.Lock()

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="repl",
            description=(
                "Execute Python code in a container-isolated persistent REPL session. "
                "Variables and functions persist across calls within the same session."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute.",
                    },
                    "session_id": {
                        "type": "string",
                        "description": (
                            "Session ID for state persistence. "
                            "Omit to auto-create a new session."
                        ),
                    },
                    "reset": {
                        "type": "boolean",
                        "description": "Reset the session state before execution.",
                    },
                },
                "required": ["code"],
            },
            category="code",
            requires_confirmation=True,
            required_capabilities=["code:execute"],
            metadata={"structured_allow_object_text": True},
        )

    def execute(self, **params: Any) -> ToolResult:
        code = params.get("code", "")
        session_id = params.get("session_id")
        reset = bool(params.get("reset", False))

        if not code or not code.strip():
            return ToolResult(
                tool_name="repl",
                content="No code provided.",
                success=False,
            )

        session = self._resolve_session(session_id, reset)
        exec_res = session.backend.execute(code)
        session.last_used = time.time()
        session.execution_count += 1

        return ToolResult(
            tool_name="repl",
            content=exec_res.output or "(no output)",
            success=exec_res.success,
            metadata={
                "session_id": session.session_id,
                "execution_count": session.execution_count,
            },
        )

    def _resolve_session(
        self,
        session_id: Optional[str],
        reset: bool = False,
    ) -> _ReplSession:
        with self._lock:
            if session_id and session_id in self._sessions and not reset:
                return self._sessions[session_id]

            if session_id and session_id in self._sessions and reset:
                session = self._sessions[session_id]
                session.backend.reset()
                session.execution_count = 0
                return session

            sid = session_id or str(uuid.uuid4())
            if len(self._sessions) >= self._max_sessions:
                oldest_id = min(
                    self._sessions,
                    key=lambda k: self._sessions[k].last_used,
                )
                self._sessions[oldest_id].backend.close()
                del self._sessions[oldest_id]

            session = _ReplSession(
                session_id=sid,
                backend=ContainerReplBackend(
                    timeout=self._timeout,
                    max_output=self._max_output,
                ),
            )
            self._sessions[sid] = session
            return session

    def close(self) -> None:
        with self._lock:
            for session in self._sessions.values():
                session.backend.close()
            self._sessions.clear()


__all__ = ["ReplTool"]
