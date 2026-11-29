"""Container-isolated Python REPL backend (Podman / Docker).

Replaces in-process ``eval()`` / ``exec()`` in :mod:`openjarvis.tools.repl`
and :mod:`openjarvis.agents.rlm_repl`.  All untrusted Python code executes
inside an unprivileged, network-disabled, read-only container with all Linux
capabilities dropped, communicating with the host via newline-delimited
JSON-RPC over stdin/stdout.

Supports both rootless Podman (Fedora default via ``podman`` CLI or
``podman.sock``) and Docker Engine.  Fails closed when no container runtime
is available.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

DEFAULT_REPL_IMAGE = "python:3.12-slim"

# Minimal worker script executed via `python3 -I -u -c ...` inside the container.
_WORKER_SCRIPT = r"""
import io, json, sys, traceback
from contextlib import redirect_stdout, redirect_stderr

_ns = {}
_terminated = False
_final_answer = None
_req_seq = 0

def _host_call(fn, *args, **kwargs):
    global _req_seq
    _req_seq += 1
    cid = _req_seq
    sys.__stdout__.write(json.dumps({"op": "host_call", "id": cid, "fn": fn, "args": list(args), "kwargs": kwargs}) + "\n")
    sys.__stdout__.flush()
    line = sys.__stdin__.readline()
    if not line:
        raise RuntimeError("Host RPC channel closed")
    resp = json.loads(line)
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error", "Host call failed"))
    return resp.get("value")

def FINAL(val):
    global _terminated, _final_answer
    _terminated = True
    _final_answer = str(val)
    return _final_answer

def FINAL_VAR(name):
    global _terminated, _final_answer
    _terminated = True
    _final_answer = str(_ns.get(name, ""))
    return _final_answer

def _make_ns():
    return {
        "__name__": "__main__",
        "FINAL": FINAL,
        "FINAL_VAR": FINAL_VAR,
        "answer": {"content": "", "ready": False},
        "llm_query": lambda prompt, **kw: _host_call("llm_query", prompt, **kw),
        "llm_batch": lambda prompts, **kw: _host_call("llm_batch", prompts, **kw),
        "tool_call": lambda name, params=None: _host_call("tool_call", name, params or {}),
        "read_file": lambda path: _host_call("read_file", path),
        "read_file_chunk": lambda path, start=0, length=4000: _host_call("read_file_chunk", path, start, length),
    }

_ns = _make_ns()

for raw in sys.__stdin__:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    op = req.get("op")
    if op == "ping":
        sys.__stdout__.write(json.dumps({"op": "result", "ok": True, "output": "pong"}) + "\n")
        sys.__stdout__.flush()
    elif op == "reset":
        _ns = _make_ns()
        _terminated = False
        _final_answer = None
        sys.__stdout__.write(json.dumps({"op": "result", "ok": True, "output": ""}) + "\n")
        sys.__stdout__.flush()
    elif op == "set_var":
        _ns[req["name"]] = req["value"]
        sys.__stdout__.write(json.dumps({"op": "result", "ok": True}) + "\n")
        sys.__stdout__.flush()
    elif op == "get_var":
        val = _ns.get(req["name"])
        try:
            json.dumps(val)
        except TypeError:
            val = repr(val)
        sys.__stdout__.write(json.dumps({"op": "result", "ok": True, "value": val}) + "\n")
        sys.__stdout__.flush()
    elif op == "exec":
        code = req.get("code", "")
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        ok = True
        try:
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                try:
                    compiled = compile(code, "<repl>", "eval")
                    val = eval(compiled, _ns)
                    if val is not None:
                        print(repr(val))
                except SyntaxError:
                    compiled = compile(code, "<repl>", "exec")
                    exec(compiled, _ns)
        except Exception as exc:
            ok = False
            err_buf.write(f"{type(exc).__name__}: {exc}\n")
        ans = _ns.get("answer")
        if isinstance(ans, dict) and ans.get("ready") and not _terminated:
            _terminated = True
            _final_answer = str(ans.get("content", ""))
        out = out_buf.getvalue()
        err = err_buf.getvalue()
        if err:
            out = f"{out}\n{err}" if out else err
        sys.__stdout__.write(json.dumps({
            "op": "result",
            "ok": ok,
            "output": out,
            "terminated": _terminated,
            "final_answer": _final_answer,
        }) + "\n")
        sys.__stdout__.flush()
"""


def detect_container_runtime() -> Optional[str]:
    """Return ``podman`` or ``docker`` executable path, preferring rootless Podman."""
    preferred = os.environ.get("OPENJARVIS_CONTAINER_RUNTIME", "").strip()
    candidates = [preferred] if preferred else ["podman", "docker"]
    for name in candidates:
        if not name:
            continue
        path = shutil.which(name)
        if path:
            return path
    return None


@dataclass
class ReplExecResult:
    output: str
    success: bool
    terminated: bool = False
    final_answer: Optional[str] = None


class ContainerReplBackend:
    """Manages a hardened Podman/Docker container for persistent Python REPL sessions."""

    def __init__(
        self,
        *,
        image: str = DEFAULT_REPL_IMAGE,
        timeout: int = 30,
        max_output: int = 10_000,
        memory_limit: str = "512m",
        pids_limit: int = 64,
        cpus: str = "1",
        host_callbacks: Optional[Dict[str, Callable[..., Any]]] = None,
    ) -> None:
        self._image = image
        self._timeout = timeout
        self._max_output = max_output
        self._memory_limit = memory_limit
        self._pids_limit = pids_limit
        self._cpus = cpus
        self._host_callbacks: Dict[str, Callable[..., Any]] = dict(host_callbacks or {})
        self._proc: Optional[subprocess.Popen[str]] = None
        self._container_name: Optional[str] = None
        self._runtime: Optional[str] = None
        self._lock = threading.Lock()

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        runtime = detect_container_runtime()
        if runtime is None:
            raise RuntimeError(
                "Sandboxed REPL requires Podman or Docker. "
                "Refusing insecure in-process eval()/exec()."
            )
        self._runtime = runtime
        cname = f"openjarvis-repl-{os.getpid()}-{int(time.time() * 1000)}"
        self._container_name = cname
        cmd = [
            runtime,
            "run",
            "--rm",
            "-i",
            "--name",
            cname,
            "--label",
            "openjarvis-sandbox=true",
            "--network=none",
            "--read-only",
            "--user",
            "65534:65534",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--pids-limit",
            str(self._pids_limit),
            "--memory",
            self._memory_limit,
            "--cpus",
            self._cpus,
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=64m",
            "-v",
            f"{os.path.abspath(os.environ.get('OPENJARVIS_WORKSPACE_DIR', './workspace'))}:/workspace:rw,Z",
            "-w",
            "/workspace",
            self._image,
            "python3",
            "-I",
            "-B",
            "-u",
            "-c",
            _WORKER_SCRIPT,
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def _kill_container(self) -> None:
        proc = self._proc
        cname = self._container_name
        runtime = self._runtime
        self._proc = None
        self._container_name = None
        if proc is not None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
        if runtime and cname:
            try:
                subprocess.run(
                    [runtime, "rm", "-f", cname],
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
            except Exception:
                pass

    def _rpc(self, payload: Dict[str, Any], timeout: Optional[int] = None) -> Dict[str, Any]:
        eff_timeout = timeout if timeout is not None else self._timeout
        with self._lock:
            self._ensure_started()
            assert self._proc is not None
            assert self._proc.stdin is not None
            assert self._proc.stdout is not None

            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()

            deadline = time.monotonic() + eff_timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._kill_container()
                    raise TimeoutError(
                        f"Sandboxed REPL timed out after {eff_timeout} seconds."
                    )

                line_holder: list[str] = []

                def _read_line() -> None:
                    assert self._proc is not None and self._proc.stdout is not None
                    line_holder.append(self._proc.stdout.readline())

                reader = threading.Thread(target=_read_line, daemon=True)
                reader.start()
                reader.join(timeout=remaining)
                if reader.is_alive():
                    self._kill_container()
                    raise TimeoutError(
                        f"Sandboxed REPL timed out after {eff_timeout} seconds."
                    )
                line = line_holder[0] if line_holder else ""
                if not line:
                    self._kill_container()
                    raise RuntimeError("Sandboxed REPL container exited unexpectedly.")

                msg = json.loads(line)
                if msg.get("op") == "host_call":
                    fn_name = msg.get("fn", "")
                    cb = self._host_callbacks.get(fn_name)
                    if cb is None:
                        reply = {
                            "op": "host_result",
                            "id": msg.get("id"),
                            "ok": False,
                            "error": f"Host callback '{fn_name}' is not available",
                        }
                    else:
                        try:
                            val = cb(*msg.get("args", []), **msg.get("kwargs", {}))
                            reply = {
                                "op": "host_result",
                                "id": msg.get("id"),
                                "ok": True,
                                "value": val,
                            }
                        except Exception as exc:
                            reply = {
                                "op": "host_result",
                                "id": msg.get("id"),
                                "ok": False,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                    self._proc.stdin.write(json.dumps(reply) + "\n")
                    self._proc.stdin.flush()
                    continue
                return msg

    def execute(self, code: str) -> ReplExecResult:
        try:
            resp = self._rpc({"op": "exec", "code": code})
        except TimeoutError as exc:
            return ReplExecResult(output=str(exc), success=False)
        except Exception as exc:
            return ReplExecResult(output=str(exc), success=False)

        output = str(resp.get("output", ""))
        if len(output) > self._max_output:
            output = output[: self._max_output] + "\n... (output truncated)"
        return ReplExecResult(
            output=output,
            success=bool(resp.get("ok", False)),
            terminated=bool(resp.get("terminated", False)),
            final_answer=resp.get("final_answer"),
        )

    def set_variable(self, name: str, value: Any) -> None:
        self._rpc({"op": "set_var", "name": name, "value": value})

    def get_variable(self, name: str) -> Any:
        resp = self._rpc({"op": "get_var", "name": name})
        return resp.get("value")

    def reset(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._rpc({"op": "reset"})

    def close(self) -> None:
        with self._lock:
            self._kill_container()


__all__ = ["ContainerReplBackend", "DEFAULT_REPL_IMAGE", "ReplExecResult", "detect_container_runtime"]
