"""Live terminal streaming helpers for ``jarvis ask`` and ``jarvis chat``."""

from __future__ import annotations

import asyncio
import inspect
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from rich.console import Console

from openjarvis.agents._stubs import (
    ThinkTagSplitter,
    agent_stream_sink,
    engine_supports_live_stream,
)
from openjarvis.core.events import Event, EventBus, EventType
from openjarvis.core.types import Message


def _is_mock_object(obj: Any) -> bool:
    from unittest.mock import MagicMock

    cur = obj
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if isinstance(cur, MagicMock):
            return True
        if hasattr(cur, "_engines") and isinstance(getattr(cur, "_engines", None), list):
            if any(isinstance(child, MagicMock) for _k, child in cur._engines):
                return True
            break
        if hasattr(cur, "_inner") and not isinstance(cur, type):
            cur = cur._inner
        elif hasattr(cur, "_engine") and not isinstance(cur, type):
            cur = cur._engine
        else:
            break
    return False


class _TerminalStreamWriter:
    """Writes live reasoning (stderr, dim) and answer tokens (stdout) cleanly."""

    def __init__(self, console: Console) -> None:
        self._console = console
        self._in_thinking = False
        self._streamed_chars = 0
        self._printed_newline_after_thinking = False

    @property
    def streamed_chars(self) -> int:
        return self._streamed_chars

    def on_event(self, kind: str, payload: Dict[str, Any]) -> None:
        text = payload.get("content") or ""
        if not text:
            return
        if kind == "reasoning":
            if not self._in_thinking:
                self._in_thinking = True
                self._console.print("[dim italic]Thinking: [/dim italic]", end="")
            try:
                self._console.file.write(f"\033[2;3m{text}\033[0m")
                self._console.file.flush()
            except Exception:
                pass
        elif kind == "token":
            if self._in_thinking and not self._printed_newline_after_thinking:
                self._printed_newline_after_thinking = True
                self._in_thinking = False
                try:
                    self._console.file.write("\n")
                    self._console.file.flush()
                except Exception:
                    pass
            sys.stdout.write(text)
            sys.stdout.flush()
            self._streamed_chars += len(text)

    def finish(self) -> None:
        if self._in_thinking:
            try:
                self._console.file.write("\n")
                self._console.file.flush()
            except Exception:
                pass
            self._in_thinking = False
        if self._streamed_chars > 0:
            sys.stdout.write("\n")
            sys.stdout.flush()


def stream_agent_to_terminal(
    runner: Callable[[], Any],
    *,
    console: Console,
    bus: Optional[EventBus] = None,
    stream: bool = True,
) -> Tuple[Any, bool]:
    """Execute *runner* (calling ``agent.run``) while streaming live output.

    Returns ``(agent_result, did_stream_tokens)``. When *stream* is False or
    the underlying engine does not support live streaming (e.g. a mock in
    unit tests), ``did_stream_tokens`` is ``False`` so the caller can render
    ``agent_result.content`` normally.
    """
    if not stream:
        return runner(), False

    writer = _TerminalStreamWriter(console)
    subs: List[Tuple[EventType, Callable[[Event], None]]] = []

    if bus is not None:
        def _on_tool_start(ev: Event) -> None:
            tool_name = ev.data.get("tool", "tool")
            console.print(f"[dim]↳ Calling {tool_name}...[/dim]")

        def _on_tool_end(ev: Event) -> None:
            tool_name = ev.data.get("tool", "tool")
            ok = ev.data.get("success", True)
            latency = ev.data.get("latency")
            lat_str = f" ({latency:.2f}s)" if isinstance(latency, (int, float)) else ""
            status = "done" if ok else "failed"
            console.print(f"[dim]↳ {tool_name} {status}{lat_str}[/dim]")

        bus.subscribe(EventType.TOOL_CALL_START, _on_tool_start)
        bus.subscribe(EventType.TOOL_CALL_END, _on_tool_end)
        subs.append((EventType.TOOL_CALL_START, _on_tool_start))
        subs.append((EventType.TOOL_CALL_END, _on_tool_end))

    try:
        with agent_stream_sink(writer.on_event):
            result = runner()
    finally:
        for ev_type, cb in subs:
            if bus is not None:
                bus.unsubscribe(ev_type, cb)
        writer.finish()

    return result, writer.streamed_chars > 0


def stream_engine_to_terminal(
    engine: Any,
    messages: Sequence[Message],
    *,
    model: str,
    console: Console,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    stream: bool = True,
    **engine_kwargs: Any,
) -> Tuple[Dict[str, Any], bool]:
    """Stream directly from *engine* to stdout/stderr, falling back to ``generate()``."""
    use_stream_full = stream and engine_supports_live_stream(engine)
    use_plain_stream = (
        stream
        and not use_stream_full
        and not _is_mock_object(engine)
        and inspect.isasyncgenfunction(getattr(engine, "stream", None))
    )

    if use_stream_full or use_plain_stream:
        writer = _TerminalStreamWriter(console)
        splitter = ThinkTagSplitter()

        async def _run() -> Dict[str, Any]:
            content_parts: List[str] = []
            usage: Dict[str, Any] = {}
            if use_stream_full:
                async for chunk in engine.stream_full(
                    messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **engine_kwargs,
                ):
                    if getattr(chunk, "reasoning", None):
                        writer.on_event("reasoning", {"content": chunk.reasoning})
                    if chunk.content:
                        content_parts.append(chunk.content)
                        for kind, piece in splitter.feed(chunk.content):
                            writer.on_event(kind, {"content": piece})
                    if chunk.usage:
                        usage = dict(chunk.usage)
            else:
                async for token in engine.stream(
                    messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **engine_kwargs,
                ):
                    content_parts.append(token)
                    for kind, piece in splitter.feed(token):
                        writer.on_event(kind, {"content": piece})

            for kind, piece in splitter.flush():
                writer.on_event(kind, {"content": piece})

            return {
                "content": "".join(content_parts),
                "usage": usage,
                "model": model,
                "finish_reason": "stop",
            }

        try:
            result = asyncio.run(_run())
        finally:
            writer.finish()
        return result, writer.streamed_chars > 0

    result = engine.generate(
        messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        **engine_kwargs,
    )
    return result, False


__all__ = ["stream_agent_to_terminal", "stream_engine_to_terminal"]
