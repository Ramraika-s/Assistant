"""TelegramChannel — native Telegram Bot API adapter."""

from __future__ import annotations

import asyncio
import html
import logging
import os
import re
import sys
import textwrap
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if sys.platform != "win32":
    import fcntl

from openjarvis.channels._stubs import (
    BaseChannel,
    ChannelHandler,
    ChannelMessage,
    ChannelStatus,
)
from openjarvis.core.events import EventBus, EventType
from openjarvis.core.paths import get_config_dir
from openjarvis.core.registry import ChannelRegistry

logger = logging.getLogger(__name__)

_CODE_SPAN_RE = re.compile(r"```(?:[A-Za-z0-9_+-]+)?\n?([\s\S]*?)```|`([^`\n]+)`")
_THINK_CLOSED_RE = re.compile(r"<think>([\s\S]*?)</think>\s*", re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>([\s\S]*)$", re.IGNORECASE)
_ORPHAN_CLOSE_RE = re.compile(r"^([\s\S]*?)</think>\s*", re.IGNORECASE)


def split_think_blocks(text: str, extra_reasoning: str = "") -> Tuple[str, str, bool]:
    """Split ``<think>...</think>`` (closed or unclosed) into reasoning + answer.

    Returns ``(reasoning, content, is_thinking)`` without duplicating reasoning
    passed via ``extra_reasoning``.
    """
    extracted: List[str] = []
    is_thinking = False
    remaining = str(text or "")

    orphan = _ORPHAN_CLOSE_RE.match(remaining)
    if orphan and "<think>" not in orphan.group(1).lower():
        inner = orphan.group(1).strip()
        if inner:
            extracted.append(inner)
        remaining = remaining[orphan.end() :]

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            extracted.append(inner)
        return ""

    remaining = _THINK_CLOSED_RE.sub(_collect, remaining)

    open_match = _THINK_OPEN_RE.search(remaining)
    if open_match:
        inner = open_match.group(1).strip()
        if inner:
            extracted.append(inner)
        is_thinking = True
        remaining = remaining[: open_match.start()]

    inline_reasoning = "\n\n".join(extracted).strip()
    extra = str(extra_reasoning or "").strip()
    if extra and inline_reasoning:
        if inline_reasoning in extra:
            reasoning = extra
        elif extra in inline_reasoning:
            reasoning = inline_reasoning
        else:
            reasoning = f"{extra}\n\n{inline_reasoning}"
    else:
        reasoning = extra or inline_reasoning

    return reasoning, remaining.strip(), is_thinking


def format_persisted_reply(
    reasoning: str, content: str, *, allow_empty: bool = False
) -> str:
    """Format reasoning + answer with ``<think>`` preserved for DB and Web UI."""
    r_clean = str(reasoning or "").strip()
    c_clean = str(content or "").strip()
    if r_clean and c_clean:
        return f"<think>{r_clean}</think>\n\n{c_clean}"
    if r_clean:
        return f"<think>{r_clean}</think>"
    if c_clean:
        return c_clean
    return "" if allow_empty else "No response generated."


def _format_inline_markdown_html(segment: str) -> str:
    escaped = html.escape(segment, quote=False)
    escaped = re.sub(r"(?m)^#{1,6}\s+(.+)$", r"<b>\1</b>", escaped)
    escaped = re.sub(r"\*\*([^\n*]+(?:\*[^\n*]+)*)\*\*", r"<b>\1</b>", escaped)
    return escaped


def _markdown_to_telegram_html(text: str) -> str:
    """Convert plain text + lightweight Markdown to safe Telegram HTML."""
    if not text:
        return ""
    parts: List[str] = []
    pos = 0
    for match in _CODE_SPAN_RE.finditer(text):
        if match.start() > pos:
            parts.append(_format_inline_markdown_html(text[pos : match.start()]))
        if match.group(1) is not None:
            code = match.group(1).strip("\n")
            parts.append(f"<pre><code>{html.escape(code, quote=False)}</code></pre>")
        else:
            parts.append(f"<code>{html.escape(match.group(2), quote=False)}</code>")
        pos = match.end()
    if pos < len(text):
        parts.append(_format_inline_markdown_html(text[pos:]))
    return "".join(parts)


def format_telegram_message(
    raw_text: str,
    *,
    extra_reasoning: str = "",
    streaming: bool = False,
    max_html_len: int = 3900,
    trim: bool = True,
) -> Tuple[str, Optional[str], str]:
    """Render reply as Telegram HTML with an expandable ``<blockquote expandable>``.

    Returns ``(formatted_text, parse_mode, plain_fallback)``.
    """
    reasoning, answer, is_thinking = split_think_blocks(raw_text, extra_reasoning)

    def _build_pair(r_part: str, a_part: str) -> Tuple[str, str]:
        chunks_html: List[str] = []
        chunks_plain: List[str] = []
        if r_part:
            label = (
                "💭 <b>Thinking...</b>"
                if (streaming and is_thinking)
                else "💭 <b>Thought process</b>"
            )
            chunks_html.append(
                f"<blockquote expandable>{label}\n"
                f"{html.escape(r_part, quote=False)}</blockquote>"
            )
            chunks_plain.append(f"[Thought process]\n{r_part}")
        if a_part:
            chunks_html.append(_markdown_to_telegram_html(a_part))
            chunks_plain.append(a_part)
        elif streaming and r_part:
            chunks_html.append("⏳ <i>Generating response...</i>")
        return "\n\n".join(chunks_html), "\n\n".join(chunks_plain)

    html_out, plain_out = _build_pair(reasoning, answer)
    if trim and len(html_out) > max_html_len:
        r_trim = reasoning
        a_trim = answer
        if len(r_trim) > 1400 and a_trim:
            r_trim = "… " + r_trim[-1200:]
        elif len(r_trim) > 2600:
            r_trim = "… " + r_trim[-2400:]

        budget = max(400, max_html_len - len(r_trim) - 400)
        if len(a_trim) > budget:
            a_trim = ("… " + a_trim[-budget:]) if streaming else a_trim[:budget] + "…"
        html_out, plain_out = _build_pair(r_trim, a_trim)
        if len(html_out) > max_html_len:
            r_short = (r_trim[:600] + "…") if len(r_trim) > 600 else r_trim
            budget2 = max(300, max_html_len - len(r_short) - 350)
            a_short = (
                ("… " + a_trim[-budget2:])
                if streaming and len(a_trim) > budget2
                else a_trim[:budget2]
            )
            html_out, plain_out = _build_pair(r_short, a_short)

    if not html_out:
        empty_msg = "⏳ Generating..." if streaming else "No response generated."
        fallback = plain_out or empty_msg
        return fallback, None, fallback
    return html_out, "HTML", plain_out or html.unescape(html_out)


def split_telegram_final_messages(
    raw_text: str,
    *,
    extra_reasoning: str = "",
    max_len: int = 4096,
) -> List[Tuple[str, Optional[str], str]]:
    """Build final Telegram message(s), keeping ``<blockquote expandable>`` intact."""
    reasoning, answer, _ = split_think_blocks(raw_text, extra_reasoning)
    full_html, parse_mode, full_plain = format_telegram_message(
        raw_text,
        extra_reasoning=extra_reasoning,
        streaming=False,
        max_html_len=max_len,
        trim=False,
    )
    if len(full_html) <= max_len:
        return [(full_html, parse_mode, full_plain)]

    messages: List[Tuple[str, Optional[str], str]] = []
    if reasoning:
        r_html, r_mode, r_plain = format_telegram_message(
            f"<think>{reasoning}</think>",
            streaming=False,
            max_html_len=max_len,
            trim=True,
        )
        messages.append((r_html, r_mode, r_plain))

    if answer:
        wrapped = textwrap.wrap(
            answer,
            width=max_len - 128,
            break_long_words=True,
            replace_whitespace=False,
        )
        for chunk in wrapped:
            chunk_html = _markdown_to_telegram_html(chunk)
            if len(chunk_html) <= max_len:
                messages.append((chunk_html, "HTML", chunk))
            else:
                messages.append((chunk, None, chunk))

    if messages:
        return messages
    trimmed_html, trimmed_mode, trimmed_plain = format_telegram_message(
        raw_text,
        extra_reasoning=extra_reasoning,
        streaming=False,
        max_html_len=max_len,
        trim=True,
    )
    return [(trimmed_html, trimmed_mode, trimmed_plain)]


def normalize_bot_token(raw: Any) -> str:
    """Trim whitespace, quotes, and accidental leading ``bot`` prefix."""
    tok = str(raw or "").strip()
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
        tok = tok[1:-1].strip()
    m = re.fullmatch(r"bot(\d+:[A-Za-z0-9_-]+)", tok)
    if m:
        tok = m.group(1)
    return tok


def parse_allowed_chat_ids(raw: Any) -> List[str]:
    """Parse and validate non-empty numeric Telegram chat IDs as stripped strings."""
    if isinstance(raw, (list, tuple, set)):
        parts = [str(item).strip() for item in raw if str(item).strip()]
    else:
        parts = [p.strip() for p in re.split(r"[\s,;]+", str(raw or "")) if p.strip()]
    if not parts:
        raise ValueError(
            "Allowed Chat IDs is required. Send /start to @userinfobot on Telegram "
            "to get your numeric Chat ID (e.g. 123456789)."
        )
    invalid = [p for p in parts if not re.fullmatch(r"-?\d+", p)]
    if invalid:
        at_handles = [p for p in invalid if p.startswith("@")]
        if at_handles:
            raise ValueError(
                "Allowed Chat IDs must be numeric Telegram IDs from @userinfobot "
                f"(not @usernames): {', '.join(at_handles)}"
            )
        raise ValueError(
            f"allowed_chat_ids must be numeric chat IDs; invalid: {', '.join(invalid)}"
        )
    return parts


def mask_bot_token(token: str) -> str:
    """Return a masked representation of a Telegram bot token for GET responses."""
    tok = (token or "").strip()
    if len(tok) <= 10:
        return "***" if tok else ""
    return f"{tok[:6]}...{tok[-4:]}"


def validate_bot_token(bot_token: str) -> Dict[str, Any]:
    """Verify a Telegram bot token via Bot API getMe; raises ValueError on failure."""
    tok = normalize_bot_token(bot_token)
    if not tok:
        raise ValueError("Bot Token is required (copy it from @BotFather).")
    import httpx

    url = f"https://api.telegram.org/bot{tok}/getMe"
    try:
        resp = httpx.get(url, timeout=10.0)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Could not reach Telegram API: {exc}") from exc
    if resp.status_code != 200:
        detail = ""
        try:
            err_json = resp.json()
            if isinstance(err_json, dict) and err_json.get("description"):
                detail = str(err_json["description"])
        except Exception:  # noqa: BLE001
            detail = ""
        hint = detail or resp.text[:200]
        if resp.status_code in (401, 404):
            raise ValueError(
                f"Invalid Telegram Bot Token "
                f"(Telegram getMe HTTP {resp.status_code}: {hint}). "
                "Check the token from @BotFather (format: 123456789:AAH...)."
            )
        raise ValueError(f"Telegram getMe failed (HTTP {resp.status_code}): {hint}")
    try:
        data = resp.json()
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Telegram getMe returned invalid JSON") from exc
    if not data.get("ok") or not isinstance(data.get("result"), dict):
        raise ValueError(data.get("description") or "Telegram getMe rejected token")
    res = data["result"]
    return {
        "id": res.get("id"),
        "username": str(res.get("username") or ""),
        "first_name": str(res.get("first_name") or ""),
    }


@ChannelRegistry.register("telegram")
class TelegramChannel(BaseChannel):
    """Native Telegram channel adapter using the Bot API.

    Parameters
    ----------
    bot_token:
        Telegram Bot API token.  Falls back to ``TELEGRAM_BOT_TOKEN`` env var.
    allowed_chat_ids:
        Comma-separated list of chat IDs allowed to interact.
    parse_mode:
        Message parse mode (``Markdown``, ``HTML``, etc.).
    bus:
        Optional event bus for publishing channel events.
    """

    channel_id = "telegram"

    def __init__(
        self,
        bot_token: str = "",
        *,
        allowed_chat_ids: str = "",
        parse_mode: str = "Markdown",
        bus: Optional[EventBus] = None,
        lock_path: Optional[Path] = None,
    ) -> None:
        self._token = bot_token or os.environ.get("TELEGRAM_BOT_TOKEN", "")
        self._allowed_chat_ids = (
            ",".join(str(c).strip() for c in allowed_chat_ids)
            if isinstance(allowed_chat_ids, (list, tuple, set))
            else str(allowed_chat_ids or "")
        )
        self._parse_mode = parse_mode
        self._bus = bus
        self._lock_path = lock_path
        self._lock_fh: Optional[Any] = None
        self._handlers: List[ChannelHandler] = []
        self._status = ChannelStatus.DISCONNECTED
        self._listener_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        # Serialize connect/disconnect all the way through listener
        # registration and shutdown.  Without this lock, disconnect() can
        # complete just before a concurrent connect() clears the shared stop
        # event, losing the stop request and leaving a fresh poller behind.
        self._lifecycle_lock = threading.RLock()
        # Published by _poll_loop while it's running so disconnect() can
        # wake the async lifecycle owner (#784).
        self._app: Optional[Any] = None
        self._loop: Optional[Any] = None
        self._async_stop_event: Optional[asyncio.Event] = None
        self._runtime_lock = threading.Lock()

    # -- connection lifecycle ---------------------------------------------------

    def _acquire_poller_lock(self) -> bool:
        """Acquire exclusive non-blocking flock so only one poller runs per host."""
        if sys.platform == "win32":
            return True
        if self._lock_fh is not None:
            return True
        lp = self._lock_path or (get_config_dir() / "telegram.lock")
        lp.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lp, "a+")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fh.seek(0)
            fh.truncate()
            fh.write(f"{os.getpid()}\n")
            fh.flush()
            self._lock_fh = fh
            return True
        except BlockingIOError:
            fh.close()
            logger.warning(
                "Another Telegram poller already holds %s; refusing duplicate poller",
                lp,
            )
            return False
        except OSError:
            fh.close()
            return False

    def _release_poller_lock(self) -> None:
        fh = self._lock_fh
        self._lock_fh = None
        if fh is None:
            return
        try:
            if sys.platform != "win32":
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                fh.close()
            except OSError:
                pass

    def connect(self) -> None:
        """Start listening for incoming messages via long polling."""
        with self._lifecycle_lock:
            if self._listener_thread is not None and self._listener_thread.is_alive():
                # A poller is already running against this bot token; starting
                # another one causes Telegram's getUpdates API to return 409
                # Conflict for one or both pollers (#784).
                logger.warning(
                    "Telegram channel already connected; ignoring duplicate connect()"
                )
                return

            if not self._token:
                logger.warning("No Telegram bot token configured")
                self._status = ChannelStatus.ERROR
                return

            if not self._acquire_poller_lock():
                self._status = ChannelStatus.ERROR
                return

            self._stop_event.clear()
            self._status = ChannelStatus.CONNECTING

            try:
                from telegram.ext import ApplicationBuilder  # noqa: F401

                listener = threading.Thread(
                    target=self._poll_loop,
                    daemon=True,
                )
                self._listener_thread = listener
                # Publish CONNECTED before starting.  A listener that fails
                # immediately can then reliably overwrite it with ERROR;
                # connect() must not race afterward and hide that failure.
                self._status = ChannelStatus.CONNECTED
                listener.start()
                logger.info("Telegram channel connected (long polling)")
            except ImportError:
                # python-telegram-bot not installed — send-only mode
                logger.info(
                    "python-telegram-bot not installed; send-only mode",
                )
                self._status = ChannelStatus.CONNECTED
            except Exception:
                self._listener_thread = None
                self._status = ChannelStatus.ERROR
                logger.exception("Failed to start Telegram listener")

    def disconnect(self, *, timeout: float = 15.0) -> None:
        """Stop the listener thread.

        The listener owns every async startup/shutdown phase. ``disconnect``
        only publishes a stop request onto that owned loop, which is observed
        between initialize, polling startup, and application startup as well
        as during steady-state polling. Status is only reported DISCONNECTED
        once the thread has actually terminated. Default timeout (15s) exceeds
        python-telegram-bot's 10s ``getUpdates`` long-poll window so
        ``updater.stop()`` finishes and releases ``telegram.lock`` cleanly.
        """
        with self._lifecycle_lock:
            self._stop_event.set()

            with self._runtime_lock:
                loop = self._loop
                async_stop_event = self._async_stop_event
            if loop is not None and async_stop_event is not None:
                try:
                    loop.call_soon_threadsafe(async_stop_event.set)
                except RuntimeError:
                    logger.debug("Telegram poll loop's event loop already closed")

            if self._listener_thread is not None:
                self._listener_thread.join(timeout=timeout)
                if self._listener_thread.is_alive():
                    logger.warning(
                        "Telegram listener thread did not stop within timeout;"
                        " leaving status unchanged to avoid a duplicate poller"
                    )
                    return
                self._listener_thread = None

            self._release_poller_lock()
            self._status = ChannelStatus.DISCONNECTED

    def send_chunked_sync(self, chat_id: str, text: str) -> bool:
        """Send text to *chat_id* with think-blockquote HTML and chunking."""
        cleaned = str(text or "")
        if (
            self._token
            and chat_id
            and ("<think>" in cleaned.lower() or "</think>" in cleaned.lower())
        ):
            segments = split_telegram_final_messages(cleaned)
            ok_all = True
            for seg_text, seg_mode, seg_plain in segments:
                if (
                    self.send_with_id(
                        str(chat_id).strip(),
                        seg_text,
                        parse_mode=seg_mode,
                        plain_fallback=seg_plain,
                        publish=False,
                    )
                    is None
                ):
                    ok_all = False
            if ok_all:
                self._publish_sent(str(chat_id).strip(), cleaned, "")
            return ok_all
        return self.send(str(chat_id).strip(), cleaned)

    def send_with_id(
        self,
        channel: str,
        content: str,
        *,
        parse_mode: Optional[str] = None,
        plain_fallback: Optional[str] = None,
        publish: bool = True,
    ) -> Optional[int]:
        """Send a single Telegram message and return its Bot API ``message_id``."""
        if not self._token or not content:
            return None
        try:
            import httpx

            chat_id = str(channel).strip()
            url = f"https://api.telegram.org/bot{self._token}/sendMessage"
            payload: Dict[str, Any] = {"chat_id": chat_id, "text": content}
            effective_mode = (
                parse_mode if parse_mode is not None else (self._parse_mode or None)
            )
            if effective_mode:
                payload["parse_mode"] = effective_mode
            resp = httpx.post(url, json=payload, timeout=10.0)
            if (
                resp.status_code >= 300
                and effective_mode
                and "can't parse entities" in resp.text.lower()
            ):
                logger.warning(
                    "Telegram rejected %s formatting, retrying plain text: %s",
                    effective_mode,
                    resp.text,
                )
                resp = httpx.post(
                    url,
                    json={"chat_id": chat_id, "text": plain_fallback or content},
                    timeout=10.0,
                )
            if resp.status_code >= 300:
                logger.warning(
                    "Telegram sendMessage returned %d: %s",
                    resp.status_code,
                    resp.text,
                )
                return None
            data = resp.json()
            msg_id = (data.get("result") or {}).get("message_id")
            if publish:
                self._publish_sent(chat_id, plain_fallback or content, "")
            return int(msg_id) if msg_id is not None else None
        except Exception:
            logger.debug("Telegram send_with_id failed", exc_info=True)
            return None

    def edit_message_text(
        self,
        channel: str,
        message_id: int,
        content: str,
        *,
        parse_mode: Optional[str] = None,
        plain_fallback: Optional[str] = None,
    ) -> Tuple[bool, float]:
        """Edit an existing Telegram message in place.

        Returns ``(succeeded, retry_after_seconds)``.
        """
        if not self._token or not message_id or not content:
            return False, 0.0
        try:
            import httpx

            chat_id = str(channel).strip()
            url = f"https://api.telegram.org/bot{self._token}/editMessageText"
            payload: Dict[str, Any] = {
                "chat_id": chat_id,
                "message_id": int(message_id),
                "text": content,
            }
            if parse_mode:
                payload["parse_mode"] = parse_mode
            resp = httpx.post(url, json=payload, timeout=10.0)
            if resp.status_code == 429:
                retry_after = 2.0
                try:
                    retry_after = float(
                        (resp.json().get("parameters") or {}).get("retry_after", 2.0)
                    )
                except Exception:  # noqa: BLE001
                    pass
                return False, max(0.5, retry_after)
            if resp.status_code >= 300:
                body_lower = resp.text.lower()
                if "message is not modified" in body_lower:
                    return True, 0.0
                if parse_mode and "can't parse entities" in body_lower:
                    plain_resp = httpx.post(
                        url,
                        json={
                            "chat_id": chat_id,
                            "message_id": int(message_id),
                            "text": plain_fallback or content,
                        },
                        timeout=10.0,
                    )
                    plain_ok = plain_resp.status_code < 300
                    not_modified = "message is not modified" in plain_resp.text.lower()
                    if plain_ok or not_modified:
                        return True, 0.0
                return False, 0.0
            return True, 0.0
        except Exception:
            logger.debug("Telegram edit_message_text failed", exc_info=True)
            return False, 0.0

    def send_chat_action(self, chat_id: str, action: str = "typing") -> bool:
        """Send a transient Telegram chat action (e.g. ``typing``)."""
        if not self._token or not chat_id:
            return False
        try:
            import httpx

            url = f"https://api.telegram.org/bot{self._token}/sendChatAction"
            resp = httpx.post(
                url,
                json={"chat_id": str(chat_id).strip(), "action": action},
                timeout=5.0,
            )
            return resp.status_code < 300
        except Exception:
            return False

    # -- send / receive --------------------------------------------------------

    def send(
        self,
        channel: str,
        content: str,
        *,
        conversation_id: str = "",
        metadata: Dict[str, Any] | None = None,
    ) -> bool:
        """Send a message to a Telegram chat via the Bot API."""
        if not self._token:
            logger.warning("Cannot send: no Telegram bot token")
            return False

        try:
            import httpx

            _TELEGRAM_MAX_LEN = 4096
            url = f"https://api.telegram.org/bot{self._token}/sendMessage"
            # Canonical channel send contract (see BaseChannel.send): the first
            # positional ``channel`` arg is the DESTINATION (the Telegram chat
            # id).  ``conversation_id`` is the inbound message id used as a
            # reply/thread reference (``reply_to_message_id``).  We fall back to
            # ``conversation_id`` as the chat id only when ``channel`` is empty,
            # for backwards compatibility with legacy callers that passed the
            # chat id via ``conversation_id``.
            chat_id = channel or conversation_id
            reply_to = conversation_id if (channel and conversation_id) else ""
            chunks = textwrap.wrap(
                content,
                width=_TELEGRAM_MAX_LEN,
                break_long_words=True,
                replace_whitespace=False,
            )
            if not chunks:
                # Empty content wraps to an empty chunk list -- there is
                # nothing to send, so this must not fall through to the
                # success path below and report a message that was never
                # transmitted (#783).
                return False
            for chunk in chunks:
                payload: Dict[str, Any] = {
                    "chat_id": chat_id,
                    "text": chunk,
                }
                if self._parse_mode:
                    payload["parse_mode"] = self._parse_mode
                if reply_to:
                    payload["reply_to_message_id"] = reply_to

                resp = httpx.post(url, json=payload, timeout=10.0)
                if resp.status_code >= 300:
                    # Telegram rejects unparseable Markdown (lone asterisks,
                    # unclosed code fences, unescaped snake_case
                    # identifiers, etc.) with a 400 naming the cause in the
                    # response body. Retry once as plain text instead of
                    # dropping the message outright (#783).
                    if self._parse_mode and "can't parse entities" in resp.text.lower():
                        logger.warning(
                            "Telegram rejected Markdown formatting, "
                            "retrying as plain text: %s",
                            resp.text,
                        )
                        plain_payload = {
                            k: v for k, v in payload.items() if k != "parse_mode"
                        }
                        resp = httpx.post(url, json=plain_payload, timeout=10.0)
                    if resp.status_code >= 300:
                        logger.warning(
                            "Telegram API returned status %d: %s",
                            resp.status_code,
                            resp.text,
                        )
                        return False
            self._publish_sent(channel, content, conversation_id)
            return True
        except Exception:
            logger.debug("Telegram send failed", exc_info=True)
            return False

    def status(self) -> ChannelStatus:
        """Return the current connection status."""
        return self._status

    def list_channels(self) -> List[str]:
        """Return available channel identifiers."""
        return ["telegram"]

    def on_message(self, handler: ChannelHandler) -> None:
        """Register a callback for incoming messages."""
        self._handlers.append(handler)

    # -- internal helpers -------------------------------------------------------

    def _stop_requested(self, async_stop_event: asyncio.Event) -> bool:
        return self._stop_event.is_set() or async_stop_event.is_set()

    async def _run_stage_until_stopped(
        self,
        awaitable: Any,
        async_stop_event: asyncio.Event,
    ) -> bool:
        """Run one startup stage, cancelling it when disconnect wins the race."""
        if self._stop_requested(async_stop_event):
            close = getattr(awaitable, "close", None)
            if callable(close):
                close()
            return False

        stage_task = asyncio.create_task(awaitable)
        stop_task = asyncio.create_task(async_stop_event.wait())
        try:
            done, _ = await asyncio.wait(
                {stage_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if stop_task in done or self._stop_event.is_set():
                stage_task.cancel()
                await asyncio.gather(stage_task, return_exceptions=True)
                return False

            await stage_task
            return True
        finally:
            stop_task.cancel()
            await asyncio.gather(stop_task, return_exceptions=True)

    async def _shutdown_partially_initialized_app(
        self,
        app: Any,
        updater: Any,
    ) -> None:
        """Release PTB resources even when ``Application.initialize`` was cut short.

        PTB intentionally makes ``Application.shutdown`` a no-op until its
        initialize method reaches the final bookkeeping assignment.  A stop can
        arrive after the bot's HTTP clients are initialized but before that
        assignment, so explicitly shut down the partially initialized
        components in that narrow state.
        """
        app_initialized = getattr(app, "_initialized", None)
        try:
            await app.shutdown()
        finally:
            if app_initialized is False:
                seen: set[int] = set()
                for component in (
                    updater,
                    getattr(app, "update_processor", None),
                    getattr(app, "bot", None),
                ):
                    if component is None or id(component) in seen:
                        continue
                    seen.add(id(component))
                    shutdown = getattr(component, "shutdown", None)
                    if not callable(shutdown):
                        continue
                    try:
                        await shutdown()
                    except Exception:
                        logger.debug(
                            "Failed to clean up partially initialized "
                            "Telegram component",
                            exc_info=True,
                        )

    async def _run_polling_lifecycle(
        self,
        app: Any,
        async_stop_event: asyncio.Event,
    ) -> None:
        """Own PTB's lifecycle so no stop can disappear inside run_polling.

        ``Application.run_polling`` checks its private stop marker before
        ``Updater.start_polling`` but not after it. A disconnect in that await
        therefore used to be lost and the subsequent ``run_forever`` stranded
        the thread. Explicit boundaries make the shared stop request durable.
        """
        updater = getattr(app, "updater", None)
        if updater is None:
            raise RuntimeError("Telegram application has no updater")

        try:
            if not await self._run_stage_until_stopped(
                app.initialize(), async_stop_event
            ):
                return
            if getattr(app, "post_init", None) is not None:
                if not await self._run_stage_until_stopped(
                    app.post_init(app), async_stop_event
                ):
                    return

            if not await self._run_stage_until_stopped(
                updater.start_polling(drop_pending_updates=True),
                async_stop_event,
            ):
                return

            if not await self._run_stage_until_stopped(app.start(), async_stop_event):
                return

            await async_stop_event.wait()
        finally:
            if getattr(updater, "running", False):
                await updater.stop()
            if getattr(app, "running", False):
                await app.stop()
                if getattr(app, "post_stop", None) is not None:
                    await app.post_stop(app)
            await self._shutdown_partially_initialized_app(app, updater)
            if getattr(app, "post_shutdown", None) is not None:
                await app.post_shutdown(app)

    def _poll_loop(self) -> None:
        """Long-poll for updates using python-telegram-bot."""
        loop: Any | None = None
        app: Any | None = None
        try:
            from telegram.ext import ApplicationBuilder, MessageHandler, filters

            # This thread owns the loop and every PTB startup/shutdown phase.
            # Publishing the stop event lets disconnect wake it safely from
            # another thread without asking PTB to stop a half-started app.
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            async_stop_event = asyncio.Event()
            with self._runtime_lock:
                self._async_stop_event = async_stop_event
                self._loop = loop

            builder = ApplicationBuilder().token(self._token)
            if callable(getattr(type(builder), "concurrent_updates", None)):
                builder = builder.concurrent_updates(True)
            app = builder.build()
            with self._runtime_lock:
                self._app = app

            async def _handle_msg(update, context):
                msg = update.message
                if msg is None:
                    return
                cm = ChannelMessage(
                    channel="telegram",
                    sender=str(msg.from_user.id) if msg.from_user else "",
                    content=msg.text or "",
                    message_id=str(msg.message_id),
                    conversation_id=str(msg.chat.id),
                )
                # Enforce allow-list when configured
                if self._allowed_chat_ids:
                    _allowed = {
                        cid.strip()
                        for cid in self._allowed_chat_ids.split(",")
                        if cid.strip()
                    }
                    if cm.conversation_id not in _allowed:
                        logger.debug(
                            "Ignoring message from unlisted chat %s",
                            cm.conversation_id,
                        )
                        return
                for handler in self._handlers:
                    try:
                        await asyncio.to_thread(handler, cm)
                    except Exception:
                        logger.exception("Telegram handler error")
                if self._bus is not None:
                    self._bus.publish(
                        EventType.CHANNEL_MESSAGE_RECEIVED,
                        {
                            "channel": cm.channel,
                            "sender": cm.sender,
                            "content": cm.content,
                            "message_id": cm.message_id,
                        },
                    )

            app.add_handler(MessageHandler(filters.TEXT, _handle_msg))
            loop.run_until_complete(self._run_polling_lifecycle(app, async_stop_event))
        except Exception:
            logger.debug("Telegram poll loop error", exc_info=True)
            if not self._stop_event.is_set():
                self._status = ChannelStatus.ERROR
        finally:
            with self._runtime_lock:
                self._app = None
                self._async_stop_event = None
                self._loop = None
            if loop is not None and not loop.is_closed():
                asyncio.set_event_loop(None)
                loop.close()
            if self._stop_event.is_set():
                self._status = ChannelStatus.DISCONNECTED
            self._release_poller_lock()

    def _publish_sent(self, channel: str, content: str, conversation_id: str) -> None:
        """Publish a CHANNEL_MESSAGE_SENT event on the bus."""
        if self._bus is not None:
            self._bus.publish(
                EventType.CHANNEL_MESSAGE_SENT,
                {
                    "channel": channel,
                    "content": content,
                    "conversation_id": conversation_id,
                },
            )


class TelegramUnifiedBridge:
    """Routes incoming Telegram messages via unified chat + retrieval."""

    def __init__(self, app: Any, channel: TelegramChannel) -> None:
        self._app = app
        self._channel = channel
        self._active_tasks: Dict[str, asyncio.Task[Any]] = {}
        self._stop_requested_tasks: set[int] = set()

    def _default_model(self) -> str:
        try:
            from openjarvis.server.assistant_routes import _read_assistant_prefs

            prefs = _read_assistant_prefs()
            pinned = str(prefs.get("telegram_default_model", "") or "").strip()
            if pinned:
                return pinned
        except Exception:  # noqa: BLE001
            pass
        return str(getattr(self._app.state, "model", "") or "")

    def _list_available_models(self) -> List[str]:
        engine = getattr(self._app.state, "engine", None)
        if engine is None:
            return []
        try:
            models = engine.list_models()
            return [str(m) for m in (models or []) if str(m).strip()]
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def _clean_reply_text(result: Any) -> str:
        """Extract reply preserving ``<think>`` tags for UI/Telegram dropdowns."""
        if isinstance(result, dict):
            raw = result.get("content", "")
            extra_reasoning = (
                result.get("reasoning") or result.get("reasoning_content") or ""
            )
        else:
            raw = getattr(result, "content", str(result))
            extra_reasoning = (
                getattr(result, "reasoning", None)
                or getattr(result, "reasoning_content", None)
                or ""
            )
        reasoning, answer, _ = split_think_blocks(
            str(raw or ""), str(extra_reasoning or "")
        )
        return format_persisted_reply(reasoning, answer)

    async def _typing_heartbeat(self, chat_id: str) -> None:
        """Keep Telegram's typing indicator alive during long local/cloud turns."""
        while True:
            await asyncio.sleep(4.0)
            await asyncio.to_thread(self._channel.send_chat_action, chat_id, "typing")

    def handle_incoming_sync(self, cm: ChannelMessage) -> None:
        """Callback registered on TelegramChannel.on_message() (poller thread)."""
        hub = getattr(self._app.state, "event_hub", None)
        loop = getattr(hub, "_loop", None) if hub is not None else None
        if loop is not None and not loop.is_closed():
            fut = asyncio.run_coroutine_threadsafe(self.handle_incoming_async(cm), loop)
            try:
                fut.result(timeout=630.0)
            except Exception:  # noqa: BLE001
                logger.exception("Telegram unified message handler failed")
        else:
            asyncio.run(self.handle_incoming_async(cm))

    async def handle_incoming_async(self, cm: ChannelMessage) -> str:
        """Process a Telegram message or slash command asynchronously."""
        chat_id = str(cm.conversation_id).strip()
        text = (cm.content or "").strip()
        if not text:
            return ""

        store = getattr(self._app.state, "conversation_store", None)
        if store is None:
            from openjarvis.server.conversation_store import ConversationStore

            store = ConversationStore()
            self._app.state.conversation_store = store

        hub = getattr(self._app.state, "event_hub", None)
        cmd = text.split()[0].split("@")[0].lower() if text.startswith("/") else ""

        # -- Slash commands -------------------------------------------------
        if cmd in ("/stop", "/cancel"):
            active_task = self._active_tasks.get(chat_id)
            if active_task is not None and not active_task.done():
                self._stop_requested_tasks.add(id(active_task))
                active_task.cancel()
                try:
                    await asyncio.wait_for(asyncio.shield(active_task), timeout=5.0)
                except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                    pass
                reply = "Stopped active generation."
            else:
                reply = "No active task is currently running."
            await asyncio.to_thread(self._channel.send_chunked_sync, chat_id, reply)
            return reply

        if cmd == "/new":
            active_task = self._active_tasks.get(chat_id)
            if active_task is not None and not active_task.done():
                self._stop_requested_tasks.add(id(active_task))
                active_task.cancel()
                await asyncio.gather(active_task, return_exceptions=True)
            new_conv = store.archive_telegram_thread(
                chat_id, default_model_id=self._default_model()
            )
            if hub is not None:
                hub.publish_threadsafe(
                    {
                        "type": "conversation_updated",
                        "conversation_id": new_conv["id"],
                        "conversation": new_conv,
                    }
                )
            reply = "Started a fresh conversation thread. Previous thread archived."
            await asyncio.to_thread(self._channel.send_chunked_sync, chat_id, reply)
            return reply

        conv = store.get_or_create_active_telegram_thread(
            chat_id, default_model_id=self._default_model()
        )
        conv_id = conv["id"]

        if cmd == "/model":
            arg = text.split(None, 1)[1].strip() if len(text.split(None, 1)) > 1 else ""
            models = self._list_available_models()
            if not arg:
                current = conv.get("model_id") or self._default_model() or "(default)"
                listing = (
                    "\n".join(f"- {m}" for m in models[:20]) or "(no models discovered)"
                )
                reply = (
                    f"Current model: {current}\n\n"
                    f"Available models:\n{listing}\n\n"
                    "Use /model <id> to switch."
                )
            else:
                updated = store.update_conversation(conv_id, model_id=arg)
                if hub is not None and updated is not None:
                    hub.publish_threadsafe(
                        {
                            "type": "conversation_updated",
                            "conversation_id": conv_id,
                            "conversation": updated,
                        }
                    )
                reply = f"Switched this thread's model to: {arg}"
            await asyncio.to_thread(self._channel.send_chunked_sync, chat_id, reply)
            return reply

        if cmd == "/extract":
            from openjarvis.server.conversation_routes import (
                run_fact_extraction_for_conversation,
            )

            try:
                res = await run_fact_extraction_for_conversation(self._app, conv_id)
                reply = (
                    f"Extracted facts from {res.get('extracted_turns', 0)} turn(s): "
                    f"+{res.get('added', 0)} added, {res.get('updated', 0)} updated."
                )
            except Exception as exc:  # noqa: BLE001
                reply = f"Fact extraction failed: {exc}"
            await asyncio.to_thread(self._channel.send_chunked_sync, chat_id, reply)
            return reply

        # Cancel any still-running generation for this chat before starting a new one
        current_task = asyncio.current_task()
        prev_task = self._active_tasks.get(chat_id)
        if (
            prev_task is not None
            and not prev_task.done()
            and prev_task is not current_task
        ):
            self._stop_requested_tasks.add(id(prev_task))
            prev_task.cancel()
            await asyncio.gather(prev_task, return_exceptions=True)

        if current_task is not None:
            self._active_tasks[chat_id] = current_task

        # -- Unified chat + retrieval pipeline ------------------------------
        user_msg = store.add_message(
            conv_id, "user", text, model_id=conv.get("model_id", "")
        )
        if hub is not None:
            hub.publish_threadsafe(
                {
                    "type": "message_created",
                    "conversation_id": conv_id,
                    "message": user_msg,
                    "conversation": store.get_conversation(
                        conv_id, include_messages=False
                    ),
                }
            )

        # Stage 1+2 Retrieval strictly BEFORE model inference (outside energy bracket)
        provenance = None
        system_context = ""
        reply_text = ""
        stream_msg_id = f"tg-stream-{uuid.uuid4().hex[:12]}"
        live_msg_id: Optional[int] = None
        chosen_model = conv.get("model_id") or self._default_model()

        await asyncio.to_thread(self._channel.send_chat_action, chat_id, "typing")
        typing_task = asyncio.create_task(self._typing_heartbeat(chat_id))
        stop_editor = asyncio.Event()
        editor_dirty = asyncio.Event()
        editor_task: Optional[asyncio.Task[None]] = None

        reasoning_parts: List[str] = []
        content_parts: List[str] = []
        last_sse_ts = 0.0
        last_tg_html = ""

        send_with_id = getattr(self._channel, "send_with_id", None)
        edit_msg = getattr(self._channel, "edit_message_text", None)
        raw_tok = getattr(self._channel, "_token", "")
        supports_live_tg = (
            callable(send_with_id)
            and callable(edit_msg)
            and isinstance(raw_tok, str)
            and bool(raw_tok)
        )

        def _publish_sse_delta(
            *, force: bool = False, status: str = "streaming"
        ) -> None:
            nonlocal last_sse_ts
            if hub is None:
                return
            now = time.monotonic()
            if not force and (now - last_sse_ts) < 0.15:
                return
            last_sse_ts = now
            reasoning, answer, _ = split_think_blocks(
                "".join(content_parts), "".join(reasoning_parts)
            )
            persisted = format_persisted_reply(reasoning, answer, allow_empty=True)
            hub.publish_threadsafe(
                {
                    "type": "message_streaming",
                    "conversation_id": conv_id,
                    "message_id": stream_msg_id,
                    "content": persisted,
                    "reasoning": reasoning,
                    "model_id": chosen_model,
                    "status": status,
                    "conversation": store.get_conversation(
                        conv_id, include_messages=False
                    ),
                }
            )

        async def _tg_live_editor() -> None:
            nonlocal live_msg_id, last_tg_html
            while not stop_editor.is_set():
                wait_dirty = asyncio.create_task(editor_dirty.wait())
                wait_stop = asyncio.create_task(stop_editor.wait())
                _done, pending = await asyncio.wait(
                    {wait_dirty, wait_stop},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                if stop_editor.is_set():
                    break
                editor_dirty.clear()

                raw_text = "".join(content_parts)
                extra_r = "".join(reasoning_parts)
                html_text, parse_mode, plain_text = format_telegram_message(
                    raw_text, extra_reasoning=extra_r, streaming=True
                )
                if not html_text.strip() or html_text == last_tg_html:
                    continue

                retry_delay = 1.0
                if live_msg_id is None:
                    msg_id = await asyncio.to_thread(
                        send_with_id,
                        chat_id,
                        html_text,
                        parse_mode=parse_mode,
                        plain_fallback=plain_text,
                        publish=False,
                    )
                    if msg_id is not None:
                        live_msg_id = msg_id
                        last_tg_html = html_text
                else:
                    ok, retry_after = await asyncio.to_thread(
                        edit_msg,
                        chat_id,
                        live_msg_id,
                        html_text,
                        parse_mode=parse_mode,
                        plain_fallback=plain_text,
                    )
                    if ok:
                        last_tg_html = html_text
                    if retry_after > 0:
                        retry_delay = max(retry_delay, retry_after)

                try:
                    await asyncio.wait_for(stop_editor.wait(), timeout=retry_delay)
                except asyncio.TimeoutError:
                    pass

        try:
            if conv.get("memory_enabled", True):
                retriever = getattr(self._app.state, "unified_retriever", None)
                if retriever is not None:
                    try:
                        bundle = await asyncio.to_thread(
                            retriever.retrieve, text, memory_enabled=True
                        )
                        system_context = bundle.system_context
                        if bundle.provenance.get(
                            "chunk_count"
                        ) or bundle.provenance.get("fact_count"):
                            provenance = bundle.provenance
                    except Exception:  # noqa: BLE001
                        logger.debug("Telegram retrieval failed", exc_info=True)

            # Build message history (omit old assistant <think> traces to save context)
            from openjarvis.core.types import Message, Role

            full_conv = store.get_conversation(conv_id, include_messages=True) or conv
            history = full_conv.get("messages", [])[-20:]
            llm_msgs: List[Message] = []
            if system_context:
                llm_msgs.append(Message(role=Role.SYSTEM, content=system_context))
            for m in history:
                role_val = Role.USER if m["role"] == "user" else Role.ASSISTANT
                msg_content = str(m.get("content", "") or "")
                if role_val == Role.ASSISTANT:
                    _r, clean_hist, _ = split_think_blocks(msg_content)
                    msg_content = clean_hist or msg_content
                llm_msgs.append(Message(role=role_val, content=msg_content))

            engine = getattr(self._app.state, "engine", None)
            if engine is None:
                reply_text = "Error: inference engine is not configured."
            else:
                try:
                    from openjarvis.server.assistant_routes import (
                        ensure_model_provider_for_request,
                    )

                    await asyncio.to_thread(
                        ensure_model_provider_for_request, self._app, chosen_model
                    )
                except Exception:  # noqa: BLE001
                    pass

                gate = None
                try:
                    from openjarvis.engine.llamacpp_launcher import (
                        get_llamacpp_launcher,
                    )
                    from openjarvis.server.routes import _is_local_llama_request

                    if _is_local_llama_request(engine, chosen_model):
                        gate = get_llamacpp_launcher().stream_gate
                except Exception:  # noqa: BLE001
                    gate = None

                if supports_live_tg:
                    editor_task = asyncio.create_task(_tg_live_editor())

                async def _consume_stream() -> None:
                    has_explicit_stream = any(
                        "stream_full" in cls.__dict__ for cls in type(engine).__mro__
                    ) or "stream_full" in getattr(engine, "__dict__", {})
                    stream_full_fn = (
                        getattr(engine, "stream_full", None)
                        if has_explicit_stream
                        else None
                    )
                    if callable(stream_full_fn):
                        try:
                            async for chunk in stream_full_fn(
                                llm_msgs,
                                model=chosen_model,
                                max_tokens=4096,
                            ):
                                r_delta = getattr(chunk, "reasoning", None)
                                c_delta = getattr(chunk, "content", None)
                                changed = False
                                if r_delta:
                                    reasoning_parts.append(str(r_delta))
                                    changed = True
                                if c_delta:
                                    content_parts.append(str(c_delta))
                                    changed = True
                                if changed:
                                    _publish_sse_delta()
                                    editor_dirty.set()
                            return
                        except (AttributeError, NotImplementedError):
                            pass

                    result = await asyncio.to_thread(
                        engine.generate,
                        llm_msgs,
                        model=chosen_model,
                        max_tokens=4096,
                    )
                    cleaned = self._clean_reply_text(result)
                    content_parts.clear()
                    content_parts.append(cleaned)

                async def _run_generate() -> None:
                    if gate is not None:
                        async with gate.chat_stream():
                            await _consume_stream()
                    else:
                        await _consume_stream()

                try:
                    async with asyncio.timeout(600.0):
                        await _run_generate()
                    reasoning, answer, _ = split_think_blocks(
                        "".join(content_parts), "".join(reasoning_parts)
                    )
                    reply_text = format_persisted_reply(reasoning, answer)
                except asyncio.CancelledError:
                    was_stopped = (
                        current_task is not None
                        and id(current_task) in self._stop_requested_tasks
                    )
                    if not was_stopped:
                        raise
                    reasoning, answer, _ = split_think_blocks(
                        "".join(content_parts), "".join(reasoning_parts)
                    )
                    stopped_answer = (
                        f"{answer}\n\n⏹️ Stopped." if answer else "⏹️ Stopped."
                    )
                    reply_text = format_persisted_reply(reasoning, stopped_answer)
                except asyncio.TimeoutError:
                    reply_text = (
                        f"Timed out waiting for response from "
                        f"{chosen_model or 'model'} after 600s. "
                        "Try a faster model with /model or in Settings."
                    )
                except Exception as exc:  # noqa: BLE001
                    reply_text = f"Error generating response: {exc}"
        finally:
            if current_task is not None:
                if self._active_tasks.get(chat_id) is current_task:
                    self._active_tasks.pop(chat_id, None)
                self._stop_requested_tasks.discard(id(current_task))

            stop_editor.set()
            typing_task.cancel()
            cleanup: List[Any] = [typing_task]
            if editor_task is not None:
                cleanup.append(editor_task)
            await asyncio.gather(*cleanup, return_exceptions=True)

        asst_msg = store.add_message(
            conv_id,
            "assistant",
            reply_text,
            model_id=chosen_model,
            context=provenance,
        )
        if hub is not None:
            hub.publish_threadsafe(
                {
                    "type": "message_created",
                    "conversation_id": conv_id,
                    "replaces_message_id": stream_msg_id,
                    "message": asst_msg,
                    "conversation": store.get_conversation(
                        conv_id, include_messages=False
                    ),
                }
            )

        if live_msg_id is not None and callable(edit_msg):
            segments = split_telegram_final_messages(reply_text)
            first_text, first_mode, first_plain = segments[0]
            await asyncio.to_thread(
                edit_msg,
                chat_id,
                live_msg_id,
                first_text,
                parse_mode=first_mode,
                plain_fallback=first_plain,
            )
            for extra_text, extra_mode, extra_plain in segments[1:]:
                if callable(send_with_id):
                    await asyncio.to_thread(
                        send_with_id,
                        chat_id,
                        extra_text,
                        parse_mode=extra_mode,
                        plain_fallback=extra_plain,
                        publish=False,
                    )
            self._channel._publish_sent(chat_id, reply_text, "")
        else:
            await asyncio.to_thread(
                self._channel.send_chunked_sync, chat_id, reply_text
            )

        return reply_text


__all__ = [
    "TelegramChannel",
    "TelegramUnifiedBridge",
    "format_persisted_reply",
    "format_telegram_message",
    "mask_bot_token",
    "normalize_bot_token",
    "parse_allowed_chat_ids",
    "split_telegram_final_messages",
    "split_think_blocks",
    "validate_bot_token",
]
