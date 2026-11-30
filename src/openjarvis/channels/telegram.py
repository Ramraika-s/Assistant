"""TelegramChannel — native Telegram Bot API adapter."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
import textwrap
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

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


def parse_allowed_chat_ids(raw: Any) -> List[str]:
    """Parse and validate non-empty numeric Telegram chat IDs as stripped strings."""
    if isinstance(raw, (list, tuple, set)):
        parts = [str(item).strip() for item in raw if str(item).strip()]
    else:
        parts = [p.strip() for p in str(raw or "").split(",") if p.strip()]
    if not parts:
        raise ValueError(
            "allowed_chat_ids is required and must contain at least one numeric "
            "Telegram chat ID"
        )
    invalid = [p for p in parts if not re.fullmatch(r"-?\d+", p)]
    if invalid:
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
    tok = (bot_token or "").strip()
    if not tok:
        raise ValueError("bot_token is required")
    import httpx

    url = f"https://api.telegram.org/bot{tok}/getMe"
    try:
        resp = httpx.get(url, timeout=10.0)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Could not reach Telegram API: {exc}") from exc
    if resp.status_code != 200:
        raise ValueError(
            f"Telegram getMe failed (HTTP {resp.status_code}): {resp.text[:200]}"
        )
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

    def disconnect(self) -> None:
        """Stop the listener thread.

        The listener owns every async startup/shutdown phase. ``disconnect``
        only publishes a stop request onto that owned loop, which is observed
        between initialize, polling startup, and application startup as well
        as during steady-state polling. Status is only reported DISCONNECTED
        once the thread has actually terminated.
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
                self._listener_thread.join(timeout=5.0)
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
        """Send text to *chat_id* with 4096-char chunking and plain-text fallback."""
        return self.send(str(chat_id).strip(), text)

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

            app = ApplicationBuilder().token(self._token).build()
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
                        handler(cm)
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

    def handle_incoming_sync(self, cm: ChannelMessage) -> None:
        """Callback registered on TelegramChannel.on_message() (poller thread)."""
        hub = getattr(self._app.state, "event_hub", None)
        loop = getattr(hub, "_loop", None) if hub is not None else None
        if loop is not None and not loop.is_closed():
            fut = asyncio.run_coroutine_threadsafe(self.handle_incoming_async(cm), loop)
            try:
                fut.result(timeout=180.0)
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

        # -- Slash commands -------------------------------------------------
        if text.startswith("/new"):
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

        if text.startswith("/model"):
            arg = text[len("/model") :].strip()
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

        if text.startswith("/extract"):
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

        # Stage 1+2 Retrieval strictly BEFORE engine.generate() (outside energy bracket)
        provenance = None
        system_context = ""
        if conv.get("memory_enabled", True):
            retriever = getattr(self._app.state, "unified_retriever", None)
            if retriever is not None:
                try:
                    bundle = await asyncio.to_thread(
                        retriever.retrieve, text, memory_enabled=True
                    )
                    system_context = bundle.system_context
                    if bundle.provenance.get("chunk_count") or bundle.provenance.get(
                        "fact_count"
                    ):
                        provenance = bundle.provenance
                except Exception:  # noqa: BLE001
                    logger.debug("Telegram retrieval failed", exc_info=True)

        # Build message history
        from openjarvis.core.types import Message, Role

        full_conv = store.get_conversation(conv_id, include_messages=True) or conv
        history = full_conv.get("messages", [])[-20:]
        llm_msgs: List[Message] = []
        if system_context:
            llm_msgs.append(Message(role=Role.SYSTEM, content=system_context))
        for m in history:
            role_val = Role.USER if m["role"] == "user" else Role.ASSISTANT
            llm_msgs.append(Message(role=role_val, content=m["content"]))

        chosen_model = conv.get("model_id") or self._default_model()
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
                from openjarvis.engine.llamacpp_launcher import get_llamacpp_launcher
                from openjarvis.server.routes import _is_local_llama_request

                if _is_local_llama_request(engine, chosen_model):
                    gate = get_llamacpp_launcher().stream_gate
            except Exception:  # noqa: BLE001
                gate = None

            try:
                if gate is not None:
                    async with gate.chat_stream():
                        result = await asyncio.to_thread(
                            engine.generate, llm_msgs, model=chosen_model
                        )
                else:
                    result = await asyncio.to_thread(
                        engine.generate, llm_msgs, model=chosen_model
                    )
                reply_text = (
                    result.get("content", "")
                    if isinstance(result, dict)
                    else getattr(result, "content", str(result))
                ) or "No response generated."
            except Exception as exc:  # noqa: BLE001
                reply_text = f"Error generating response: {exc}"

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
                    "message": asst_msg,
                    "conversation": store.get_conversation(
                        conv_id, include_messages=False
                    ),
                }
            )
        await asyncio.to_thread(self._channel.send_chunked_sync, chat_id, reply_text)
        return reply_text


__all__ = [
    "TelegramChannel",
    "TelegramUnifiedBridge",
    "mask_bot_token",
    "parse_allowed_chat_ids",
    "validate_bot_token",
]
