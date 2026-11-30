"""REST routes and SSE Event Hub for server-side conversations.db."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, AsyncIterator, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)

conversation_router = APIRouter(prefix="/v1/conversations", tags=["conversations"])


class ConversationEventHub:
    """In-process pub/sub hub for SSE broadcasting to Web UI clients."""

    def __init__(self) -> None:
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._subscribers: set[asyncio.Queue[Dict[str, Any]]] = set()

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def publish(self, event: Dict[str, Any]) -> None:
        for q in list(self._subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                except Exception:  # noqa: BLE001
                    pass

    def publish_threadsafe(self, event: Dict[str, Any]) -> None:
        """Safely publish an SSE event from any background thread (e.g. Telegram)."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._enqueue_on_loop, event)
        except RuntimeError:
            pass

    def _enqueue_on_loop(self, event: Dict[str, Any]) -> None:
        for q in list(self._subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                except Exception:  # noqa: BLE001
                    pass

    async def subscribe(
        self, request: Request, *, keepalive_seconds: float = 20.0
    ) -> AsyncIterator[str]:
        q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._subscribers.add(q)
        try:
            # Initial handshake comment so browsers fire EventSource.onopen immediately
            yield ": connected\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(q.get(), timeout=keepalive_seconds)
                    ev_type = str(event.get("type", "message"))
                    payload = json.dumps(event, ensure_ascii=False)
                    yield f"event: {ev_type}\ndata: {payload}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            self._subscribers.discard(q)


def _get_store(request: Request):
    store = getattr(request.app.state, "conversation_store", None)
    if store is None:
        from openjarvis.server.conversation_store import ConversationStore

        store = ConversationStore()
        request.app.state.conversation_store = store
    return store


def _get_hub(request: Request) -> ConversationEventHub:
    hub = getattr(request.app.state, "event_hub", None)
    if hub is None:
        hub = ConversationEventHub()
        try:
            hub.set_loop(asyncio.get_running_loop())
        except RuntimeError:
            pass
        request.app.state.event_hub = hub
    return hub


def _get_fact_store(request: Request):
    store = getattr(request.app.state, "fact_store", None)
    if store is None:
        from openjarvis.memory.store import LocalFactStore

        store = LocalFactStore()
        request.app.state.fact_store = store
    return store


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class ConversationCreateRequest(BaseModel):
    id: Optional[str] = None
    title: str = "New chat"
    model_id: str = ""
    memory_enabled: bool = True


class ConversationPatchRequest(BaseModel):
    title: Optional[str] = None
    model_id: Optional[str] = None
    memory_enabled: Optional[bool] = None
    telegram_active: Optional[bool] = None


class MessageAppendRequest(BaseModel):
    id: Optional[str] = None
    role: str
    content: str
    model_id: str = ""
    context: Optional[Dict[str, Any]] = None
    tok_per_sec: Optional[float] = None
    latency_ms: Optional[float] = None
    mirror_to_telegram: bool = True


class ExtractFactsRequest(BaseModel):
    model: Optional[str] = None


# ---------------------------------------------------------------------------
# SSE Endpoint (registered before /{conv_id} so "/events" never matches conv_id)
# ---------------------------------------------------------------------------


@conversation_router.get("/events")
async def conversation_events(request: Request):
    """Server-Sent Events stream for real-time conversation & Telegram sync."""
    hub = _get_hub(request)
    try:
        hub.set_loop(asyncio.get_running_loop())
    except RuntimeError:
        pass
    return StreamingResponse(
        hub.subscribe(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@conversation_router.get("/search")
def search_conversations(request: Request, q: str = "", limit: int = 20):
    """Full-text search across all Web UI and Telegram messages."""
    store = _get_store(request)
    if not q.strip():
        return {"results": []}
    return {"results": store.search(q.strip(), limit=limit)}


# ---------------------------------------------------------------------------
# CRUD Endpoints
# ---------------------------------------------------------------------------


@conversation_router.get("")
def list_conversations(request: Request, limit: int = 100):
    store = _get_store(request)
    return {"conversations": store.list_conversations(limit=limit)}


@conversation_router.post("")
async def create_conversation(body: ConversationCreateRequest, request: Request):
    store = _get_store(request)
    conv = store.create_conversation(
        conv_id=body.id,
        title=body.title,
        model_id=body.model_id,
        memory_enabled=body.memory_enabled,
    )
    await _get_hub(request).publish(
        {
            "type": "conversation_updated",
            "conversation_id": conv["id"],
            "conversation": conv,
        }
    )
    return conv


@conversation_router.get("/{conv_id}")
def get_conversation(conv_id: str, request: Request):
    store = _get_store(request)
    conv = store.get_conversation(conv_id, include_messages=True)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@conversation_router.patch("/{conv_id}")
async def patch_conversation(
    conv_id: str, body: ConversationPatchRequest, request: Request
):
    store = _get_store(request)
    conv = store.update_conversation(
        conv_id,
        title=body.title,
        model_id=body.model_id,
        memory_enabled=body.memory_enabled,
        telegram_active=body.telegram_active,
    )
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    await _get_hub(request).publish(
        {
            "type": "conversation_updated",
            "conversation_id": conv_id,
            "conversation": conv,
        }
    )
    return conv


@conversation_router.delete("/{conv_id}")
async def delete_conversation(conv_id: str, request: Request):
    store = _get_store(request)
    if not store.delete_conversation(conv_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    await _get_hub(request).publish(
        {"type": "conversation_deleted", "conversation_id": conv_id}
    )
    return {"status": "deleted", "id": conv_id}


@conversation_router.post("/{conv_id}/messages")
async def append_message(conv_id: str, body: MessageAppendRequest, request: Request):
    """Persist a message and mirror to Telegram if this is an active Telegram thread."""
    store = _get_store(request)
    conv = store.get_conversation(conv_id, include_messages=False)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    msg = store.add_message(
        conv_id,
        body.role,
        body.content,
        msg_id=body.id,
        model_id=body.model_id,
        context=body.context,
        tok_per_sec=body.tok_per_sec,
        latency_ms=body.latency_ms,
    )
    updated_conv = store.get_conversation(conv_id, include_messages=False)
    await _get_hub(request).publish(
        {
            "type": "message_created",
            "conversation_id": conv_id,
            "message": msg,
            "conversation": updated_conv,
        }
    )

    # Bidirectional mirror: Web UI -> Telegram (only when telegram_active == True)
    if (
        body.mirror_to_telegram
        and conv.get("source") == "telegram"
        and conv.get("telegram_active")
        and conv.get("external_chat_id")
    ):
        telegram_ch = getattr(request.app.state, "telegram_channel", None)
        if telegram_ch is not None:
            chat_id = str(conv["external_chat_id"])
            text = f"💻 You: {body.content}" if body.role == "user" else body.content
            try:
                await asyncio.to_thread(telegram_ch.send_chunked_sync, chat_id, text)
            except Exception:  # noqa: BLE001
                logger.warning(
                    "Failed to mirror Web UI message to Telegram", exc_info=True
                )

    return msg


# ---------------------------------------------------------------------------
# Fact Extraction & Snooze
# ---------------------------------------------------------------------------


@conversation_router.post("/{conv_id}/snooze-extraction")
async def snooze_extraction(conv_id: str, request: Request):
    """Snooze inline fact extraction bar without losing unextracted turns."""
    store = _get_store(request)
    conv = store.snooze_extraction(conv_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    await _get_hub(request).publish(
        {
            "type": "conversation_updated",
            "conversation_id": conv_id,
            "conversation": conv,
        }
    )
    return conv


async def run_fact_extraction_for_conversation(
    app: Any,
    conv_id: str,
    *,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Run structured ADD/UPDATE/NOOP fact extraction for all unextracted turns."""
    store = getattr(app.state, "conversation_store", None)
    if store is None:
        return {"added": 0, "updated": 0, "noop": 0, "extracted_turns": 0}

    conv = store.get_conversation(conv_id, include_messages=False)
    if conv is None:
        return {"added": 0, "updated": 0, "noop": 0, "extracted_turns": 0}

    unextracted = store.get_unextracted_messages(conv_id)
    if not unextracted:
        return {"added": 0, "updated": 0, "noop": 0, "extracted_turns": 0}

    engine = getattr(app.state, "engine", None)
    if engine is None:
        raise RuntimeError("No inference engine configured")

    chosen_model = (
        (model or "").strip()
        or conv.get("model_id", "").strip()
        or getattr(app.state, "model", "")
    )

    from openjarvis.memory.extractor import FactExtractor

    fact_store = getattr(app.state, "fact_store", None)
    if fact_store is None:
        from openjarvis.memory.store import LocalFactStore

        fact_store = LocalFactStore()
        app.state.fact_store = fact_store

    existing_facts = fact_store.list()
    turns = [{"role": m["role"], "content": m["content"]} for m in unextracted]

    # Coordinate with :8080 stream gate so local extraction never collides with
    # active chat streams or context preset reloads.
    is_cloud = chosen_model.startswith(("nim:", "cloud:"))
    if not is_cloud:
        try:
            from openjarvis.server.routes import _uses_direct_cloud_router

            if _uses_direct_cloud_router(engine, chosen_model):
                is_cloud = True
        except Exception:  # noqa: BLE001
            pass
    gate = None
    if not is_cloud:
        try:
            from openjarvis.engine.llamacpp_launcher import get_llamacpp_launcher

            gate = get_llamacpp_launcher().stream_gate
        except Exception:  # noqa: BLE001
            gate = None

    extractor = FactExtractor(engine, model=chosen_model)
    if gate is not None:
        async with gate.background_extraction():
            ops = await asyncio.to_thread(
                extractor.extract_operations,
                turns,
                existing_facts,
                task_type="extraction",
            )
    else:
        ops = await asyncio.to_thread(
            extractor.extract_operations,
            turns,
            existing_facts,
            task_type="extraction",
        )

    counts = fact_store.apply_operations(ops, source=f"conv:{conv_id[:8]}")
    last_msg_id = unextracted[-1]["id"]
    updated_conv = store.mark_extracted(conv_id, last_msg_id)

    hub = getattr(app.state, "event_hub", None)
    result = {
        **counts,
        "extracted_turns": sum(1 for m in unextracted if m["role"] == "user"),
        "conversation": updated_conv,
    }
    if hub is not None:
        await hub.publish(
            {
                "type": "extraction_completed",
                "conversation_id": conv_id,
                **counts,
                "conversation": updated_conv,
            }
        )
    return result


@conversation_router.post("/{conv_id}/extract-facts")
async def extract_facts_endpoint(
    conv_id: str,
    request: Request,
    body: Optional[ExtractFactsRequest] = None,
):
    """Trigger on-demand structured fact extraction for a conversation."""
    store = _get_store(request)
    if store.get_conversation(conv_id, include_messages=False) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    try:
        return await run_fact_extraction_for_conversation(
            request.app,
            conv_id,
            model=body.model if body else None,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


__all__ = [
    "ConversationEventHub",
    "conversation_router",
    "run_fact_extraction_for_conversation",
]
