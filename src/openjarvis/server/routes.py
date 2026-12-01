"""Route handlers for the OpenAI-compatible API server."""

from __future__ import annotations

import asyncio
import copy
import logging
import threading
import uuid
import weakref
from dataclasses import replace
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from openjarvis.core.paths import get_config_dir
from openjarvis.core.types import Message, Role, ToolCall
from openjarvis.server.model_capabilities import is_embed_only_model
from openjarvis.server.models import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ChoiceMessage,
    ComplexityInfo,
    DeltaMessage,
    ModelListResponse,
    ModelObject,
    StreamChoice,
    UsageInfo,
)

router = APIRouter()


def _to_messages(chat_messages) -> list[Message]:
    """Convert Pydantic ChatMessage objects to core Message objects."""
    messages = []
    for m in chat_messages:
        role = Role(m.role) if m.role in {r.value for r in Role} else Role.USER
        messages.append(
            Message(
                role=role,
                content=m.content or "",
                name=m.name,
                tool_calls=[
                    ToolCall(
                        id=tool_call.get("id", ""),
                        name=tool_call.get("function", {}).get("name", ""),
                        arguments=tool_call.get("function", {}).get("arguments", "{}"),
                    )
                    for tool_call in (m.tool_calls or [])
                ]
                or None,
                tool_call_id=m.tool_call_id,
            )
        )
    return messages


def _ensure_identity_prompt(messages: list[Message], app_config) -> list[Message]:
    """Return one leading system message, adding identity when needed.

    The desktop UI's chat backend posts only user/assistant turns to
    ``/v1/chat/completions`` (see ``frontend/.../Chat/InputArea.tsx``), so
    nothing grounds the model's identity. Without a system prompt the model
    answers from its training identity (e.g. "I'm Claude", "I am Qwen"),
    which is what #540 reported. The CLI paths inject this via
    ``SystemPromptBuilder`` / ``BaseAgent``; the engine-direct server paths
    did not. This mirrors the agent fallback in ``agents/_stubs.py``.

    If any caller-supplied message already carries a system role, the caller
    has supplied their own grounding and we do not add the server identity.
    All system messages are still folded into one leading entry because some
    chat templates reject multiple or mid-history system roles. Internally
    tagged memory context does not count as caller grounding.

    Resolution of the identity text: the config comes from ``app.state`` when
    wired, otherwise ``load_config()``; the prompt itself is assembled by
    ``SystemPromptBuilder`` from ``agent.default_system_prompt`` plus the
    persona files (SOUL.md/MEMORY.md/USER.md), matching
    ``_build_managed_system_prompt`` in ``agent_manager_routes.py``. Config
    resolution is wrapped so a broken/missing config degrades to "no
    injection" rather than crashing the endpoint, but the failure is logged
    (per REVIEW.md — never silently swallow).
    """

    def _is_caller_system_prompt(m: Message) -> bool:
        return m.role == Role.SYSTEM and not m.metadata.get("memory_context")

    system_messages = [message for message in messages if message.role == Role.SYSTEM]
    caller_supplied_system = any(
        _is_caller_system_prompt(message) for message in system_messages
    )
    identity_already_applied = any(
        message.metadata.get("openjarvis_identity_prompt")
        for message in system_messages
    )

    prompt = ""
    if not caller_supplied_system and not identity_already_applied:
        try:
            cfg = app_config
            if cfg is None:
                from openjarvis.core.config import load_config

                cfg = load_config()

            from openjarvis.prompt.builder import SystemPromptBuilder

            builder = SystemPromptBuilder(
                agent_template=cfg.agent.default_system_prompt or "",
                memory_files_config=getattr(cfg, "memory_files", None),
                system_prompt_config=getattr(cfg, "system_prompt", None),
            )
            prompt = builder.build()
        except Exception:
            logging.getLogger("openjarvis.server").debug(
                "Identity system prompt resolution failed; "
                "serving request without identity grounding",
                exc_info=True,
            )

    system_parts = []
    if prompt:
        system_parts.append(prompt)
    system_parts.extend(message.text for message in system_messages if message.text)
    non_system_messages = [
        message for message in messages if message.role != Role.SYSTEM
    ]

    if not system_parts:
        return non_system_messages

    if system_messages:
        first_system = system_messages[0]
        metadata = dict(first_system.metadata)
        if prompt:
            # Preserve the first system message's metadata while tagging the
            # server-built identity so BaseAgent does not build it a second
            # time if this normalized conversation later reaches agent code.
            metadata["openjarvis_identity_prompt"] = True
        combined_system = replace(
            first_system,
            content="\n\n".join(system_parts),
            metadata=metadata,
        )
    else:
        combined_system = Message(
            role=Role.SYSTEM,
            content=prompt,
            metadata={"openjarvis_identity_prompt": True},
        )

    return [combined_system, *non_system_messages]


@router.post("/v1/chat/completions")
async def chat_completions(request_body: ChatCompletionRequest, request: Request):
    """Handle chat completion requests (streaming and non-streaming)."""
    model = request_body.model
    try:
        from openjarvis.server.assistant_routes import ensure_model_provider_for_request

        await asyncio.to_thread(ensure_model_provider_for_request, request.app, model)
    except Exception:
        logging.getLogger("openjarvis.server").debug(
            "Dynamic provider ensure skipped for %r", model, exc_info=True
        )
    engine = request.app.state.engine
    agent = getattr(request.app.state, "agent", None)
    use_server_agent = (
        agent is not None
        and not request_body.tools
        and (not request_body.stream or bool(getattr(agent, "_tools", None)))
    )

    # Inject unified two-stage memory & knowledge context BEFORE dispatching to
    # the chat engine (strictly outside energy_monitor.sample()).
    config = getattr(request.app.state, "config", None)
    memory_backend = getattr(request.app.state, "memory_backend", None)
    retrieval_provenance = None

    effective_memory_enabled = (
        request_body.memory_enabled
        if request_body.memory_enabled is not None
        else (bool(config.agent.context_from_memory) if config is not None else True)
    )
    if effective_memory_enabled and request_body.messages:
        try:
            query_text = ""
            for m in reversed(request_body.messages):
                if m.role == "user" and m.content:
                    query_text = m.content
                    break

            if query_text:
                retriever = getattr(request.app.state, "unified_retriever", None)
                if retriever is None:
                    from openjarvis.memory.unified_retriever import UnifiedRetriever

                    fact_store = getattr(request.app.state, "fact_store", None)
                    retriever = UnifiedRetriever(
                        memory_store=memory_backend,
                        fact_store=fact_store,
                    )
                    request.app.state.unified_retriever = retriever

                bundle = await asyncio.to_thread(
                    retriever.retrieve,
                    query_text,
                    memory_enabled=True,
                )
                if bundle.provenance.get("chunk_count") or bundle.provenance.get(
                    "fact_count"
                ):
                    retrieval_provenance = bundle.provenance

                if bundle.system_context:
                    messages = _to_messages(request_body.messages)
                    if not use_server_agent and config is not None:
                        messages = _ensure_identity_prompt(messages, config)

                    from openjarvis.core.types import Message as CoreMessage
                    from openjarvis.core.types import Role as CoreRole

                    if messages and messages[0].role == CoreRole.SYSTEM:
                        merged = (
                            f"{messages[0].content}\n\n{bundle.system_context}".strip()
                        )
                        messages[0] = CoreMessage(role=CoreRole.SYSTEM, content=merged)
                    else:
                        messages.insert(
                            0,
                            CoreMessage(
                                role=CoreRole.SYSTEM, content=bundle.system_context
                            ),
                        )

                    from openjarvis.server.models import ChatMessage

                    new_msgs = []
                    for msg in messages:
                        new_msgs.append(
                            ChatMessage(
                                role=msg.role.value,
                                content=msg.content,
                                name=msg.name,
                                tool_calls=[
                                    {
                                        "id": tool_call.id,
                                        "type": "function",
                                        "function": {
                                            "name": tool_call.name,
                                            "arguments": tool_call.arguments,
                                        },
                                    }
                                    for tool_call in (msg.tool_calls or [])
                                ]
                                or None,
                                tool_call_id=getattr(msg, "tool_call_id", None),
                            )
                        )
                    request_body.messages = new_msgs
        except Exception:
            logging.getLogger("openjarvis.server").debug(
                "Unified memory context injection failed",
                exc_info=True,
            )

    # Run complexity analysis on the last user message
    complexity_info = None
    query_text_for_complexity = ""
    for m in reversed(request_body.messages):
        if m.role == "user" and m.content:
            query_text_for_complexity = m.content
            break
    if query_text_for_complexity:
        try:
            from openjarvis.learning.routing.complexity import (
                adjust_tokens_for_model,
                score_complexity,
            )

            cr = score_complexity(query_text_for_complexity)
            suggested = adjust_tokens_for_model(
                cr.suggested_max_tokens,
                model,
            )
            complexity_info = ComplexityInfo(
                score=cr.score,
                tier=cr.tier,
                suggested_max_tokens=suggested,
            )
            # Bump max_tokens when complexity suggests more than what
            # the client requested — never reduce below the request value.
            if suggested > request_body.max_tokens:
                request_body.max_tokens = suggested
        except Exception:
            logging.getLogger("openjarvis.server").debug(
                "Complexity analysis failed",
                exc_info=True,
            )

    if request_body.stream:
        # When the client passes `tools`, stream the model's raw
        # OpenAI-compat function-calling decision directly from the engine
        # (bypassing the agent) — the streaming mirror of the non-streaming
        # #454 fix. Routing client-supplied tools through a server-side agent
        # would execute the agent's different tool set and drop the raw tool
        # call the caller expects (#414).
        #
        # Without client-supplied tools, keep streaming requests on the
        # configured server agent so its server-side tool loop is available
        # to the desktop UI and other stream:true clients (#735). Fall back to
        # direct token streaming when no tool-bearing agent is configured.
        if request_body.tools:
            return await _handle_stream_tools(
                engine,
                model,
                request_body,
                complexity_info,
                app_config=config,
                bus=getattr(request.app.state, "bus", None),
                memory_service=None,
                openjarvis_context=retrieval_provenance,
            )
        if use_server_agent:
            return await _handle_agent_stream(
                agent,
                model,
                request_body,
                complexity_info,
                trace_store=getattr(request.app.state, "trace_store", None),
                bus=getattr(request.app.state, "bus", None),
                memory_service=None,
                openjarvis_context=retrieval_provenance,
            )
        return await _handle_stream(
            engine,
            model,
            request_body,
            complexity_info,
            trace_store=getattr(request.app.state, "trace_store", None),
            app_config=config,
            bus=getattr(request.app.state, "bus", None),
            memory_service=None,
            openjarvis_context=retrieval_provenance,
        )

    # Non-streaming: use agent if available, otherwise direct engine call.
    #
    # EXCEPTION: when the client explicitly passed `tools`, they're asking
    # for raw OpenAI-compat function-calling — return the model's
    # tool_call decision verbatim. Routing through `_handle_agent` would
    # call `agent.run(input_text)`, which IGNORES `request_body.tools`,
    # runs the agent's own internal tool loop with its own (different)
    # tool spec, and returns only `result.content` — so the model's
    # tool_calls vanish and the user sees a generic acknowledgement
    # (e.g. "Understood. If you have another request...") that the
    # agent's re-prompted LLM produced. See #414.
    #
    # If a future caller needs agent orchestration WITH client-supplied
    # tools (e.g. injecting MCP tools through this endpoint and wanting
    # the agent to execute them), add an explicit opt-in header rather
    # than removing this guard — silent re-routing is what produced #414.
    # ``_handle_agent`` (sync ``agent.run()``) and ``_handle_direct`` (sync
    # ``engine.generate()``) both make blocking upstream calls; run them in a
    # worker thread so a slow/wedged non-streaming request can't stall the
    # event loop and every other concurrent request with it.
    if use_server_agent:
        agent_engine = getattr(agent, "_engine", None) or engine
        gate = _resolve_stream_gate(agent_engine, model)
        if gate is not None:
            async with gate.chat_stream():
                response = await asyncio.to_thread(
                    _handle_agent,
                    agent,
                    model,
                    request_body,
                    complexity_info,
                    trace_store=getattr(request.app.state, "trace_store", None),
                    bus=getattr(request.app.state, "bus", None),
                )
        else:
            response = await asyncio.to_thread(
                _handle_agent,
                agent,
                model,
                request_body,
                complexity_info,
                trace_store=getattr(request.app.state, "trace_store", None),
                bus=getattr(request.app.state, "bus", None),
            )
    else:
        bus = getattr(request.app.state, "bus", None)
        gate = _resolve_stream_gate(engine, model)
        if gate is not None:
            async with gate.chat_stream():
                response = await asyncio.to_thread(
                    _handle_direct,
                    engine,
                    model,
                    request_body,
                    bus=bus,
                    complexity_info=complexity_info,
                    app_config=config,
                )
        else:
            response = await asyncio.to_thread(
                _handle_direct,
                engine,
                model,
                request_body,
                bus=bus,
                complexity_info=complexity_info,
                app_config=config,
            )

    if retrieval_provenance is not None:
        response.openjarvis_context = retrieval_provenance
    return response


def _response_content(response) -> str:
    """Extract assistant text from an OpenAI-compatible response object."""
    content = ""
    choices = getattr(response, "choices", None)
    if choices:
        content = getattr(choices[0].message, "content", "") or ""
    return content


def _record_completed_exchange(
    memory_service,
    user_text: str,
    assistant_text: str,
    *,
    bus=None,
    source: str = "server.chat",
) -> None:
    """Silent per-turn extraction is disabled; extraction is on-demand only."""
    del memory_service, user_text, assistant_text, bus, source
    return None


def _remember_exchange(
    memory_service,
    user_text: str,
    response,
    *,
    bus=None,
    source: str = "server.chat",
) -> None:
    """Record a completed non-streaming exchange."""
    _record_completed_exchange(
        memory_service,
        user_text,
        _response_content(response),
        bus=bus,
        source=source,
    )


def _engine_key_for_model(engine: Any, model: str) -> str | None:
    """Resolve the engine that advertised *model* through wrapper layers."""
    from openjarvis.engine.multi import MultiEngine
    from openjarvis.security.guardrails import GuardrailsEngine
    from openjarvis.telemetry.instrumented_engine import InstrumentedEngine

    current = engine
    while current is not None:
        if isinstance(current, MultiEngine):
            return current.engine_key_for(model)
        if isinstance(current, InstrumentedEngine):
            current = current._inner
            continue
        if isinstance(current, GuardrailsEngine):
            current = current._engine
            continue
        engine_id = getattr(current, "engine_id", None)
        return engine_id if isinstance(engine_id, str) else None
    return None


def _local_engine_advertises(
    engine: Any, model: str, *, known_models: set[str] | None = None
) -> bool:
    """Whether a non-cloud engine behind *engine* lists *model* verbatim.

    Local OpenAI-compatible servers such as LM Studio advertise
    ``publisher/model`` IDs (e.g. ``qwen/qwen3-4b-2507``) that look like
    OpenRouter IDs to :func:`~openjarvis.server.cloud_router.is_cloud_model`.
    When a local engine lists the exact ID, it owns the model.
    """
    from openjarvis.engine.multi import MultiEngine
    from openjarvis.security.guardrails import GuardrailsEngine
    from openjarvis.telemetry.instrumented_engine import InstrumentedEngine

    current = engine
    mapped_owner = False
    while True:
        if isinstance(current, InstrumentedEngine):
            current = current._inner
        elif isinstance(current, GuardrailsEngine):
            current = current._engine
        elif isinstance(current, MultiEngine):
            key = current.engine_key_for(model)
            current = next((eng for k, eng in current._engines if k == key), None)
            if current is None:
                return False
            mapped_owner = True
        else:
            break
    if getattr(current, "is_cloud", False) is True:
        return False
    if mapped_owner:
        return True
    if known_models is not None:
        return model in known_models
    try:
        return model in current.list_models()
    except Exception:
        logging.getLogger("openjarvis.server").debug(
            "Local model discovery failed; keeping ambiguous provider IDs local"
        )
        return "/" in model


def _uses_direct_cloud_router(engine: Any, model: str) -> bool:
    """Whether *model* should bypass the configured engine for direct cloud."""
    from openjarvis.server.cloud_router import get_provider, is_cloud_model

    if not is_cloud_model(model):
        return False
    engine_key = _engine_key_for_model(engine, model)
    if engine_key == "litellm":
        return False
    if engine_key == "nim":
        # Bare org/model IDs belong to the configured NIM backend. Explicit
        # cloud-provider namespaces and native cloud IDs retain their route.
        # Do not make a blocking model-list HTTP request on every chat turn.
        provider = get_provider(model)
        return "/" not in model or model.startswith(f"{provider}/")
    provider = get_provider(model)
    if model.startswith(f"{provider}/"):
        return True
    return not _local_engine_advertises(engine, model)


def _is_local_llama_request(engine: Any, model: str) -> bool:
    """Whether *model* targets the local ``llama-server`` (:8080) backend."""
    if _uses_direct_cloud_router(engine, model):
        return False
    return _engine_key_for_model(engine, model) == "llamacpp"


def _resolve_stream_gate(engine: Any, model: str) -> Any:
    """Return ``LlamaStreamGate`` if *model* runs on local `:8080`, else ``None``."""
    if not _is_local_llama_request(engine, model):
        return None
    try:
        from openjarvis.engine.llamacpp_launcher import get_llamacpp_launcher

        return get_llamacpp_launcher().stream_gate
    except Exception:  # noqa: BLE001
        return None


def _publish_direct_stream_telemetry(
    bus: Any,
    *,
    model: str,
    engine_name: str,
    t0: float,
    timestamp: float,
    token_timestamps: list[float],
    completion_tokens: int,
) -> None:
    """Publish TelemetryRecord for direct ``stream_cloud`` / ``stream_local`` calls."""
    if bus is None:
        return
    try:
        import time as _time

        from openjarvis.core.events import EventType
        from openjarvis.core.types import TOKEN_COUNTING_VERSION, TelemetryRecord
        from openjarvis.telemetry.instrumented_engine import _compute_itl_stats

        latency = max(0.0, _time.perf_counter() - t0)
        ttft = (token_timestamps[0] - t0) if token_timestamps else 0.0
        throughput = completion_tokens / latency if latency > 0 else 0.0
        itl_ms = [
            (token_timestamps[i] - token_timestamps[i - 1]) * 1000.0
            for i in range(1, len(token_timestamps))
        ]
        itl = _compute_itl_stats(itl_ms)
        record = TelemetryRecord(
            timestamp=timestamp,
            model_id=model,
            prompt_tokens=0,
            prompt_tokens_evaluated=0,
            completion_tokens=completion_tokens,
            total_tokens=completion_tokens,
            latency_seconds=latency,
            ttft=ttft,
            throughput_tok_per_sec=throughput,
            energy_joules=0.0,
            power_watts=0.0,
            prefill_latency_seconds=ttft if ttft > 0 else 0.0,
            decode_latency_seconds=(latency - ttft) if ttft > 0 else 0.0,
            mean_itl_ms=itl["mean"],
            median_itl_ms=itl["median"],
            p90_itl_ms=itl["p90"],
            p95_itl_ms=itl["p95"],
            p99_itl_ms=itl["p99"],
            std_itl_ms=itl["std"],
            is_streaming=True,
            engine=engine_name,
            token_counting_version=TOKEN_COUNTING_VERSION,
            task_type="chat",
        )
        bus.publish(EventType.TELEMETRY_RECORD, {"record": record})
    except Exception:  # noqa: BLE001
        pass


def _handle_direct(
    engine,
    model: str,
    req: ChatCompletionRequest,
    bus=None,
    complexity_info=None,
    app_config=None,
) -> ChatCompletionResponse:
    """Direct engine call without agent."""
    messages = _to_messages(req.messages)
    messages = _ensure_identity_prompt(messages, app_config)
    kwargs: dict[str, Any] = {}
    if req.tools:
        kwargs["tools"] = req.tools
    if bus:
        from openjarvis.telemetry.instrumented_engine import InstrumentedEngine
        from openjarvis.telemetry.wrapper import instrumented_generate

        # `app.state.engine` may already be an InstrumentedEngine (the
        # common case when telemetry is wired in). If we then wrap it
        # with `instrumented_generate`, BOTH layers fire a
        # TELEMETRY_RECORD per call:
        #
        #   - InstrumentedEngine.generate() publishes a FULL record
        #     (energy_joules, GPU stats, token_counting_version, ...).
        #   - instrumented_generate() publishes a BARE record (timing +
        #     tokens only; no energy meter, no version stamp).
        #
        # The doubled count was the dominant driver of the bimodal
        # Wh/token distribution on the public leaderboard.
        #
        # The fix below is NOT "unwrap and call instrumented_generate":
        # that would have replaced "doubled records" with "every
        # request emits only a bare record with no energy / no version",
        # which the leaderboard's `current_methodology_only=True` filter
        # would then drop entirely. Instead, when the engine is already
        # an InstrumentedEngine, skip the wrapper and call `generate`
        # directly — InstrumentedEngine publishes the full per-record
        # event itself with energy + version intact. Only fall back to
        # the lightweight wrapper for engines that aren't already
        # instrumented.
        if isinstance(engine, InstrumentedEngine):
            result = engine.generate(
                messages,
                model=model,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                **kwargs,
            )
        else:
            result = instrumented_generate(
                engine,
                messages,
                model=model,
                bus=bus,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                **kwargs,
            )
    else:
        result = engine.generate(
            messages,
            model=model,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            **kwargs,
        )
    content = result.get("content", "")
    usage = result.get("usage", {})

    choice_msg = ChoiceMessage(role="assistant", content=content)
    # Include tool calls if present
    tool_calls = result.get("tool_calls")
    if tool_calls:
        choice_msg.tool_calls = [
            {
                "id": tc.get("id", ""),
                "type": "function",
                "function": {
                    "name": tc.get("name", ""),
                    "arguments": tc.get("arguments", "{}"),
                },
            }
            for tc in tool_calls
        ]

    return ChatCompletionResponse(
        model=model,
        choices=[
            Choice(
                message=choice_msg,
                finish_reason=result.get("finish_reason", "stop"),
            )
        ],
        usage=UsageInfo(
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
        ),
        complexity=complexity_info,
    )


# _handle_agent runs on a worker thread (via asyncio.to_thread) for both
# the streaming and non-streaming routes, so concurrent requests against
# the same shared agent execute on real OS threads and can genuinely
# interleave. A lock per agent *instance* serializes the
# override-run-restore critical section below so one request's temporary
# `model` override can never be read as another's "original" value (#759).
# Key by object identity rather than by the agent itself: custom agents may be
# unhashable or may not support weak references.  The values are weak so this
# registry retains neither the agent nor an idle lock.  A caller keeps the lock
# alive from lookup through the full override/run/restore critical section.
_agent_model_locks: "weakref.WeakValueDictionary[int, threading.Lock]" = (
    weakref.WeakValueDictionary()
)
_agent_model_locks_guard = threading.Lock()


def _get_agent_model_lock(agent: Any) -> threading.Lock:
    """Return the lock serializing model overrides for *agent*, creating it
    on first use. One lock per agent instance, not global, so unrelated
    agents don't serialize against each other."""
    agent_id = id(agent)
    with _agent_model_locks_guard:
        lock = _agent_model_locks.get(agent_id)
        if lock is None:
            lock = threading.Lock()
            _agent_model_locks[agent_id] = lock
        return lock


def _prepare_request_agent(agent: Any, model: str) -> tuple[Any, bool]:
    """Return ``(run_agent, needs_model_lock)`` for an agent request.

    Real ``BaseAgent`` instances are shallow-cloned per request with fresh
    ``_model``, ``_executor``, and ``_loop_guard`` state so concurrent Web UI
    requests never serialize behind a slow or stalled upstream model. Custom
    lightweight stubs and ``MagicMock`` instances keep the per-agent lock.
    """
    from unittest.mock import NonCallableMock

    from openjarvis.agents._stubs import BaseAgent, ToolUsingAgent

    if not isinstance(agent, BaseAgent) or isinstance(agent, NonCallableMock):
        return agent, True

    req_agent = copy.copy(agent)
    if model:
        req_agent._model = model

    if isinstance(req_agent, ToolUsingAgent):
        executor = getattr(agent, "_executor", None)
        if executor is not None and not isinstance(executor, NonCallableMock):
            try:
                from openjarvis.tools._stubs import ToolExecutor

                req_agent._executor = ToolExecutor(
                    getattr(agent, "_tools", None) or [],
                    bus=getattr(agent, "_bus", None),
                    capability_policy=getattr(executor, "_capability_policy", None),
                    agent_id=getattr(executor, "_agent_id", ""),
                    interactive=getattr(executor, "_interactive", False),
                    confirm_callback=getattr(executor, "_confirm_callback", None),
                    rate_limiter=getattr(executor, "_rate_limiter", None),
                )
                req_agent._executor._model_name = model or getattr(req_agent, "_model", "")
            except Exception:  # noqa: BLE001
                req_agent._executor = copy.copy(executor)

        loop_guard = getattr(agent, "_loop_guard", None)
        if loop_guard is not None and not isinstance(loop_guard, NonCallableMock):
            try:
                from openjarvis.agents.loop_guard import LoopGuard

                req_agent._loop_guard = LoopGuard(
                    loop_guard._config,
                    bus=getattr(agent, "_bus", None),
                )
            except Exception:  # noqa: BLE001
                req_agent._loop_guard = copy.copy(loop_guard)

    return req_agent, False


def _handle_agent(
    agent,
    model: str,
    req: ChatCompletionRequest,
    complexity_info=None,
    *,
    trace_store=None,
    bus=None,
) -> ChatCompletionResponse:
    """Run through agent.

    When *trace_store* is set, the agent run is wrapped in a
    ``TraceCollector`` (mirroring ``system/orchestrator.py``) so every
    completion records a ``Trace`` to ``traces.db``. Previously this endpoint
    called ``agent.run()`` raw, so the server never produced traces:
    ``traces.db`` stayed empty and spec_search's cold-start gate
    (``check_readiness``, min 20 traces) could never open.
    """
    from openjarvis.agents._stubs import AgentContext

    # Build context from prior messages
    ctx = AgentContext()
    if len(req.messages) > 1:
        prior = _to_messages(req.messages[:-1])
        for m in prior:
            ctx.conversation.add(m)

    # Last message is the input
    input_text = req.messages[-1].content if req.messages else ""

    req_agent, needs_lock = _prepare_request_agent(agent, model)

    def _invoke_agent() -> Any:
        if trace_store is not None:
            from openjarvis.traces.collector import TraceCollector

            collector = TraceCollector(req_agent, store=trace_store, bus=bus)
            return collector.run(input_text, context=ctx)
        return req_agent.run(input_text, context=ctx)

    if needs_lock:
        # Override agent model for stubs/mocks that cannot be shallow-cloned.
        with _get_agent_model_lock(agent):
            original_model = agent._model
            if model:
                agent._model = model
            try:
                result = _invoke_agent()
            finally:
                agent._model = original_model
    else:
        result = _invoke_agent()

    usage = UsageInfo(
        prompt_tokens=result.metadata.get("prompt_tokens", 0),
        completion_tokens=result.metadata.get("completion_tokens", 0),
        total_tokens=result.metadata.get("total_tokens", 0),
    )

    # Include audio metadata if the agent produced audio (e.g. morning digest)
    audio_meta = None
    audio_path = result.metadata.get("audio_path", "")
    if audio_path:
        from pathlib import Path

        from openjarvis.server.models import AudioMeta

        if Path(audio_path).exists():
            audio_meta = AudioMeta(url="/api/digest/audio")

    return ChatCompletionResponse(
        model=model,
        choices=[
            Choice(
                message=ChoiceMessage(
                    role="assistant",
                    content=result.content,
                    audio=audio_meta,
                ),
                finish_reason="stop",
            )
        ],
        usage=usage,
        complexity=complexity_info,
    )


async def _handle_agent_stream(
    agent,
    model: str,
    req: ChatCompletionRequest,
    complexity_info=None,
    *,
    trace_store=None,
    bus=None,
    memory_service=None,
    openjarvis_context=None,
):
    """Run the configured agent and stream tokens, reasoning, and tool events.

    Binds an ``agent_stream_sink`` on the worker thread so ``BaseAgent._generate``
    streams tokens and reasoning incrementally via ``engine.stream_full()`` as
    they arrive, while forwarding ``EventBus`` tool-call and turn lifecycle
    events in real time.  Falls back cleanly to emitting ``response.content`` at
    completion when the agent or engine does not emit live token events (e.g.,
    structured-protocol agents or mocked unit tests).
    """
    import json as _json

    from openjarvis.agents._stubs import agent_cancel_event, agent_stream_sink
    from openjarvis.core.events import Event, EventType

    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    query_text = ""
    for message in reversed(req.messages):
        if message.role == "user" and message.content:
            query_text = message.content
            break

    _SSE_EVENT_MAP = {
        EventType.AGENT_TURN_START: "agent_turn_start",
        EventType.INFERENCE_START: "inference_start",
        EventType.INFERENCE_END: "inference_end",
        EventType.TOOL_CALL_START: "tool_call_start",
        EventType.TOOL_CALL_END: "tool_call_end",
    }

    def _format_named_event(name: str, data: dict) -> str:
        if name == "tool_call_start" and not isinstance(data.get("arguments"), str):
            data = dict(data)
            data["arguments"] = _json.dumps(data.get("arguments"))
        return f"event: {name}\ndata: {_json.dumps(data, default=str)}\n\n"

    async def generate():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        _DONE = object()
        streamed_content_chars = 0

        # Subscribe to EventBus(es) so tool_call_start/end and turn phases stream live.
        subscribed_buses: list[tuple[Any, EventType, Any]] = []
        buses_to_watch: list[Any] = []
        for candidate_bus in (getattr(agent, "_bus", None), bus):
            if (
                candidate_bus is not None
                and hasattr(candidate_bus, "subscribe")
                and candidate_bus not in buses_to_watch
            ):
                buses_to_watch.append(candidate_bus)

        for target_bus in buses_to_watch:
            for ev_type, sse_name in _SSE_EVENT_MAP.items():

                def _make_cb(_sse_name: str):
                    def _cb(event: Event) -> None:
                        try:
                            loop.call_soon_threadsafe(
                                queue.put_nowait,
                                ("named_event", (_sse_name, dict(event.data))),
                            )
                        except RuntimeError:
                            pass

                    return _cb

                cb = _make_cb(sse_name)
                target_bus.subscribe(ev_type, cb)
                subscribed_buses.append((target_bus, ev_type, cb))

        def _sink(kind: str, payload: dict) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))
            except RuntimeError:
                pass

        cancel_event = threading.Event()

        def _run_with_sink():
            with agent_stream_sink(_sink), agent_cancel_event(cancel_event):
                return _handle_agent(
                    agent,
                    model,
                    req,
                    complexity_info,
                    trace_store=trace_store,
                    bus=bus,
                )

        first_chunk = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[StreamChoice(delta=DeltaMessage(role="assistant"))],
        )
        yield f"data: {first_chunk.model_dump_json()}\n\n"

        agent_engine = getattr(agent, "_engine", None)
        gate = _resolve_stream_gate(agent_engine, model)
        from contextlib import AsyncExitStack

        agent_task = asyncio.ensure_future(asyncio.to_thread(_run_with_sink))

        def _on_done(_fut):
            try:
                loop.call_soon_threadsafe(queue.put_nowait, ("done", _DONE))
            except RuntimeError:
                pass

        agent_task.add_done_callback(_on_done)

        try:
            async with AsyncExitStack() as _gate_stack:
                if gate is not None:
                    await _gate_stack.enter_async_context(gate.chat_stream())
                while True:
                    kind, payload = await queue.get()
                    if kind == "done" and payload is _DONE:
                        break
                    if kind == "named_event":
                        sse_name, data = payload
                        yield _format_named_event(sse_name, data)
                    elif kind == "reasoning":
                        text = payload.get("content") or ""
                        if text:
                            r_chunk = ChatCompletionChunk(
                                id=chunk_id,
                                model=model,
                                choices=[
                                    StreamChoice(
                                        delta=DeltaMessage(reasoning_content=text)
                                    )
                                ],
                            )
                            yield f"data: {r_chunk.model_dump_json()}\n\n"
                    elif kind == "token":
                        text = payload.get("content") or ""
                        if text:
                            streamed_content_chars += len(text)
                            t_chunk = ChatCompletionChunk(
                                id=chunk_id,
                                model=model,
                                choices=[
                                    StreamChoice(delta=DeltaMessage(content=text))
                                ],
                            )
                            yield f"data: {t_chunk.model_dump_json()}\n\n"

                try:
                    response = agent_task.result()
                except Exception as exc:
                    logging.getLogger("openjarvis.server").error(
                        "Agent stream error: %s",
                        exc,
                        exc_info=True,
                    )
                    error_chunk = ChatCompletionChunk(
                        id=chunk_id,
                        model=model,
                        choices=[
                            StreamChoice(
                                delta=DeltaMessage(
                                    content=f"Sorry, an error occurred: {exc}",
                                ),
                                finish_reason="stop",
                            )
                        ],
                    )
                    yield f"data: {error_chunk.model_dump_json()}\n\n"
                    yield "data: [DONE]\n\n"
                    return

            content = _response_content(response)
            if content and streamed_content_chars == 0:
                content_chunk = ChatCompletionChunk(
                    id=chunk_id,
                    model=model,
                    choices=[StreamChoice(delta=DeltaMessage(content=content))],
                )
                yield f"data: {content_chunk.model_dump_json()}\n\n"

            finish_chunk = ChatCompletionChunk(
                id=chunk_id,
                model=model,
                choices=[
                    StreamChoice(delta=DeltaMessage(), finish_reason="stop"),
                ],
            )
            finish_data = _json.loads(finish_chunk.model_dump_json())
            finish_data["usage"] = response.usage.model_dump()
            if complexity_info is not None:
                finish_data["complexity"] = complexity_info.model_dump()
            agent_engine = getattr(agent, "_engine", None)
            if agent_engine is not None:
                routed_key = _engine_key_for_model(agent_engine, model)
                if routed_key:
                    finish_data.setdefault("telemetry", {})
                    finish_data["telemetry"]["engine"] = routed_key
            # ``_handle_agent`` already decided whether THIS run produced audio.
            # Streaming used to drop that, leaving clients no way to tell a digest
            # reply from any other, so the desktop UI asked /api/digest instead --
            # a global question that says a digest exists, not that this answer is
            # one. Carry the per-response answer here, like usage and complexity.
            audio_meta = response.choices[0].message.audio if response.choices else None
            if audio_meta is not None:
                finish_data["audio"] = audio_meta.model_dump()
            if openjarvis_context is not None:
                finish_data["openjarvis_context"] = openjarvis_context
            yield f"data: {_json.dumps(finish_data)}\n\n"

            _record_completed_exchange(
                memory_service,
                query_text,
                content,
                bus=bus,
                source="server.chat.stream",
            )
            yield "data: [DONE]\n\n"
        finally:
            for target_bus, ev_type, cb in subscribed_buses:
                try:
                    target_bus.unsubscribe(ev_type, cb)
                except Exception:
                    pass
            if not agent_task.done():
                cancel_event.set()
                agent_task.cancel()

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


async def _handle_stream_tools(
    engine,
    model: str,
    req: ChatCompletionRequest,
    complexity_info=None,
    *,
    app_config=None,
    bus=None,
    memory_service=None,
    openjarvis_context=None,
):
    """Stream a raw OpenAI-compat function-calling response via SSE.

    Used when the client passes `tools` together with `stream:true`.  Sources
    tool_calls from ``engine.stream_full()`` (which forwards the tools to the
    backend and parses tool_calls out of the streamed response) and emits them
    as SSE deltas, bypassing the agent entirely.  This is the streaming mirror
    of the non-streaming ``_handle_direct`` tool path.

    Engines without a tool-aware ``stream_full`` override fall back to the
    base-class default (content tokens + a ``stop`` finish_reason, no
    tool_calls) — identical to the prior plain-stream behaviour, so this never
    regresses non-tool-capable engines.
    """
    messages = _to_messages(req.messages)
    messages = _ensure_identity_prompt(messages, app_config)
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    use_cloud = await asyncio.to_thread(_uses_direct_cloud_router, engine, model)
    telemetry_engine = (
        "cloud" if use_cloud else (_engine_key_for_model(engine, model) or "ollama")
    )
    query_text = ""
    for _m in reversed(req.messages):
        if _m.role == "user" and _m.content:
            query_text = _m.content
            break

    async def generate():
        full_content = ""
        # Send the role chunk first (OpenAI convention).
        first_chunk = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[StreamChoice(delta=DeltaMessage(role="assistant"))],
        )
        yield f"data: {first_chunk.model_dump_json()}\n\n"

        finish_reason = "stop"
        gate = _resolve_stream_gate(engine, model)
        from contextlib import AsyncExitStack

        try:
            async with AsyncExitStack() as _gate_stack:
                if gate is not None:
                    await _gate_stack.enter_async_context(gate.chat_stream())
                async for sc in engine.stream_full(
                    messages,
                    model=model,
                    temperature=req.temperature,
                    max_tokens=req.max_tokens,
                    tools=req.tools,
                ):
                    if sc.content:
                        full_content += sc.content
                        content_chunk = ChatCompletionChunk(
                            id=chunk_id,
                            model=model,
                            choices=[
                                StreamChoice(delta=DeltaMessage(content=sc.content))
                            ],
                        )
                        yield f"data: {content_chunk.model_dump_json()}\n\n"
                    if sc.tool_calls:
                        tc_chunk = ChatCompletionChunk(
                            id=chunk_id,
                            model=model,
                            choices=[
                                StreamChoice(
                                    delta=DeltaMessage(tool_calls=sc.tool_calls)
                                )
                            ],
                        )
                        yield f"data: {tc_chunk.model_dump_json()}\n\n"
                    if sc.finish_reason:
                        finish_reason = sc.finish_reason
        except Exception as exc:
            import logging

            logging.getLogger("openjarvis.server").error(
                "Tool stream error: %s",
                exc,
                exc_info=True,
            )
            error_chunk = ChatCompletionChunk(
                id=chunk_id,
                model=model,
                choices=[
                    StreamChoice(
                        delta=DeltaMessage(
                            content=f"\n\nError during generation: {exc}",
                        ),
                        finish_reason="stop",
                    )
                ],
            )
            yield f"data: {error_chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"
            return

        import json as _json

        finish_data = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[StreamChoice(delta=DeltaMessage(), finish_reason=finish_reason)],
        )
        finish_dict = _json.loads(finish_data.model_dump_json())
        # Tag the finish chunk with the engine label, matching _handle_stream
        # so UI/telemetry consumers see the same field on the tools path.
        finish_dict.setdefault("telemetry", {})
        finish_dict["telemetry"]["engine"] = telemetry_engine
        if complexity_info is not None:
            finish_dict["complexity"] = complexity_info.model_dump()
        if openjarvis_context is not None:
            finish_dict["openjarvis_context"] = openjarvis_context
        yield f"data: {_json.dumps(finish_dict)}\n\n"
        if full_content:
            _record_completed_exchange(
                memory_service,
                query_text,
                full_content,
                bus=bus,
                source="server.chat.stream",
            )
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


async def _handle_stream(
    engine,
    model: str,
    req: ChatCompletionRequest,
    complexity_info=None,
    *,
    trace_store=None,
    app_config=None,
    bus=None,
    memory_service=None,
    openjarvis_context=None,
):
    """Stream response using SSE format.

    This no-agent fallback streams straight from the engine, bypassing the
    ``TraceCollector``. When *trace_store* is set we accumulate the streamed
    tokens and record a minimal ``Trace`` once the stream completes
    successfully.
    """
    import time

    from openjarvis.server.cloud_router import stream_cloud, stream_local

    messages = _to_messages(req.messages)
    messages = _ensure_identity_prompt(messages, app_config)
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    # Last user message — recorded as the trace query.
    query_text = ""
    for _m in reversed(req.messages):
        if _m.role == "user" and _m.content:
            query_text = _m.content
            break

    # Route directly to the right backend — bypasses engine routing entirely
    # so broken MultiEngine state can never misdirect requests.
    use_cloud = await asyncio.to_thread(_uses_direct_cloud_router, engine, model)
    telemetry_engine = (
        "cloud" if use_cloud else (_engine_key_for_model(engine, model) or "ollama")
    )

    async def generate():
        from contextlib import AsyncExitStack

        started_at = time.time()
        t0 = time.perf_counter()
        direct_token_timestamps: list[float] = []
        used_direct_router = False
        full_content = ""
        # Start with the configured route, then correct it below if the
        # MultiEngine safety path deliberately bypasses that route.
        actual_telemetry_engine = telemetry_engine
        # Send role chunk first
        first_chunk = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[
                StreamChoice(
                    delta=DeltaMessage(role="assistant"),
                )
            ],
        )
        yield f"data: {first_chunk.model_dump_json()}\n\n"

        stream_usage: dict[str, Any] | None = None
        try:
            from openjarvis.agents._stubs import (
                ThinkTagSplitter,
                engine_supports_live_stream,
            )

            splitter = ThinkTagSplitter()
            # Cloud models → direct cloud API (reads keys from disk).
            # Local models → engine.stream_full() when supported (gives live
            # reasoning + usage), otherwise engine.stream() so mock engines work
            # in tests. Fall back to stream_local() only when a real MultiEngine
            # would mis-route a local model to a cloud backend.
            if use_cloud:
                used_direct_router = True
                token_iter = stream_cloud(
                    model, messages, req.temperature, req.max_tokens
                )
                async for token in token_iter:
                    direct_token_timestamps.append(time.perf_counter())
                    for kind, piece in splitter.feed(token):
                        if kind == "reasoning":
                            r_chunk = ChatCompletionChunk(
                                id=chunk_id,
                                model=model,
                                choices=[
                                    StreamChoice(
                                        delta=DeltaMessage(reasoning_content=piece),
                                    )
                                ],
                            )
                            yield f"data: {r_chunk.model_dump_json()}\n\n"
                        elif piece:
                            full_content += piece
                            chunk = ChatCompletionChunk(
                                id=chunk_id,
                                model=model,
                                choices=[
                                    StreamChoice(
                                        delta=DeltaMessage(content=piece),
                                    )
                                ],
                            )
                            yield f"data: {chunk.model_dump_json()}\n\n"
                for kind, piece in splitter.flush():
                    if kind == "reasoning":
                        r_chunk = ChatCompletionChunk(
                            id=chunk_id,
                            model=model,
                            choices=[
                                StreamChoice(
                                    delta=DeltaMessage(reasoning_content=piece),
                                )
                            ],
                        )
                        yield f"data: {r_chunk.model_dump_json()}\n\n"
                    elif piece:
                        full_content += piece
                        chunk = ChatCompletionChunk(
                            id=chunk_id,
                            model=model,
                            choices=[
                                StreamChoice(
                                    delta=DeltaMessage(content=piece),
                                )
                            ],
                        )
                        yield f"data: {chunk.model_dump_json()}\n\n"
            else:
                _use_local_fallback = False
                try:
                    from openjarvis.engine.multi import MultiEngine

                    _inner = getattr(engine, "_inner", engine)
                    if isinstance(_inner, MultiEngine):
                        _routed = _inner._engine_for(model)
                        if _routed is not None and getattr(_routed, "is_cloud", False):
                            _use_local_fallback = True
                except Exception:
                    pass
                gate = _resolve_stream_gate(engine, model)
                async with AsyncExitStack() as _gate_stack:
                    if gate is not None:
                        await _gate_stack.enter_async_context(gate.chat_stream())
                    if _use_local_fallback:
                        used_direct_router = True
                        actual_telemetry_engine = "ollama"
                        token_iter = stream_local(
                            model, messages, req.temperature, req.max_tokens
                        )
                        async for token in token_iter:
                            direct_token_timestamps.append(time.perf_counter())
                            full_content += token
                            chunk = ChatCompletionChunk(
                                id=chunk_id,
                                model=model,
                                choices=[
                                    StreamChoice(
                                        delta=DeltaMessage(content=token),
                                    )
                                ],
                            )
                            yield f"data: {chunk.model_dump_json()}\n\n"
                    elif engine_supports_live_stream(engine):
                        async for sc in engine.stream_full(
                            messages,
                            model=model,
                            temperature=req.temperature,
                            max_tokens=req.max_tokens,
                        ):
                            if getattr(sc, "reasoning", None):
                                r_chunk = ChatCompletionChunk(
                                    id=chunk_id,
                                    model=model,
                                    choices=[
                                        StreamChoice(
                                            delta=DeltaMessage(
                                                reasoning_content=sc.reasoning
                                            ),
                                        )
                                    ],
                                )
                                yield f"data: {r_chunk.model_dump_json()}\n\n"
                            if sc.content:
                                for kind, piece in splitter.feed(sc.content):
                                    if kind == "reasoning":
                                        r_chunk = ChatCompletionChunk(
                                            id=chunk_id,
                                            model=model,
                                            choices=[
                                                StreamChoice(
                                                    delta=DeltaMessage(
                                                        reasoning_content=piece
                                                    ),
                                                )
                                            ],
                                        )
                                        yield f"data: {r_chunk.model_dump_json()}\n\n"
                                    elif piece:
                                        full_content += piece
                                        chunk = ChatCompletionChunk(
                                            id=chunk_id,
                                            model=model,
                                            choices=[
                                                StreamChoice(
                                                    delta=DeltaMessage(content=piece),
                                                )
                                            ],
                                        )
                                        yield f"data: {chunk.model_dump_json()}\n\n"
                            if sc.usage:
                                stream_usage = dict(sc.usage)
                        for kind, piece in splitter.flush():
                            if kind == "reasoning":
                                r_chunk = ChatCompletionChunk(
                                    id=chunk_id,
                                    model=model,
                                    choices=[
                                        StreamChoice(
                                            delta=DeltaMessage(reasoning_content=piece),
                                        )
                                    ],
                                )
                                yield f"data: {r_chunk.model_dump_json()}\n\n"
                            elif piece:
                                full_content += piece
                                chunk = ChatCompletionChunk(
                                    id=chunk_id,
                                    model=model,
                                    choices=[
                                        StreamChoice(
                                            delta=DeltaMessage(content=piece),
                                        )
                                    ],
                                )
                                yield f"data: {chunk.model_dump_json()}\n\n"
                    else:
                        token_iter = engine.stream(
                            messages,
                            model=model,
                            temperature=req.temperature,
                            max_tokens=req.max_tokens,
                        )
                        async for token in token_iter:
                            full_content += token
                            chunk = ChatCompletionChunk(
                                id=chunk_id,
                                model=model,
                                choices=[
                                    StreamChoice(
                                        delta=DeltaMessage(content=token),
                                    )
                                ],
                            )
                            yield f"data: {chunk.model_dump_json()}\n\n"
        except Exception as exc:
            # Surface errors as a content chunk so the frontend can
            # display them instead of silently failing.
            import logging

            logging.getLogger("openjarvis.server").error(
                "Stream error: %s",
                exc,
                exc_info=True,
            )
            error_chunk = ChatCompletionChunk(
                id=chunk_id,
                model=model,
                choices=[
                    StreamChoice(
                        delta=DeltaMessage(
                            content=f"\n\nError during generation: {exc}",
                        ),
                        finish_reason="stop",
                    )
                ],
            )
            yield f"data: {error_chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"
            return

        # Record a trace for the completed stream (best-effort; never breaks
        # the response). Mirrors the agent path so streamed chats also
        # populate traces.db.
        if trace_store is not None and full_content:
            from openjarvis.traces.collector import record_response_trace

            record_response_trace(
                trace_store,
                query=query_text,
                result=full_content,
                model=model,
                engine=actual_telemetry_engine,
                started_at=started_at,
                ended_at=time.time(),
            )

        if used_direct_router and (full_content or direct_token_timestamps):
            _publish_direct_stream_telemetry(
                bus,
                model=model,
                engine_name=actual_telemetry_engine,
                t0=t0,
                timestamp=started_at,
                token_timestamps=direct_token_timestamps,
                completion_tokens=len(direct_token_timestamps),
            )

        if full_content:
            _record_completed_exchange(
                memory_service,
                query_text,
                full_content,
                bus=bus,
                source="server.chat.stream",
            )

        # Send finish chunk with usage data if available
        import json as _json

        finish_data = ChatCompletionChunk(
            id=chunk_id,
            model=model,
            choices=[
                StreamChoice(
                    delta=DeltaMessage(),
                    finish_reason="stop",
                )
            ],
        )
        finish_dict = _json.loads(finish_data.model_dump_json())

        # Tag the finish chunk with the backend that actually yielded tokens,
        # including the explicit local fallback around a stale MultiEngine map.
        finish_dict.setdefault("telemetry", {})
        finish_dict["telemetry"]["engine"] = actual_telemetry_engine
        if stream_usage:
            finish_dict["usage"] = stream_usage

        if complexity_info is not None:
            finish_dict["complexity"] = complexity_info.model_dump()
        if openjarvis_context is not None:
            finish_dict["openjarvis_context"] = openjarvis_context

        yield f"data: {_json.dumps(finish_dict)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.get("/v1/models")
async def list_models(request: Request) -> ModelListResponse:
    """List selectable engine models for the installed-model picker.

    Direct cloud models live in the Cloud Models tab. Models advertised by a
    configured LiteLLM engine remain here because LiteLLM owns their routing
    and may use provider-qualified IDs that resemble OpenRouter IDs.
    """
    from openjarvis.server.cloud_router import is_cloud_model, list_local_models

    # Prefer engine.list_models() so mock engines work in tests.
    # Filter out direct-cloud model IDs that may appear via MultiEngine, but
    # retain provider-qualified IDs owned by configured engines like LiteLLM or NIM.
    # Fall back to direct Ollama query only when the engine returns nothing.
    engine = request.app.state.engine
    try:
        all_ids = await asyncio.wait_for(
            asyncio.to_thread(engine.list_models), timeout=6.0
        )
    except asyncio.TimeoutError:
        logging.getLogger("openjarvis.server").warning(
            "Timed out listing models from %s; falling back to local discovery",
            type(engine).__name__,
        )
        all_ids = []
    known_models = set(all_ids)
    model_ids = [
        m
        for m in all_ids
        if not is_cloud_model(m)
        or _engine_key_for_model(engine, m) in ("litellm", "nim")
        or _local_engine_advertises(engine, m, known_models=known_models)
    ]
    if not model_ids:
        model_ids = await list_local_models()

    # Keep embed-only models out of the chat model picker. They still work for
    # memory/retrieval via the embedder path; putting them in /v1/models made
    # the UI auto-select nomic-embed-text and fail every generation with 400.
    model_ids = [m for m in model_ids if not is_embed_only_model(m)]

    # Put the server's configured model first. The web UI auto-selects
    # chatModels[0] when it has no stored preference, so without this the
    # picker lands on whatever the engine happens to list first (e.g. a 1B
    # model) instead of [intelligence] default_model.
    active_model = getattr(request.app.state, "model", "")
    if active_model and active_model in model_ids:
        model_ids = [active_model] + [m for m in model_ids if m != active_model]

    return ModelListResponse(
        data=[
            ModelObject(
                id=mid,
                owned_by=(
                    _engine_key_for_model(engine, mid)
                    if _engine_key_for_model(engine, mid) in ("litellm", "nim")
                    else "openjarvis"
                ),
            )
            for mid in model_ids
        ],
    )


@router.post("/v1/models/pull")
async def pull_model(request: Request):
    """Pull / download a model from the Ollama registry."""
    body = await request.json()
    model_name = body.get("model", "").strip()
    if not model_name:
        raise HTTPException(status_code=400, detail="'model' field is required")

    engine = request.app.state.engine
    engine_name = getattr(request.app.state, "engine_name", "")
    # Only Ollama supports pulling
    if engine_name != "ollama" and getattr(engine, "engine_id", "") != "ollama":
        raise HTTPException(
            status_code=501,
            detail="Model pulling is only supported with the Ollama engine",
        )

    import httpx as _httpx

    host = getattr(engine, "_host", "http://localhost:11434")
    try:
        async with _httpx.AsyncClient(base_url=host, timeout=600.0) as client:
            resp = await client.post(
                "/api/pull",
                json={"name": model_name, "stream": False},
            )
        resp.raise_for_status()
    except (_httpx.ConnectError, _httpx.TimeoutException) as exc:
        raise HTTPException(status_code=502, detail=f"Ollama unreachable: {exc}")
    except _httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=exc.response.status_code,
            detail=f"Ollama error: {exc.response.text[:300]}",
        )

    return {"status": "ok", "model": model_name}


@router.delete("/v1/models/{model_name:path}")
async def delete_model(model_name: str, request: Request):
    """Delete a model from Ollama."""
    engine = request.app.state.engine
    engine_name = getattr(request.app.state, "engine_name", "")
    if engine_name != "ollama" and getattr(engine, "engine_id", "") != "ollama":
        raise HTTPException(status_code=501, detail="Only supported with Ollama engine")

    import httpx as _httpx

    host = getattr(engine, "_host", "http://localhost:11434")
    try:
        async with _httpx.AsyncClient(base_url=host, timeout=30.0) as client:
            resp = await client.request(
                "DELETE",
                "/api/delete",
                json={"name": model_name},
            )
        resp.raise_for_status()
    except (_httpx.ConnectError, _httpx.TimeoutException) as exc:
        raise HTTPException(status_code=502, detail=f"Ollama unreachable: {exc}")
    except _httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=exc.response.status_code,
            detail=f"Ollama error: {exc.response.text[:300]}",
        )

    return {"status": "deleted", "model": model_name}


@router.post("/v1/cloud/reload")
async def reload_cloud_engine(request: Request):
    """Hot-reload cloud API keys and (re-)initialize the cloud engine.

    Called by the desktop app immediately after the user saves a cloud API
    key so that cloud models become available without a full app restart.
    """
    import os

    submitted_keys: dict[str, str] | None = None
    try:
        body = await request.json()
        raw_keys = body.get("keys") if isinstance(body, dict) else None
        if isinstance(raw_keys, dict):
            submitted_keys = {
                str(k): str(v)
                for k, v in raw_keys.items()
                if str(k).endswith("_API_KEY")
            }
    except Exception:
        submitted_keys = None

    if submitted_keys is not None:
        for key, value in submitted_keys.items():
            if value:
                os.environ[key] = value
            else:
                os.environ.pop(key, None)
    else:
        # Compatibility fallback for non-desktop/manual configurations.
        keys_path = get_config_dir() / "cloud-keys.env"
        if keys_path.exists():
            for raw_line in keys_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    val = v.strip()
                    if (val.startswith('"') and val.endswith('"')) or (
                        val.startswith("'") and val.endswith("'")
                    ):
                        if len(val) >= 2:
                            val = val[1:-1]
                    os.environ[k.strip()] = val

    # Try to build a fresh CloudEngine.
    try:
        from openjarvis.engine.cloud import CloudEngine
        from openjarvis.engine.multi import MultiEngine

        cloud = CloudEngine()
        if not cloud.health():
            return {
                "status": "no_cloud",
                "message": "No cloud models available (check API keys)",
            }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}

    # Locate the innermost engine, working through InstrumentedEngine layers.
    outer = request.app.state.engine
    inner = getattr(outer, "_inner", outer)

    if isinstance(inner, MultiEngine):
        # Replace or insert the cloud entry in the existing MultiEngine.
        new_engines = [(k, e) for k, e in inner._engines if k != "cloud"]
        new_engines.append(("cloud", cloud))
        inner._engines = new_engines
        inner._refresh_map()
    else:
        # Wrap the existing engine (which may be security-wrapped) with a new
        # MultiEngine that includes the cloud engine.
        engine_name = getattr(request.app.state, "engine_name", "local")
        new_multi = MultiEngine([(engine_name, inner), ("cloud", cloud)])
        if hasattr(outer, "_inner"):
            outer._inner = new_multi
        else:
            request.app.state.engine = new_multi
        request.app.state.engine_name = "multi"

    return {"status": "ok", "message": "Cloud engine reloaded"}


@router.get("/v1/savings")
async def savings(request: Request):
    """Return savings summary compared to cloud providers.

    Only includes telemetry from the current server session so that
    counters start at zero each time a new model + agent is launched.
    """
    from openjarvis.core.config import DEFAULT_CONFIG_DIR
    from openjarvis.server.savings import compute_savings, savings_to_dict
    from openjarvis.telemetry.aggregator import TelemetryAggregator

    db_path = DEFAULT_CONFIG_DIR / "telemetry.db"
    if not db_path.exists():
        empty = compute_savings(0, 0, 0)
        return savings_to_dict(empty)

    session_start = getattr(request.app.state, "session_start", None)

    agg = TelemetryAggregator(db_path)
    try:
        # current_methodology_only excludes pre-fix legacy rows from
        # the leaderboard's per-token efficiency numerator/denominator
        # — see the comment on _time_filter for the bimodal-Wh/token
        # background.
        summary = agg.summary(since=session_start, current_methodology_only=True)
        # Exclude cloud model tokens from savings — only local
        # inference counts toward cost savings.
        _cloud_prefixes = (
            "gpt-",
            "o1-",
            "o3-",
            "o4-",
            "claude-",
            "gemini-",
            "openrouter/",
        )
        local_models = [
            m
            for m in summary.per_model
            if not any(m.model_id.startswith(p) for p in _cloud_prefixes)
        ]
        result = compute_savings(
            prompt_tokens=sum(m.prompt_tokens for m in local_models),
            completion_tokens=sum(m.completion_tokens for m in local_models),
            total_calls=sum(m.call_count for m in local_models),
            session_start=session_start if session_start else 0.0,
            prompt_tokens_evaluated=sum(
                m.prompt_tokens_evaluated for m in local_models
            ),
        )
        return savings_to_dict(result)
    finally:
        agg.close()


@router.post("/v1/telemetry/reset")
async def reset_telemetry():
    """Clear all stored telemetry records.

    Useful after updating token-counting methodology — clears
    historical records that were computed under the old rules so
    that the savings dashboard and leaderboard submissions start
    fresh with corrected values.
    """
    from openjarvis.core.config import DEFAULT_CONFIG_DIR
    from openjarvis.telemetry.aggregator import TelemetryAggregator

    db_path = DEFAULT_CONFIG_DIR / "telemetry.db"
    if not db_path.exists():
        return {"status": "ok", "records_cleared": 0}

    agg = TelemetryAggregator(db_path)
    try:
        count = agg.clear()
    finally:
        agg.close()
    return {"status": "ok", "records_cleared": count}


@router.get("/v1/info")
async def server_info(request: Request):
    """Return server configuration: model, agent, engine."""
    agent = getattr(request.app.state, "agent", None)
    agent_id = getattr(agent, "agent_id", None) if agent else None
    # Fall back to configured agent name if agent didn't instantiate
    if agent_id is None:
        agent_id = getattr(request.app.state, "agent_name", None)
    return {
        "model": getattr(request.app.state, "model", ""),
        "agent": agent_id,
        "engine": getattr(request.app.state, "engine_name", ""),
    }


@router.get("/health")
async def health(request: Request):
    """Health check endpoint."""
    engine = request.app.state.engine
    healthy = engine.health()
    if not healthy:
        raise HTTPException(status_code=503, detail="Engine unhealthy")
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Channel endpoints
# ---------------------------------------------------------------------------


@router.get("/v1/channels")
async def list_channels(request: Request):
    """List available messaging channels."""
    bridge = getattr(request.app.state, "channel_bridge", None)
    if bridge is None:
        return {"channels": [], "message": "Channel bridge not configured"}
    channels = bridge.list_channels()
    return {"channels": channels, "status": bridge.status().value}


@router.post("/v1/channels/send")
async def channel_send(request: Request):
    """Send a message to a channel."""
    bridge = getattr(request.app.state, "channel_bridge", None)
    if bridge is None:
        raise HTTPException(status_code=503, detail="Channel bridge not configured")

    body = await request.json()
    channel_name = body.get("channel", "")
    content = body.get("content", "")
    conversation_id = body.get("conversation_id", "")

    if not channel_name or not content:
        raise HTTPException(
            status_code=400,
            detail="'channel' and 'content' are required",
        )

    ok = bridge.send(channel_name, content, conversation_id=conversation_id)
    if not ok:
        raise HTTPException(status_code=502, detail="Failed to send message")
    return {"status": "sent", "channel": channel_name}


@router.get("/v1/channels/status")
async def channel_status(request: Request):
    """Return channel bridge connection status."""
    bridge = getattr(request.app.state, "channel_bridge", None)
    if bridge is None:
        return {"status": "not_configured"}
    return {"status": bridge.status().value}


# ---------------------------------------------------------------------------
# Security scan endpoint
# ---------------------------------------------------------------------------


@router.get("/v1/security/scan")
async def security_scan():
    """Run a read-only security environment audit and return findings."""
    from openjarvis.cli.scan_cmd import PrivacyScanner

    scanner = PrivacyScanner()
    results = await asyncio.to_thread(scanner.run_all)
    return {
        "has_warnings": any(r.status == "warn" for r in results),
        "has_failures": any(r.status == "fail" for r in results),
        "findings": [
            {
                "name": r.name,
                "status": r.status,
                "message": r.message,
                "platform": r.platform,
            }
            for r in results
        ],
    }


__all__ = ["router"]
