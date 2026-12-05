"""NVIDIA NIM inference engine — self-hosted inference microservices."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any, Dict, List, Optional

import httpx

from openjarvis.core._network import endpoint_is_local_network
from openjarvis.core.model_capabilities import is_non_chat_model
from openjarvis.core.registry import EngineRegistry
from openjarvis.core.types import Message
from openjarvis.engine._base import (
    EngineConnectionError,
    InferenceEngine,
    estimate_prompt_tokens,
    messages_to_dicts,
)
from openjarvis.engine._stubs import StreamChunk

logger = logging.getLogger(__name__)


def _host_is_local(host: str) -> bool:
    """Return True when *host* points at this machine or the local network."""
    return endpoint_is_local_network(host)


def load_nim_model_keys() -> Dict[str, str]:
    """Parse ``NIM_MODEL_KEYS`` JSON map from environment (model_id -> nvapi-...)."""
    import json as _json

    from openjarvis.core.env_loader import load_repo_dotenv

    load_repo_dotenv()
    raw = os.environ.get("NIM_MODEL_KEYS", "").strip()
    if not raw:
        return {}
    try:
        parsed = _json.loads(raw)
        if isinstance(parsed, dict):
            return {
                str(k).strip(): str(v).strip()
                for k, v in parsed.items()
                if str(k).strip() and str(v).strip()
            }
    except Exception:
        logger.warning("Invalid JSON in NIM_MODEL_KEYS; ignoring")
    return {}


def list_configured_nim_models() -> List[str]:
    """Return sorted NVIDIA NIM model IDs configured in ``NIM_MODEL_KEYS``."""
    return sorted(load_nim_model_keys().keys())


def resolve_nim_api_key(
    model: Optional[str] = None, fallback: Optional[str] = None
) -> Optional[str]:
    """Resolve per-model NVIDIA NIM API key, falling back to ``NIM_API_KEY``.

    When *model* is ``None`` (engine-level ``health()`` / ``list_models()`` probes)
    and no global ``NIM_API_KEY`` is set, falls back to the first configured key in
    ``NIM_MODEL_KEYS`` so per-model-only setups still pass discovery probes.
    """
    keys = load_nim_model_keys()
    if model and model in keys:
        return keys[model]
    env_key = os.environ.get("NIM_API_KEY", "").strip()
    if fallback or env_key:
        return fallback or env_key
    if model is None and keys:
        return next(iter(keys.values()))
    return None


@EngineRegistry.register("nim")
class NIMEngine(InferenceEngine):
    """NVIDIA NIM inference engine.

    Supports local and remote NIM deployments with OpenAI-compatible API.
    Requires NIM_API_KEY for NVIDIA-hosted NIM endpoints, optional for self-hosted.
    """

    engine_id = "nim"
    _default_host = "https://integrate.api.nvidia.com"
    _api_prefix = "/v1"
    # Conservative class-level default: an unconfigured NIM talks to NVIDIA's
    # hosted endpoint. Engine fallback uses this flag to prefer the same
    # boundary, and without it a healthy local Ollama lost
    # to a remote API whenever the preferred engine was unavailable. The
    # instance value below reflects the host actually in use, so a self-hosted
    # NIM is still recognised as local.
    is_cloud = True

    def __init__(self, host: str | None = None, *, timeout: float = 600.0) -> None:
        from openjarvis.core.env_loader import load_repo_dotenv

        load_repo_dotenv()

        env_host = os.environ.get("NIM_HOST")
        self._host = (host or env_host or self._default_host).rstrip("/")
        self.is_cloud = not _host_is_local(self._host)

        api_key = os.environ.get("NIM_API_KEY", "")
        self._api_key = api_key if api_key else None

        headers = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        self._timeout = timeout
        self._cached_remote_models: Optional[List[str]] = None
        self._cached_remote_at: float = 0.0
        self._unavailable_models: set[str] = set()
        self._async_client: Optional[httpx.AsyncClient] = None
        self._async_client_loop: Optional[asyncio.AbstractEventLoop] = None
        self._client = httpx.Client(
            base_url=self._host,
            timeout=timeout,
            headers=headers,
        )

    def _get_async_client(self) -> httpx.AsyncClient:
        """Return a pooled AsyncClient bound to the current running event loop."""
        loop = asyncio.get_running_loop()
        client = getattr(self, "_async_client", None)
        client_loop = getattr(self, "_async_client_loop", None)
        if client is None or client.is_closed or client_loop is not loop:
            client = httpx.AsyncClient(
                base_url=self._host,
                timeout=httpx.Timeout(self._timeout, connect=10.0),
            )
            self._async_client = client
            self._async_client_loop = loop
        return client

    def _get_headers(self, model: Optional[str] = None) -> Dict[str, str]:
        """Get headers for requests, including auth if configured."""
        headers = {}
        key = resolve_nim_api_key(model, fallback=self._api_key)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    @staticmethod
    def _extract_error_detail(resp: httpx.Response) -> str:
        """Extract a concise human-readable error detail from a NIM HTTP error."""
        try:
            data = resp.json()
            if isinstance(data, dict):
                detail = data.get("detail")
                if isinstance(detail, str) and detail.strip():
                    return " ".join(detail.split())[:240]
                err = data.get("error")
                if isinstance(err, dict):
                    msg = err.get("message") or err.get("detail")
                    if isinstance(msg, str) and msg.strip():
                        return " ".join(msg.split())[:240]
                elif isinstance(err, str) and err.strip():
                    return " ".join(err.split())[:240]
                msg = data.get("message") or data.get("title")
                if isinstance(msg, str) and msg.strip():
                    return " ".join(msg.split())[:240]
        except Exception:
            pass
        try:
            text = " ".join(resp.text.split())
            return text[:240]
        except Exception:
            return ""

    def _raise_for_status(self, resp: httpx.Response, *, model: str) -> None:
        """Raise a clear error for non-2xx NIM responses and record unavailable models."""
        if not resp.is_error:
            return
        status = resp.status_code
        if status in (502, 503, 504):
            raise EngineConnectionError(
                f"NIM engine at {self._host} returned {status}"
            )
        detail = self._extract_error_detail(resp)
        detail_suffix = f": {detail}" if detail else ""
        lower_detail = detail.lower()
        unavailable = getattr(self, "_unavailable_models", None)

        if status == 404:
            if self.is_cloud and unavailable is not None:
                unavailable.add(model)
            if "not found for account" in lower_detail:
                msg = (
                    f"NVIDIA NIM model '{model}' is not enabled for your API "
                    f"key/account (404{detail_suffix}). Switch to another model "
                    f"or verify access on build.nvidia.com."
                )
            else:
                msg = (
                    f"NVIDIA NIM model '{model}' is unavailable on "
                    f"{self._host}{self._api_prefix}/chat/completions "
                    f"(404{detail_suffix}). This model may not support chat "
                    f"completions or may be retired — switch to a chat-capable model."
                )
        elif status == 410:
            if self.is_cloud and unavailable is not None:
                unavailable.add(model)
            msg = (
                f"NVIDIA NIM model '{model}' has reached end of life "
                f"(410 Gone{detail_suffix}). Switch to another model."
            )
        elif status in (401, 403):
            msg = (
                f"NVIDIA NIM authentication failed for model '{model}' "
                f"({status}{detail_suffix}). Check NIM_API_KEY or NIM_MODEL_KEYS."
            )
        elif status == 422:
            if self.is_cloud and unavailable is not None and "extraction" in lower_detail:
                unavailable.add(model)
            msg = (
                f"NVIDIA NIM model '{model}' rejected the chat request "
                f"(422{detail_suffix}). This model may not support standard chat completions."
            )
        else:
            reason = resp.reason_phrase or "Error"
            msg = (
                f"NVIDIA NIM request failed for model '{model}' "
                f"({status} {reason}{detail_suffix})."
            )
        raise httpx.HTTPStatusError(msg, request=resp.request, response=resp)

    def generate(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages_to_dicts(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            **kwargs,
        }
        if "tools" in payload and "tool_choice" not in payload:
            payload["tool_choice"] = "auto"
        try:
            url = f"{self._api_prefix}/chat/completions"
            resp = self._client.post(
                url, json=payload, headers=self._get_headers(model)
            )
            self._raise_for_status(resp, model=model)
        except (httpx.ConnectError, httpx.TimeoutException) as exc:
            raise EngineConnectionError(
                f"NIM engine not reachable at {self._host}"
            ) from exc
        data = resp.json()
        choices = data.get("choices", [])
        if not choices:
            return {
                "content": "",
                "usage": data.get("usage", {}),
                "model": data.get("model", model),
                "finish_reason": "error",
            }
        choice = choices[0]
        usage = data.get("usage", {})
        reported_prompt = usage.get("prompt_tokens", 0)
        estimated_prompt = estimate_prompt_tokens(messages)
        prompt_tokens = max(reported_prompt, estimated_prompt)
        completion_tokens = usage.get("completion_tokens", 0)
        result: Dict[str, Any] = {
            "content": choice["message"].get("content") or "",
            "usage": {
                "prompt_tokens": prompt_tokens,
                "prompt_tokens_evaluated": reported_prompt or prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "model": data.get("model", model),
            "finish_reason": choice.get("finish_reason", "stop"),
        }
        raw_tool_calls = choice["message"].get("tool_calls", [])
        if raw_tool_calls:
            result["tool_calls"] = [
                {
                    "id": tc.get("id", ""),
                    "name": tc.get("function", {}).get("name", ""),
                    "arguments": tc.get("function", {}).get("arguments", "{}"),
                }
                for tc in raw_tool_calls
            ]
        return result

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages_to_dicts(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            **kwargs,
        }
        if "tools" in payload and "tool_choice" not in payload:
            payload["tool_choice"] = "auto"
        try:
            url = f"{self._api_prefix}/chat/completions"
            client = self._get_async_client()
            async with client.stream(
                "POST",
                url,
                json=payload,
                headers=self._get_headers(model),
            ) as resp:
                if resp.is_error:
                    await resp.aread()
                    self._raise_for_status(resp, model=model)
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        yield content
        except (httpx.ConnectError, httpx.TimeoutException) as exc:
            raise EngineConnectionError(
                f"NIM engine not reachable at {self._host}"
            ) from exc

    async def stream_full(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> AsyncIterator["StreamChunk"]:
        """Yield StreamChunks with content, tool_calls, and finish_reason."""
        msg_dicts = messages_to_dicts(messages)
        payload: Dict[str, Any] = {
            "model": model,
            "messages": msg_dicts,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            **kwargs,
        }
        if "tools" in payload and "tool_choice" not in payload:
            payload["tool_choice"] = "auto"
        try:
            url = f"{self._api_prefix}/chat/completions"
            client = self._get_async_client()
            async with client.stream(
                "POST",
                url,
                json=payload,
                headers=self._get_headers(model),
            ) as resp:
                if resp.is_error:
                    await resp.aread()
                    self._raise_for_status(resp, model=model)
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    usage = chunk.get("usage")
                    if not choices and not usage:
                        continue
                    choice = choices[0] if choices else {}
                    delta = choice.get("delta") or {}
                    finish = choice.get("finish_reason")
                    content = delta.get("content")
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    tool_calls = delta.get("tool_calls")

                    if content or reasoning or tool_calls or finish or usage:
                        yield StreamChunk(
                            content=content,
                            reasoning=reasoning,
                            tool_calls=tool_calls,
                            finish_reason=finish,
                            usage=usage,
                        )
        except (httpx.ConnectError, httpx.TimeoutException) as exc:
            raise EngineConnectionError(
                f"NIM engine not reachable at {self._host}"
            ) from exc

    def list_models(self) -> List[str]:
        configured = list_configured_nim_models()
        has_global_key = bool(
            self._api_key or os.environ.get("NIM_API_KEY", "").strip()
        )
        if self.is_cloud and configured and not has_global_key:
            # Per-model key mode: only advertise models that have an nvapi-... key.
            return configured

        cached = getattr(self, "_cached_remote_models", None)
        cached_at = getattr(self, "_cached_remote_at", 0.0)
        if cached is not None and (time.monotonic() - cached_at) < 300.0:
            remote = cached
        else:
            try:
                resp = self._client.get(
                    f"{self._api_prefix}/models",
                    headers=self._get_headers(),
                    timeout=min(getattr(self, "_timeout", 4.0), 4.0),
                )
                resp.raise_for_status()
                data = resp.json()
                remote = [m["id"] for m in data.get("data", []) if "id" in m]
                self._cached_remote_models = remote
                self._cached_remote_at = time.monotonic()
            except (
                httpx.ConnectError,
                httpx.TimeoutException,
                httpx.HTTPStatusError,
            ) as exc:
                logger.warning(
                    "Failed to list models from NIM at %s: %s", self._host, exc
                )
                if cached is None:
                    return configured
                remote = cached

        unavailable = getattr(self, "_unavailable_models", set())
        if self.is_cloud:
            remote = [
                mid
                for mid in remote
                if not is_non_chat_model(mid) and mid not in unavailable
            ]
        elif unavailable:
            remote = [mid for mid in remote if mid not in unavailable]

        if not configured:
            return remote
        seen = set(configured)
        return configured + [mid for mid in remote if mid not in seen]

    def health(self) -> bool:
        headers = self._get_headers()
        if self.is_cloud and not headers:
            # Hosted NVIDIA NIM requires an API key; public /v1/models returns 200
            # without auth, which would falsely mark NIM healthy when unconfigured.
            return False
        try:
            resp = self._client.get(
                f"{self._api_prefix}/health/ready",
                timeout=2.0,
                headers=headers,
            )
            if resp.status_code == 200:
                return True
        except Exception:
            pass
        try:
            resp = self._client.get(
                f"{self._api_prefix}/models",
                timeout=2.0,
                headers=headers,
            )
            return resp.status_code == 200
        except Exception as exc:
            logger.debug("NIM health check failed at %s: %s", self._host, exc)
            return False

    def close(self) -> None:
        self._client.close()
        client = getattr(self, "_async_client", None)
        loop = getattr(self, "_async_client_loop", None)
        self._async_client = None
        self._async_client_loop = None
        if client is not None and not client.is_closed:
            if loop is not None and loop.is_running():
                try:
                    loop.call_soon_threadsafe(
                        lambda c=client: asyncio.ensure_future(c.aclose())
                    )
                except RuntimeError:
                    pass
            else:
                try:
                    asyncio.run(client.aclose())
                except RuntimeError:
                    pass

    def __repr__(self) -> str:
        return f"NIMEngine(host={self._host})"
