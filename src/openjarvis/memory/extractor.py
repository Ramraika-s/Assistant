"""LLM-backed extraction of durable facts from a conversation turn.

The extractor takes a single (user, assistant) exchange and asks a small
local model to distill any long-term, user-specific facts worth remembering.
It is deliberately defensive: extraction runs on a background thread far from
the request path, so *any* failure — a dropped Ollama connection, a timeout, a
``BrokenPipeError`` when the client went away, or simply unparseable output —
must degrade to "no facts" rather than propagate.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Sequence

from openjarvis.core.types import Message, Role

logger = logging.getLogger(__name__)

_DEFAULT_SYSTEM_PROMPT = (
    "You extract durable, long-term facts about the user from a single "
    "conversation exchange. A good fact is stable over time and useful in "
    "future conversations: preferences, identity, goals, ongoing projects, "
    "constraints, or relationships. Ignore one-off task details, small talk, "
    "and anything the assistant said about itself.\n\n"
    "Respond with ONLY a JSON array of short fact strings (each under 200 "
    "characters). If there is nothing worth remembering, respond with []."
)

_OPERATIONS_SYSTEM_PROMPT = (
    "You maintain a list of durable, long-term facts about the user. "
    "Given the existing remembered facts (each with an id) and recent conversation turns, "
    "decide what to ADD, UPDATE, or leave unchanged (NOOP). "
    "Only record stable user preferences, identity, goals, ongoing projects, constraints, "
    "or relationships. Ignore transient task details and assistant self-descriptions.\n\n"
    "Respond with ONLY a JSON array of objects, each with:\n"
    '  {"op": "ADD", "text": "<short fact under 200 chars>"}\n'
    '  {"op": "UPDATE", "id": "<existing_fact_id>", "text": "<updated fact under 200 chars>"}\n'
    '  {"op": "NOOP", "id": "<existing_fact_id>", "text": "<unchanged fact>"}\n'
    "If nothing new or changed is worth remembering, respond with []."
)


class FactExtractor:
    """Extract memory-worthy facts from a conversation turn via an engine."""

    def __init__(
        self,
        engine: Any,
        model: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        max_facts_per_turn: int = 10,
        max_fact_chars: int = 200,
        system_prompt: Optional[str] = None,
    ) -> None:
        self._engine = engine
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_facts_per_turn = max_facts_per_turn
        self._max_fact_chars = max_fact_chars
        self._system_prompt = system_prompt or _DEFAULT_SYSTEM_PROMPT

    def extract(self, user_text: str, assistant_text: str = "") -> List[str]:
        """Return durable facts from the exchange. Never raises."""
        user_text = (user_text or "").strip()
        if not user_text:
            return []

        exchange = f"User: {user_text}"
        if assistant_text and assistant_text.strip():
            exchange += f"\nAssistant: {assistant_text.strip()}"

        messages = [
            Message(role=Role.SYSTEM, content=self._system_prompt),
            Message(role=Role.USER, content=exchange),
        ]

        try:
            result = self._engine.generate(
                messages,
                model=self._model,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
        except BrokenPipeError:
            # The classic failure mode: the model call's transport died.
            # Extraction is best-effort, so swallow it.
            logger.debug("Memory extraction aborted: broken pipe", exc_info=True)
            return []
        except Exception:  # noqa: BLE001 — extraction must never crash the worker
            logger.debug("Memory extraction failed", exc_info=True)
            return []

        if isinstance(result, dict):
            content = result.get("content", "") or ""
        else:
            content = str(result)

        return self._parse(content)

    def extract_operations(
        self,
        turns: Sequence[Dict[str, str]],
        existing_facts: Sequence[Any] = (),
        *,
        task_type: str = "extraction",
    ) -> List[Dict[str, Any]]:
        """Extract structured ADD/UPDATE/NOOP operations from conversation turns.

        Never raises; returns ``[]`` on failure or unparseable output.
        """
        transcript_lines: List[str] = []
        for turn in turns:
            role = str(turn.get("role", "user")).strip().capitalize()
            content = str(turn.get("content", "")).strip()
            if content:
                transcript_lines.append(f"{role}: {content}")
        if not transcript_lines:
            return []

        existing_lines: List[str] = []
        valid_ids: set[str] = set()
        for fact in existing_facts:
            fid = getattr(fact, "id", None) or (
                fact.get("id") if isinstance(fact, dict) else ""
            )
            ftext = getattr(fact, "text", None) or (
                fact.get("text") if isinstance(fact, dict) else ""
            )
            if fid and ftext:
                valid_ids.add(str(fid))
                existing_lines.append(f"- [{fid}] {ftext}")

        user_prompt = "Existing facts:\n"
        user_prompt += "\n".join(existing_lines) if existing_lines else "(none)"
        user_prompt += "\n\nRecent conversation turns:\n" + "\n".join(transcript_lines)

        messages = [
            Message(role=Role.SYSTEM, content=_OPERATIONS_SYSTEM_PROMPT),
            Message(role=Role.USER, content=user_prompt),
        ]

        try:
            gen_kwargs: Dict[str, Any] = {
                "model": self._model,
                "temperature": self._temperature,
                "max_tokens": self._max_tokens,
            }
            try:
                result = self._engine.generate(
                    messages,
                    task_type=task_type,
                    **gen_kwargs,
                )
            except TypeError:
                result = self._engine.generate(messages, **gen_kwargs)
        except Exception:  # noqa: BLE001
            logger.debug("Structured fact extraction failed", exc_info=True)
            return []

        if isinstance(result, dict):
            content = result.get("content", "") or ""
        else:
            content = str(result)

        return self._parse_operations(content, valid_ids=valid_ids)

    def _parse_operations(
        self,
        content: str,
        *,
        valid_ids: set[str],
    ) -> List[Dict[str, Any]]:
        if not content or not content.strip():
            return []

        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.MULTILINE
        )
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list):
                    ops: List[Dict[str, Any]] = []
                    for item in parsed:
                        if isinstance(item, dict):
                            op = str(item.get("op", "ADD")).strip().upper()
                            text = self._clean_fact(str(item.get("text", "")))
                            fid = str(item.get("id", "")).strip()
                            if op == "UPDATE" and fid in valid_ids and text:
                                ops.append({"op": "UPDATE", "id": fid, "text": text})
                            elif op == "ADD" and text:
                                ops.append({"op": "ADD", "text": text})
                            elif op == "NOOP":
                                ops.append({"op": "NOOP", "id": fid, "text": text})
                        elif isinstance(item, str):
                            text = self._clean_fact(item)
                            if text:
                                ops.append({"op": "ADD", "text": text})
                        if len(ops) >= self._max_facts_per_turn:
                            break
                    return ops
            except (json.JSONDecodeError, ValueError):
                pass

        # Fallback: treat plain bullet lines as ADD operations
        return [{"op": "ADD", "text": f} for f in self._parse(content)]

    # -- parsing ------------------------------------------------------------

    def _parse(self, content: str) -> List[str]:
        """Parse model output into a clean, deduped, capped list of facts."""
        if not content or not content.strip():
            return []

        raw = self._coerce_to_list(content)

        facts: List[str] = []
        seen: set[str] = set()
        for item in raw:
            fact = self._clean_fact(item)
            if not fact:
                continue
            key = fact.lower()
            if key in seen:
                continue
            seen.add(key)
            facts.append(fact)
            if len(facts) >= self._max_facts_per_turn:
                break
        return facts

    def _coerce_to_list(self, content: str) -> List[str]:
        """Best-effort conversion of model output to a list of strings."""
        # 1. Try to locate and parse a JSON array anywhere in the output
        #    (models often wrap it in prose or code fences).
        match = re.search(r"\[.*\]", content, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list):
                    return [str(x) for x in parsed]
            except (json.JSONDecodeError, ValueError):
                pass

        # 2. Fall back to line-based parsing (markdown bullets / numbered).
        #    Deliberately permissive: small local models routinely answer with
        #    one bare fact per line, and rejecting those would quietly stop
        #    memory capture. Injected text can trivially add list markers, so
        #    filtering here buys no defence — provenance tagging and the
        #    injection scanner in MemoryService are the real gate.
        items: List[str] = []
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line)
            items.append(line)
        return items

    def _clean_fact(self, item: str) -> str:
        fact = str(item).strip().strip("\"'").strip()
        # Drop obvious non-facts the model sometimes emits.
        if not fact or fact.lower() in ("[]", "none", "n/a", "null"):
            return ""
        if len(fact) > self._max_fact_chars:
            fact = fact[: self._max_fact_chars].rstrip()
        return fact


__all__ = ["FactExtractor"]
