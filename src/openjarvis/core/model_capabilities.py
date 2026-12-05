"""Model capability helpers shared across engines and server routes."""

from __future__ import annotations

_EMBEDDING_MODEL_PREFIXES = (
    "all-minilm",
    "bge-",
    "bge_",
    "e5-",
    "e5_",
    "gte-",
    "gte_",
    "jina-embeddings",
    "nomic-bert",
    "nvclip",
    "sentence-transformers",
)

# Non-chat model families commonly advertised in mixed catalogs such as
# NVIDIA NIM's ``/v1/models`` endpoint. They either return 404/422/500 on
# ``/v1/chat/completions`` (base completion-only models, NER/PII extractors,
# embedders, detectors, OCR/speech/image microservices) or are single-purpose
# guardrail/translation endpoints unsuitable as a general chat assistant.
_NON_CHAT_MODEL_SUBSTRINGS = (
    "rerank",
    "nemoretriever",
    "nvclip",
    "starcoder",
    "gliner",
    "-pii",
    "_pii",
    "nemoguard",
    "safety-guard",
    "content-safety",
    "topic-control",
    "llama-guard",
    "shieldgemma",
    "video-detector",
    "image-detector",
    "riva-translate",
    "ising-calibration",
    "nemotron-parse",
    "paddleocr",
    "ocdrnet",
    "deplot",
    "parakeet-",
    "whisper-",
    "canary-",
    "magpie-tts",
    "fastpitch",
    "hifigan",
    "stable-diffusion",
    "sdxl",
    "flux-",
    "edify-",
    "trellis",
    "grounding-dino",
    "segment-anything",
    "kosmos-2",
)


def is_embed_only_model(model_name: str) -> bool:
    """Return whether a model identifier denotes a non-chat embedder.

    Ollama and NVIDIA NIM do not expose chat capabilities through their
    ``/v1/models`` responses, so model selection needs a conservative
    name-based guard. Most embedding models contain ``embed``; the explicit
    prefixes cover common families such as MiniLM, BGE, E5, GTE, and nvclip.
    """
    name = (model_name or "").strip().lower()
    leaf = name.rsplit("/", 1)[-1].split(":", 1)[0]
    return (
        "embed" in leaf
        or "minilm" in leaf
        or leaf.startswith(_EMBEDDING_MODEL_PREFIXES)
    )


def is_non_chat_model(model_name: str) -> bool:
    """Return whether *model_name* is a known non-chat model (embedder, base
    completion-only model, NER/PII extractor, guardrail, detector, speech, or
    image/OCR microservice) that should not be advertised in chat pickers.
    """
    if is_embed_only_model(model_name):
        return True
    name = (model_name or "").strip().lower()
    leaf = name.rsplit("/", 1)[-1].split(":", 1)[0]
    return any(token in leaf for token in _NON_CHAT_MODEL_SUBSTRINGS)


__all__ = ["is_embed_only_model", "is_non_chat_model"]
