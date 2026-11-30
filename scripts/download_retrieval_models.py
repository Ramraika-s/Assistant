#!/usr/bin/env python3
"""Download and verify official Qwen3-0.6B Embedding & Reranker Q8_0 GGUFs."""

import hashlib
import struct
import subprocess
import sys
from pathlib import Path

DEST_DIR = Path("./models/retrieval")

EMBED_FILE = DEST_DIR / "Qwen3-Embedding-0.6B-Q8_0.gguf"
EMBED_URL = (
    "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/"
    "Qwen3-Embedding-0.6B-Q8_0.gguf"
)
EMBED_SHA256 = "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439"

RERANK_FILE = DEST_DIR / "qwen3-reranker-0.6b-q8_0.gguf"
RERANK_URL = (
    "https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/resolve/main/"
    "qwen3-reranker-0.6b-q8_0.gguf"
)

SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000_000:
        print(f"[skip] Already exists: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    print(f"[download] {url} -> {dest}")
    subprocess.run(["curl", "-fL", "--progress-bar", "-C", "-", "-o", str(dest), url], check=True)


def verify_sha256(path: Path, expected: str) -> None:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA256 mismatch for {path.name}:\n  expected: {expected}\n  actual:   {actual}")
    print(f"[ok] {path.name} SHA-256 verified.")


def inspect_gguf(path: Path) -> tuple[dict, set[str]]:
    def read_str(f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def read_val(f, vtype: int):
        if vtype == 8:
            return read_str(f)
        if vtype == 9:
            etype, count = struct.unpack("<IQ", f.read(12))
            if etype in SCALAR_SIZES:
                f.seek(count * SCALAR_SIZES[etype], 1)
                return f"<array[{count}]>"
            return [read_val(f, etype) for _ in range(count)]
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[vtype]
        return struct.unpack(fmt, f.read(SCALAR_SIZES[vtype]))[0]

    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise RuntimeError(f"{path.name} is not a valid GGUF file.")
        version = struct.unpack("<I", f.read(4))[0]
        tensor_count, kv_count = struct.unpack("<QQ", f.read(16))
        meta = {}
        for _ in range(kv_count):
            k = read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            meta[k] = read_val(f, vtype)
        tensors = set()
        for _ in range(tensor_count):
            name = read_str(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            f.seek(n_dims * 8 + 4 + 8, 1)
            tensors.add(name)
        print(f"[info] {path.name}: GGUF v{version}, {tensor_count} tensors")
        return meta, tensors


def main() -> None:
    download(EMBED_URL, EMBED_FILE)
    verify_sha256(EMBED_FILE, EMBED_SHA256)

    download(RERANK_URL, RERANK_FILE)
    meta, tensors = inspect_gguf(RERANK_FILE)

    errors = []
    if "cls.output.weight" not in tensors:
        errors.append("Missing tensor: cls.output.weight")
    if meta.get("qwen3.pooling_type") != 4:
        errors.append(f"Expected qwen3.pooling_type == 4 (RANK), got {meta.get('qwen3.pooling_type')}")
    if "tokenizer.chat_template.rerank" not in meta:
        errors.append("Missing metadata: tokenizer.chat_template.rerank")

    if errors:
        print("[FAIL] Reranker GGUF failed verification:\n  - " + "\n  - ".join(errors), file=sys.stderr)
        sys.exit(1)

    print("[ok] Reranker verified: cls.output.weight, pooling_type=4 (RANK), and rerank template present.")


if __name__ == "__main__":
    main()