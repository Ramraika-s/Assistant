#!/usr/bin/env bash
# Hardened Fedora 45 setup: .venv (Python 3.13), .env (0600), ./.assistant (0700),
# ./workspace, rootless Podman socket, and llama.cpp / NVIDIA NIM readiness.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Ensure user-local tool bins (e.g. uv) are on PATH in non-interactive shells.
for bin_dir in "$HOME/.local/bin" "$HOME/.cargo/bin"; do
  if [[ -d "$bin_dir" && ":$PATH:" != *":$bin_dir:"* ]]; then
    export PATH="$bin_dir:$PATH"
  fi
done

PYTHON_VERSION="${OPENJARVIS_PYTHON_VERSION:-3.13}"
RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
PODMAN_SOCK="unix://${RUNTIME_DIR}/podman/podman.sock"

echo "=== 1. Enabling rootless Podman user socket ==="
if command -v podman >/dev/null 2>&1; then
  if systemctl --user enable --now podman.socket; then
    echo "Enabled podman.socket (${PODMAN_SOCK})."
  else
    echo "Warning: could not enable user podman.socket (is a user systemd session active?)." >&2
  fi
else
  echo "Warning: podman not found on PATH; skipping podman.socket setup." >&2
fi

echo "=== 2. Creating repo-local state (.assistant) and primary workspace (workspace) ==="
mkdir -p "${REPO_ROOT}/.assistant" "${REPO_ROOT}/workspace" "${REPO_ROOT}/models"
chmod 700 "${REPO_ROOT}/.assistant"

echo "=== 3. Bootstrapping .env (0600) from .env.example ==="
ENV_FILE="${REPO_ROOT}/.env"
CREATED_ENV=0
if [[ ! -f "$ENV_FILE" ]]; then
  install -m 600 "${REPO_ROOT}/.env.example" "$ENV_FILE"
  CREATED_ENV=1
else
  chmod 600 "$ENV_FILE"
fi

# Generate secrets inside Python (never passed via CLI args) and only populate
# uncommented, empty key lines so comments like '# DOCKER_HOST=...' are untouched.
python3 - "$ENV_FILE" "$PODMAN_SOCK" "$CREATED_ENV" <<'PY'
import re
import secrets
import sys
from pathlib import Path

env_path = Path(sys.argv[1])
podman_sock = sys.argv[2]
created_env = sys.argv[3] == "1"

txt = env_path.read_text(encoding="utf-8")
updated = []

def set_if_empty(text: str, key: str, value_fn) -> str:
    pattern = re.compile(rf"(?m)^({re.escape(key)}=)[ \t]*$")
    if pattern.search(text):
        value = value_fn()
        updated.append(key)
        return pattern.sub(lambda m: f"{m.group(1)}{value}", text, count=1)
    return text

txt = set_if_empty(txt, "OPENJARVIS_API_KEY", lambda: f"oj_sk_{secrets.token_urlsafe(32)}")
txt = set_if_empty(txt, "LLAMA_API_KEY", lambda: f"llama_{secrets.token_urlsafe(24)}")
txt = set_if_empty(txt, "DOCKER_HOST", lambda: podman_sock)

if updated:
    env_path.write_text(txt, encoding="utf-8")
    action = "Created .env (0600)" if created_env else "Updated existing .env (0600)"
    print(f"{action}; populated: {', '.join(updated)}.")
else:
    print(".env already exists with keys set (permissions verified 0600).")
PY

echo "=== 4. Creating Python ${PYTHON_VERSION} .venv and syncing dependencies ==="
if command -v uv >/dev/null 2>&1; then
  uv python install "${PYTHON_VERSION}"
  SYNC_ARGS=(--python "${PYTHON_VERSION}" --extra server --extra sandbox-docker --extra security-signing)
  if [[ -f "${REPO_ROOT}/uv.lock" ]]; then
    SYNC_ARGS=(--frozen "${SYNC_ARGS[@]}")
  fi
  uv sync "${SYNC_ARGS[@]}"
else
  PY_BIN=""
  for candidate in "python${PYTHON_VERSION}" python3.13 python3.12 python3.11; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PY_BIN="$candidate"
      break
    fi
  done
  if [[ -z "$PY_BIN" ]]; then
    echo "Error: uv is not installed and no compatible Python (3.11-3.13) was found on PATH." >&2
    echo "Install uv (https://docs.astral.sh/uv/) or python3.13 and re-run this script." >&2
    exit 1
  fi
  "$PY_BIN" -m venv "${REPO_ROOT}/.venv"
  "${REPO_ROOT}/.venv/bin/pip" install --upgrade pip
  "${REPO_ROOT}/.venv/bin/pip" install -e ".[server,sandbox-docker,security-signing]"
fi

echo "=== 5. Checking llama.cpp binary ==="
if [[ -x "${REPO_ROOT}/llama.cpp/build/bin/llama-server" ]]; then
  echo "Found llama-server at ./llama.cpp/build/bin/llama-server"
else
  echo "Note: ./llama.cpp/build/bin/llama-server not found yet; compile llama.cpp before selecting local .gguf models."
fi

echo "Setup complete. Activate with 'source .venv/bin/activate' and start with 'jarvis serve --host 127.0.0.1 --port 8000'."
