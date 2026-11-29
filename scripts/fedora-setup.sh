#!/usr/bin/env bash
# Hardened Fedora 45 setup: .venv, .env (0600), ./.assistant (0700), ./workspace,
# rootless Podman socket, and llama.cpp / NVIDIA NIM readiness.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== 1. Enabling rootless Podman user socket ==="
systemctl --user enable --now podman.socket
PODMAN_SOCK="unix:///run/user/$(id -u)/podman/podman.sock"

echo "=== 2. Creating repo-local state (.assistant) and primary workspace (workspace) ==="
mkdir -p "${REPO_ROOT}/.assistant" "${REPO_ROOT}/workspace" "${REPO_ROOT}/models"
chmod 700 "${REPO_ROOT}/.assistant"

echo "=== 3. Bootstrapping .env (0600) from .env.example ==="
if [[ ! -f "${REPO_ROOT}/.env" ]]; then
  cp "${REPO_ROOT}/.env.example" "${REPO_ROOT}/.env"
  chmod 600 "${REPO_ROOT}/.env"
  OJ_KEY="oj_sk_$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
  LLAMA_KEY="llama_$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
  python3 - "$REPO_ROOT/.env" "$OJ_KEY" "$LLAMA_KEY" "$PODMAN_SOCK" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
txt = p.read_text(encoding="utf-8")
txt = txt.replace("OPENJARVIS_API_KEY=", f"OPENJARVIS_API_KEY={sys.argv[2]}", 1)
txt = txt.replace("LLAMA_API_KEY=", f"LLAMA_API_KEY={sys.argv[3]}", 1)
txt = txt.replace("DOCKER_HOST=", f"DOCKER_HOST={sys.argv[4]}", 1)
p.write_text(txt, encoding="utf-8")
PY
  chmod 600 "${REPO_ROOT}/.env"
  echo "Created .env (0600) with generated OPENJARVIS_API_KEY, LLAMA_API_KEY, and DOCKER_HOST."
else
  chmod 600 "${REPO_ROOT}/.env"
  echo ".env already exists (permissions verified 0600)."
fi

echo "=== 4. Creating Python .venv and syncing dependencies ==="
if command -v uv >/dev/null 2>&1; then
  uv venv "${REPO_ROOT}/.venv"
  uv lock
  uv sync --extra server --extra sandbox-docker --extra security-signing
else
  python3 -m venv "${REPO_ROOT}/.venv"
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
