#!/usr/bin/env bash
# Minimal hardened setup helper for Fedora 45 + rootless Podman + llama.cpp
set -euo pipefail

echo "=== 1. Verifying rootless Podman socket ==="
systemctl --user enable --now podman.socket
PODMAN_SOCK="unix:///run/user/$(id -u)/podman/podman.sock"
echo "Set in your shell profile: export DOCKER_HOST=\"${PODMAN_SOCK}\""

echo "=== 2. Creating dedicated SELinux-safe workspace ==="
mkdir -p "${HOME}/openjarvis-workspace" "${HOME}/.openjarvis"
chmod 700 "${HOME}/.openjarvis"

echo "=== 3. Checking llama-server ==="
if ! command -v llama-server >/dev/null 2>&1; then
  echo "Note: install or build llama.cpp (llama-server) and run:"
  echo "  llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 8080 --api-key \"\$LLAMA_API_KEY\""
fi

echo "=== 4. Installing Python dependencies via uv ==="
uv sync --extra server --extra sandbox-docker
echo "Done. Start server with: DOCKER_HOST=\"${PODMAN_SOCK}\" uv run jarvis serve --host 127.0.0.1 --port 8000"
