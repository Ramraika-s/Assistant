#!/usr/bin/env bash
# Start both the OpenJarvis API server and the Vite frontend dev server,
# wiring Vite's HTTP/WebSocket proxy and auth token to connect them cleanly.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

HOST="${HOST:-127.0.0.1}"
FRONTEND_HOST="${FRONTEND_HOST:-127.0.0.1}"
API_PORT="${API_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
ENGINE="${ENGINE:-}"
MODEL="${MODEL:-}"
AGENT="${AGENT:-}"
OPEN_BROWSER=0
START_SEARXNG=1

usage() {
  cat <<'EOF'
Usage: ./run.sh [OPTIONS]

Starts the local SearXNG container, OpenJarvis API server, and React/Vite frontend,
connecting them via Vite's same-origin proxy (/v1, /api, /health + WebSockets), and
tears down all services (including SearXNG) on Ctrl+C / termination.

Options:
  --host HOST             Backend bind address (default: 127.0.0.1)
  --frontend-port PORT    Frontend Vite port (default: 5173)
  --api-port PORT         Backend API port (default: 8000)
  -e, --engine ENGINE     Inference engine backend (e.g. llamacpp, ollama, nim)
  -m, --model MODEL       Default model name
  -a, --agent AGENT       Agent type (simple, orchestrator, react, openhands)
  --no-searxng            Skip starting/stopping the local SearXNG Docker container
  --open                  Open the frontend URL in the default browser
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="${2:?Missing value for --host}"; shift 2 ;;
    --frontend-port) FRONTEND_PORT="${2:?Missing value for --frontend-port}"; shift 2 ;;
    --api-port) API_PORT="${2:?Missing value for --api-port}"; shift 2 ;;
    -e|--engine) ENGINE="${2:?Missing value for --engine}"; shift 2 ;;
    -m|--model) MODEL="${2:?Missing value for --model}"; shift 2 ;;
    -a|--agent) AGENT="${2:?Missing value for --agent}"; shift 2 ;;
    --no-searxng) START_SEARXNG=0; shift ;;
    --open) OPEN_BROWSER=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# Locate Python / jarvis CLI (prefer repo .venv, fall back to uv)
if [[ -x "${REPO_ROOT}/.venv/bin/jarvis" && -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  JARVIS_CMD=("${REPO_ROOT}/.venv/bin/jarvis")
  PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
elif command -v uv >/dev/null 2>&1; then
  JARVIS_CMD=(uv run jarvis)
  PYTHON_BIN="uv run python"
else
  echo "Error: Neither .venv/bin/jarvis nor uv was found. Run ./scripts/fedora-setup.sh or 'make setup' first." >&2
  exit 1
fi

if ! command -v npm >/dev/null 2>&1; then
  echo "Error: npm is required to run the frontend. Install Node.js 22+." >&2
  exit 1
fi

if [[ ! -d "${REPO_ROOT}/frontend" || ! -f "${REPO_ROOT}/frontend/package.json" ]]; then
  echo "Error: frontend/ directory not found at ${REPO_ROOT}/frontend." >&2
  exit 1
fi

# Bootstrap frontend dependencies on first run if missing
if [[ ! -x "${REPO_ROOT}/frontend/node_modules/.bin/vite" ]]; then
  echo "Installing frontend dependencies..."
  (cd "${REPO_ROOT}/frontend" && npm install --no-audit --no-fund)
fi

port_in_use() {
  local port="$1"
  if command -v ss >/dev/null 2>&1; then
    ss -ltn "( sport = :${port} )" 2>/dev/null | grep -q ":${port} "
  elif command -v lsof >/dev/null 2>&1; then
    lsof -iTCP:"${port}" -sTCP:LISTEN -t >/dev/null 2>&1
  else
    return 1
  fi
}

if port_in_use "$API_PORT"; then
  echo "Error: API port ${API_PORT} is already in use. Stop the existing server (e.g. 'uv run jarvis stop') or pass --api-port." >&2
  exit 1
fi

if port_in_use "$FRONTEND_PORT"; then
  echo "Error: Frontend port ${FRONTEND_PORT} is already in use. Pass --frontend-port to choose another port." >&2
  exit 1
fi

# Resolve the API key the backend will enforce so the loopback Vite dev client
# authenticates seamlessly without manual copy-paste.
BACKEND_CONNECT_HOST="$HOST"
if [[ "$HOST" == "0.0.0.0" || "$HOST" == "::" ]]; then
  BACKEND_CONNECT_HOST="127.0.0.1"
fi

RESOLVED_API_KEY="$(
  $PYTHON_BIN -c '
import os
from openjarvis.core.env_loader import load_repo_dotenv
load_repo_dotenv()
key = os.environ.get("OPENJARVIS_API_KEY", "").strip()
if not key and os.environ.get("OPENJARVIS_ALLOW_UNAUTHENTICATED_LOCAL", "") != "1":
    from openjarvis.server.auth_middleware import ensure_local_api_key
    key = ensure_local_api_key()
print(key)
' 2>/dev/null || true
)"

SERVER_PID=""
FRONTEND_PID=""
SEARXNG_COMPOSE_FILE="${REPO_ROOT}/docker/searxng/docker-compose.yml"
SEARXNG_STARTED=0
COMPOSE_CMD=()
CLEANED_UP=0

# Safely load DOCKER_HOST and SEARXNG_URL from repo .env (supports multi-line values)
if [[ -z "${DOCKER_HOST:-}" ]]; then
  RESOLVED_DOCKER_HOST="$(
    $PYTHON_BIN -c '
import os
from openjarvis.core.env_loader import load_repo_dotenv
load_repo_dotenv()
print(os.environ.get("DOCKER_HOST", "").strip())
' 2>/dev/null || true
  )"
  if [[ -n "$RESOLVED_DOCKER_HOST" ]]; then
    export DOCKER_HOST="$RESOLVED_DOCKER_HOST"
  fi
fi

SEARXNG_URL="${SEARXNG_URL:-$(
  $PYTHON_BIN -c '
import os
from openjarvis.core.env_loader import load_repo_dotenv
load_repo_dotenv()
print(os.environ.get("SEARXNG_URL", "http://127.0.0.1:8888").strip().rstrip("/"))
' 2>/dev/null || echo "http://127.0.0.1:8888"
)}"
SEARXNG_URL="${SEARXNG_URL:-http://127.0.0.1:8888}"

if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
  COMPOSE_CMD=(docker compose)
elif command -v podman >/dev/null 2>&1 && podman compose version >/dev/null 2>&1; then
  COMPOSE_CMD=(podman compose)
fi

terminate_tree() {
  local pid="$1"
  local name="$2"
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    return 0
  fi
  echo "Stopping ${name} (PID ${pid})..."
  if command -v setsid >/dev/null 2>&1; then
    kill -TERM "-${pid}" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  else
    pkill -TERM -P "$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
  fi
  for _ in $(seq 1 20); do
    if ! kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
    sleep 0.25
  done
  if command -v setsid >/dev/null 2>&1; then
    kill -KILL "-${pid}" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  else
    pkill -KILL -P "$pid" 2>/dev/null || true
    kill -KILL "$pid" 2>/dev/null || true
  fi
}

cleanup() {
  if [[ "$CLEANED_UP" -eq 1 ]]; then
    return
  fi
  CLEANED_UP=1
  trap - EXIT INT TERM
  terminate_tree "$FRONTEND_PID" "frontend"
  terminate_tree "$SERVER_PID" "API server"
  if [[ "$SEARXNG_STARTED" -eq 1 && ${#COMPOSE_CMD[@]} -gt 0 ]]; then
    echo "Stopping SearXNG container..."
    "${COMPOSE_CMD[@]}" -f "$SEARXNG_COMPOSE_FILE" down --timeout 5 || true
  fi
}
trap cleanup EXIT INT TERM

# 0. Start local SearXNG container (primary free metasearch)
if [[ "$START_SEARXNG" -eq 1 && -f "$SEARXNG_COMPOSE_FILE" ]]; then
  if [[ ${#COMPOSE_CMD[@]} -eq 0 ]]; then
    echo "Warning: Neither 'docker compose' nor 'podman compose' found; skipping SearXNG (OpenJarvis will fall back to ddgs)." >&2
  else
    echo "Starting SearXNG (${COMPOSE_CMD[*]} -f docker/searxng/docker-compose.yml up -d)..."
    if "${COMPOSE_CMD[@]}" -f "$SEARXNG_COMPOSE_FILE" up -d; then
      SEARXNG_STARTED=1
      SEARXNG_READY=0
      for _ in $(seq 1 60); do
        if curl -fsS --max-time 2 "${SEARXNG_URL}/healthz" >/dev/null 2>&1; then
          SEARXNG_READY=1
          break
        fi
        sleep 0.5
      done
      if [[ "$SEARXNG_READY" -eq 1 ]]; then
        echo "SearXNG is healthy at ${SEARXNG_URL}/healthz"
        SEARXNG_JSON_PREVIEW="$(curl -fsS --max-time 6 "${SEARXNG_URL}/search?q=python&format=json" 2>/dev/null | head -c 300 || true)"
        if [[ "$SEARXNG_JSON_PREVIEW" == *'"results"'* ]]; then
          echo "SearXNG JSON search verified (${SEARXNG_URL}/search?q=python&format=json)"
        else
          echo "Warning: SearXNG JSON smoke check did not return results yet (OpenJarvis will fall back to ddgs if needed)." >&2
        fi
      else
        echo "Warning: Timed out waiting for SearXNG /healthz at ${SEARXNG_URL} (OpenJarvis will fall back to ddgs)." >&2
      fi
    else
      SEARXNG_STARTED=0
      echo "Warning: Failed to start SearXNG container (is Docker/Podman running?). Continuing with ddgs fallback." >&2
    fi
  fi
fi

# 1. Start OpenJarvis API server
SERVER_ARGS=(serve --host "$HOST" --port "$API_PORT")
[[ -n "$ENGINE" ]] && SERVER_ARGS+=(--engine "$ENGINE")
[[ -n "$MODEL" ]] && SERVER_ARGS+=(--model "$MODEL")
[[ -n "$AGENT" ]] && SERVER_ARGS+=(--agent "$AGENT")

echo "Starting OpenJarvis API server on http://${BACKEND_CONNECT_HOST}:${API_PORT} ..."
if command -v setsid >/dev/null 2>&1; then
  if [[ -n "$RESOLVED_API_KEY" ]]; then
    OPENJARVIS_API_KEY="$RESOLVED_API_KEY" setsid "${JARVIS_CMD[@]}" "${SERVER_ARGS[@]}" &
  else
    setsid "${JARVIS_CMD[@]}" "${SERVER_ARGS[@]}" &
  fi
else
  if [[ -n "$RESOLVED_API_KEY" ]]; then
    OPENJARVIS_API_KEY="$RESOLVED_API_KEY" "${JARVIS_CMD[@]}" "${SERVER_ARGS[@]}" &
  else
    "${JARVIS_CMD[@]}" "${SERVER_ARGS[@]}" &
  fi
fi
SERVER_PID=$!

# Wait for API server /health to respond (up to 60s, allowing lazy llama-server load)
HEALTH_URL="http://${BACKEND_CONNECT_HOST}:${API_PORT}/health"
API_READY=0
for _ in $(seq 1 120); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "Error: OpenJarvis API server exited during startup." >&2
    exit 1
  fi
  if curl -fsS --max-time 1 "$HEALTH_URL" >/dev/null 2>&1; then
    API_READY=1
    break
  fi
  sleep 0.5
done

if [[ "$API_READY" -ne 1 ]]; then
  echo "Error: Timed out waiting for API server health check at ${HEALTH_URL}." >&2
  exit 1
fi
echo "API server is healthy at http://${BACKEND_CONNECT_HOST}:${API_PORT}"

# 2. Start Vite frontend dev server connected to the API server
FRONTEND_ENV=(
  "VITE_API_URL="
  "OPENJARVIS_VITE_PROXY_TARGET=http://${BACKEND_CONNECT_HOST}:${API_PORT}"
)
# Only inject the local API key into Vite when bound to loopback
if [[ -n "$RESOLVED_API_KEY" && ( "$FRONTEND_HOST" == "127.0.0.1" || "$FRONTEND_HOST" == "localhost" ) ]]; then
  FRONTEND_ENV+=("VITE_OPENJARVIS_API_KEY=${RESOLVED_API_KEY}")
fi

echo "Starting frontend on http://${FRONTEND_HOST}:${FRONTEND_PORT} (proxying to http://${BACKEND_CONNECT_HOST}:${API_PORT}) ..."
if command -v setsid >/dev/null 2>&1; then
  (
    cd "${REPO_ROOT}/frontend"
    exec env "${FRONTEND_ENV[@]}" setsid npm run dev -- --host "$FRONTEND_HOST" --port "$FRONTEND_PORT" --strictPort
  ) &
else
  (
    cd "${REPO_ROOT}/frontend"
    exec env "${FRONTEND_ENV[@]}" npm run dev -- --host "$FRONTEND_HOST" --port "$FRONTEND_PORT" --strictPort
  ) &
fi
FRONTEND_PID=$!

# Wait for frontend port to open (up to 30s)
FRONTEND_URL="http://${FRONTEND_HOST}:${FRONTEND_PORT}"
FRONTEND_READY=0
for _ in $(seq 1 60); do
  if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
    echo "Error: Frontend dev server exited during startup." >&2
    exit 1
  fi
  if curl -fsS --max-time 1 "$FRONTEND_URL" >/dev/null 2>&1; then
    FRONTEND_READY=1
    break
  fi
  sleep 0.5
done

if [[ "$FRONTEND_READY" -ne 1 ]]; then
  echo "Error: Timed out waiting for frontend at ${FRONTEND_URL}." >&2
  exit 1
fi

echo ""
echo "============================================================"
echo "OpenJarvis is running and connected:"
echo "  Frontend UI : ${FRONTEND_URL}"
echo "  Backend API : http://${BACKEND_CONNECT_HOST}:${API_PORT}"
if [[ "$SEARXNG_STARTED" -eq 1 ]]; then
  echo "  SearXNG     : ${SEARXNG_URL} (managed container)"
fi
echo "  Proxy routes: /v1, /api, /health (HTTP + WS) -> Backend API"
echo "Press Ctrl+C to stop all services."
echo "============================================================"
echo ""

if [[ "$OPEN_BROWSER" -eq 1 ]] && command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$FRONTEND_URL" >/dev/null 2>&1 &
fi

# Exit and clean up both processes if either exits unexpectedly
wait -n "$SERVER_PID" "$FRONTEND_PID"
EXIT_CODE=$?
echo "A process exited (code ${EXIT_CODE}); shutting down..." >&2
exit "$EXIT_CODE"
