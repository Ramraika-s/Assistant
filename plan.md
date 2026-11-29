# OpenJarvis Security Remediation & Patch Plan

> **Source Audit:** [`issues.txt`](file:///home/shivam/Desktop/Assistant/issues.txt) (11 primary findings: 1 Critical, 5 High, 4 Medium, 1 Low; plus 1 supplemental Eval Scorers isolation item from Coverage Limitations, co-located security bugs uncovered during codebase verification, and `docs/user-guide/system-access.md` documentation alignment).
>
> **Goal:** Eliminate all Critical/High host-RCE, DNS-rebinding, OAuth CSRF, desktop-privilege, and skill-supply-chain vulnerabilities, close co-located security gaps (e.g., OAuth reflected XSS, `env_passthrough` secret exfiltration, Rust executor missing confirmation check, `overlay.html` `javascript:` link XSS), and harden defaults without breaking existing test invariants or legitimate workflows.

---

## 1. Executive Overview & Phased Execution Strategy

Remediation is organized into four dependency-ordered phases so foundational isolation, authentication, and policy-enforcement primitives land before downstream desktop, connector, and installer changes depend on them:

| Phase | Priority | Findings Covered | Objective |
| --- | --- | --- | --- |
| **Phase 1** | **P0 — Critical / High RCE & Drive-By Compromise** | Findings **1, 2, 3** | Eliminate in-process `eval()`/`exec()` in `ReplTool` & `RLMRepl`; stop browser DNS-rebinding & enforce loopback API auth across server, Tauri, and frontend; wire `enforce_tool_confirmation`, remove unconditional auto-approvals, harden `shell_exec`, and flip `CapabilityPolicy` to `default_deny=True`. |
| **Phase 2** | **P1 — Auth, Desktop Privilege Boundary & Supply Chain** | Findings **4, 5, 6** | Enforce OAuth 2.0 `state` + PKCE (`S256`) and fix reflected XSS in OAuth callbacks; strip unused Tauri shell/autostart capabilities, lock down `run_jarvis_command`, and tighten desktop CSP; validate skill importer paths/symlinks/TOML, gate skill imports with static scanning, and wire `before_tool_call` into `NativeOpenHandsAgent`. |
| **Phase 3** | **P2 — Secret Hygiene, Hardening & Telemetry/Installers** | Findings **7, 8, 9, 10** | Move OAuth tokens/client secrets to OS keyring (`SecretStore`), consolidate 6-file Google token duplication, and enforce least-privilege read-only Google scopes; extract inline scripts from `/dashboard`, `/comparison`, and OAuth HTML to enforce strict server CSP; default `code_interpreter` to hardened Docker/WASM isolation; SHA-256-pin remote installers, default analytics opt-in to **No**, migrate PostHog off `sslip.io`, and remove the orphaned 77 MB Mach-O binary. |
| **Phase 4** | **P3 — Native FFI Safety, Eval Isolation & Docs Alignment** | Finding **11**, **Sec. 12**, **Sec. 13** | Fix macOS Objective-C `on_msg` type-confusion crash, validate/lock `overlay-conversation.json`, and fix `drag` / `nsstring` leaks; container-isolate eval scorers (`coding_task`, `coding_assistant`, `pinchbench`) and replace `eval()` in `webchorearena_env.py`; align `docs/user-guide/system-access.md` with actual implementation. |

### Master Tracking Table

| ID | Severity | Phase | Category | Primary Files | Key Remediation | Breaking-Change Risk | Primary Test Suites |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **F1** | **Critical** | 1 | Agent Tooling & Sandboxing | `src/openjarvis/tools/repl.py`, `src/openjarvis/agents/rlm_repl.py`, `src/openjarvis/agents/rlm.py` | Replace in-process `eval()`/`exec()` with hardened Docker `ContainerReplBackend` + JSON-RPC host tool bridge; fail closed without Docker. | **Medium** (requires Docker for `repl`/`rlm` unless explicit dev opt-in is set) | `tests/tools/test_repl.py`, `tests/agents/test_rlm_repl.py`, `tests/agents/test_rlm.py` |
| **F2** | **High** | 1 | Local API Server & Auth | `src/openjarvis/server/app.py`, `src/openjarvis/server/auth_middleware.py`, `src/openjarvis/cli/serve.py`, `frontend/src-tauri/src/lib.rs`, `frontend/src/lib/api.ts` | Add outermost `TrustedHostMiddleware`; auto-generate/enforce loopback `OPENJARVIS_API_KEY`; validate WS `Origin`; plumb key through Tauri & frontend. | **High** (loopback API/WS now require Bearer/subprotocol key unless `--no-auth`) | `tests/server/test_auth_middleware.py`, `tests/server/test_websocket_auth.py`, `tests/server/test_cors_auth_interaction.py`, `tests/server/test_routes.py`, `frontend/src/lib/api.auth.test.ts` |
| **F3** | **High** | 1 | Agent Tooling & Sandboxing | `src/openjarvis/tools/shell_exec.py`, `src/openjarvis/tools/_stubs.py`, `src/openjarvis/security/capabilities.py`, `src/openjarvis/cli/ask.py`, `src/openjarvis/cli/agent_cmd.py`, `src/openjarvis/server/agent_manager_routes.py`, `rust/crates/openjarvis-tools/src/executor.rs` | Wire `enforce_tool_confirmation`; remove 6 auto-approval bypasses; flip `CapabilityPolicy` `default_deny=True`; remove LLM `env_passthrough`; generalize `docker_shell_exec`; drop `shell_exec` from minimal init/presets. | **High** (shell/destructive tools prompt or require explicit grant/approval) | `tests/tools/test_shell_exec.py`, `tests/security/test_tool_confirmation.py`, `tests/security/test_capabilities.py`, `tests/security/test_security_profiles.py`, `tests/server/test_managed_agent_streaming.py`, `tests/server/test_approval_routes.py` |
| **F4** | **High** | 2 | Local API / OAuth Auth | `src/openjarvis/connectors/oauth.py`, `src/openjarvis/server/connectors_router.py`, `src/openjarvis/connectors/{gdrive,gcalendar,gcontacts,gmail,strava,spotify}.py` | Add `state` CSRF validation (`secrets.compare_digest`) + RFC 7636 PKCE (`S256`); bind server before opening browser; escape reflected HTML errors. | **Low** (transparent to users; callers of `auth_url()`/`handle_callback()` updated) | `tests/connectors/test_oauth_flow.py`, `tests/connectors/test_connectors_router_oauth.py` |
| **F5** | **High** | 2 | Desktop Frontend (Tauri) | `frontend/src-tauri/capabilities/default.json`, `frontend/src-tauri/tauri.conf.json`, `frontend/src-tauri/src/lib.rs`, `frontend/src-tauri/src/overlay.html` | Remove unscoped `shell:*` & `autostart:*` capabilities; replace arbitrary `run_jarvis_command` args with enum; remove `'unsafe-inline'` `script-src` & wildcard `connect-src`. | **Medium** (remote `settings.apiUrl` requires Rust proxy or explicit config) | `cargo test` (`frontend/src-tauri`), `npm test` (`frontend/`), `tests/deployment/test_desktop_network_policy.py` |
| **F6** | **High** | 2 | Skills & Supply Chain | `src/openjarvis/skills/importer.py`, `src/openjarvis/skills/sources/{github,hermes,openclaw}.py`, `src/openjarvis/skills/security.py`, `src/openjarvis/skills/loader.py`, `src/openjarvis/agents/native_openhands.py` | Validate `source`/`name` slug & `is_relative_to()` before `rmtree`; check root/`SKILL.md` symlinks; escape TOML; add install/sync scanner gate; wire `before_tool_call` into `ToolExecutor` & all 4 `NativeOpenHandsAgent` paths. | **Medium** (untrusted skills with injection/malicious scripts blocked by default) | `tests/skills/test_importer.py`, `tests/skills/test_security.py`, `tests/skills/test_cli_install.py`, `tests/agents/test_native_openhands.py`, `tests/agents/test_orchestrator.py` |
| **F7** | **Medium** | 3 | OAuth & Secret Storage | `src/openjarvis/connectors/oauth.py`, `src/openjarvis/security/secret_store.py`, `src/openjarvis/connectors/{google_auth,gdrive,gcalendar,gcontacts,gmail,google_tasks,strava,spotify}.py`, `pyproject.toml` | Store tokens/secrets in OS keyring via `SecretStore` (with `0o600` headless fallback); eliminate 6-file Google duplication; default to per-connector read-only scopes. | **Medium** (existing users re-consent if write scopes needed; auto-migration cleans legacy files) | `tests/connectors/test_oauth_flow.py`, `tests/connectors/test_connectors_router_oauth.py`, `tests/connectors/test_{gdrive,gcalendar,gcontacts,gmail,google_tasks,strava,spotify}.py` |
| **F8** | **Medium** | 3 | Local API Server | `src/openjarvis/server/middleware.py`, `src/openjarvis/server/dashboard.py`, `src/openjarvis/server/comparison.py`, `src/openjarvis/server/connectors_router.py` | Extract inline `<script>`/`<style>` from `/dashboard`, `/comparison`, and OAuth HTML; remove `'unsafe-inline'` & `'unsafe-eval'` from `script-src`; tighten `connect-src`, `object-src`, `frame-ancestors`. | **Low** (must update `test_middleware.py` header assertions) | `tests/server/test_middleware.py`, `tests/server/test_pwa_serving.py` |
| **F9** | **Medium** | 3 | Agent Tooling & Sandboxing | `src/openjarvis/tools/code_interpreter.py`, `src/openjarvis/tools/code_interpreter_docker.py`, `src/openjarvis/sandbox/wasm_runner.py` | Harden `DockerCodeInterpreterTool` (`user`, `cap_drop`, `no-new-privileges`, pinned image) and make it default for `code_interpreter`; gate host fallback behind explicit opt-in; fix `WasmRunner` limits & stdout capture. | **Medium** (requires Docker for default `code_interpreter` unless opted into host) | `tests/tools/test_code_interpreter.py`, `tests/tools/test_code_interpreter_ast.py`, `tests/tools/test_code_interpreter_docker.py`, `tests/sandbox/test_wasm_runner.py` |
| **F10** | **Medium** | 3 | Installers, Telemetry & Binaries | `scripts/install/install.sh`, `scripts/quickstart.sh`, `scripts/install/install-rust.sh`, `deploy/windows/install.ps1`, `frontend/src-tauri/scripts/download-ollama.sh`, `src/openjarvis/cli/_analytics_consent.py`, `src/openjarvis/core/config.py`, `desktop/src-tauri/binaries/ollama-aarch64-apple-darwin` | Download-verify-run with SHA-256 checksums; default analytics prompt to **No** on Enter; move PostHog off `sslip.io` to project HTTPS domain; delete orphaned 77 MB Mach-O binary & duplicate `desktop/src-tauri/src/overlay.html`. | **Low** (updates `test_analytics_consent.py` default-on-Enter tests) | `tests/install/test_analytics_consent.py`, `tests/analytics/`, `tests/deployment/test_packaging.py`, `tests/install/bash/test_install.bats` |
| **F11** | **Low** | 4 | Rust / Tauri FFI | `frontend/src-tauri/src/lib.rs` (L2994–3287) | Guard `isKindOfClass:[NSString class]` before `UTF8String`; JSON-validate & cap `overlay-conversation.json` with atomic `0o600` write; finite-check `drag`; fix `nsstring` leak. | **None** | `cargo test` (`frontend/src-tauri`) |
| **S12** | **Supp.** | 4 | Eval Scorers Isolation | `src/openjarvis/evals/scorers/{coding_task,coding_assistant,pinchbench}.py`, `src/openjarvis/evals/execution/webchorearena_env.py` | Run scorer `exec()` in hardened container/isolated subprocess; replace `eval(func_expr)` in `webchorearena_env.py` with allowlisted evaluator map. | **Low** | `tests/evals/scorers/test_coding_assistant.py` |
| **S13** | **Supp.** | 4 | Documentation Alignment | `docs/user-guide/system-access.md` | Correct 7 stale/inaccurate claims (`apply_patch`, `code_interpreter`, `enforce_tool_confirmation`, `[sandbox]`, `policy.json` vs `yaml`, `default_deny`, `docker_shell_exec`). | **None** | Doc review against Phase 1–3 code |

---

## 2. Cross-Cutting Architectural Constraints & Pitfalls (Must-Read Before Patching)

Review these codebase invariants before writing any patch to avoid silent bypasses or CI regressions:

1. **`DEFAULT_TOOL_CAPABILITIES` AST Completeness Invariant:**
   - `tests/security/test_capabilities.py` (L226–251) AST-scans every `@ToolRegistry.register(...)` decorator under `src/openjarvis/tools/` and asserts exact equality with `DEFAULT_TOOL_CAPABILITIES` in `src/openjarvis/security/capabilities.py` (L235–305).
   - **Rule:** Any new, split, or renamed tool ID (e.g., an ephemeral container shell tool or sandboxed variant) **must** be added to `DEFAULT_TOOL_CAPABILITIES` and assigned `Capability.CODE_EXECUTE` (or appropriate capabilities) in the same commit.

2. **Six Separate Tool-Selection Entry Points:**
   Tool resolution and instantiation happen across **six** independent sites in the repository:
   1. `src/openjarvis/system/builder.py` (L464–534, `_resolve_tools` -> delegates to `MCPServer._auto_discover_tools()` in `src/openjarvis/mcp/server.py` L92–235)
   2. `src/openjarvis/cli/serve.py` (L87–132, `_build_serve_tools`)
   3. `src/openjarvis/cli/ask.py` (L333)
   4. `src/openjarvis/cli/chat_cmd.py` (L265–275)
   5. `src/openjarvis/agents/tool_resolver.py` (L386–463, `resolve_agent_tools` — used by `agent_manager_routes.py` & `agents/executor.py`)
   6. `src/openjarvis/system/orchestrator.py` (L367–370)
   - **Rule:** Centralize sandboxed tool substitution (`code_interpreter` -> `DockerCodeInterpreterTool`, `repl` -> `ContainerReplBackend`, `shell_exec` -> `DockerShellExecTool` where configured) and confirmation-policy wiring in a single shared helper (e.g., `openjarvis/tools/factory.py` or `openjarvis/security/runtime.py`) invoked by all six entry points.

3. **Starlette `TestClient` `Host: testserver` Pitfall (Finding 2):**
   - Starlette/FastAPI `TestClient` defaults `base_url` to `"http://testserver"`, sending `Host: testserver`.
   - **Rule:** Production `TrustedHostMiddleware` in `create_app()` (`src/openjarvis/server/app.py`) must default to `["127.0.0.1", "localhost", "[::1]"]` and **never** include `"testserver"` in production defaults. Update server test `TestClient` fixtures to pass `base_url="http://127.0.0.1"` (or pass `allowed_hosts=["testserver", "127.0.0.1", "localhost"]` explicitly in tests that do not test `Host` validation).

4. **Tauri <-> Local API Key Coordination (Findings 2 & 5):**
   - Currently `frontend/src-tauri/src/lib.rs` spawns `jarvis serve --port 8000` in `boot_backend` (L1589–1640) and `run_jarvis_command` (L1979–2060) without ever reading, generating, or passing `OPENJARVIS_API_KEY`. Only `transcribe_audio` (L2083–2111) sends an `Authorization` header; all other Rust HTTP commands (`fetch_energy`, `fetch_telemetry`, `fetch_traces`, `fetch_trace`, `fetch_learning_stats`, `fetch_learning_policy`, `fetch_memory_stats`, `search_memory`, `fetch_agents`, `fetch_models`, `fetch_savings`, `reload` at L1821–1976, L2073, L2406) and `overlay.html` (L189, L365) send unauthenticated requests.
   - On the frontend, `frontend/src/components/Desktop/hooks/useTauriApi.ts` (L48) and `frontend/src/components/Desktop/lib/api.ts` (L64, L101, L105, L109, L117, L160) call raw `fetch()` without `authHeaders()`.
   - **Rule:** Finding 2's loopback API key enforcement **must** land atomically with Tauri Rust + frontend key plumbing so the desktop app and overlay do not receive `401 Unauthorized`.

5. **Existing Tests That Explicitly Assert Legacy Insecure Behavior:**
   Plan PRs to update these tests alongside their corresponding patches:
   - `tests/server/test_middleware.py` (L57–81, L126–129): asserts exact equality with `SECURITY_HEADERS` and `"media-src 'self' blob:"`.
   - `tests/install/test_analytics_consent.py` (L36, L49, L82): asserts `"\n" -> True` and prompt `"Press Enter or Y to consent, or N to decline"`.
   - `tests/connectors/test_connectors_router_oauth.py` (L44–120): patches `_CONNECTORS_DIR` / `_SHARED_GOOGLE_CREDENTIALS_PATH` / `DEFAULT_CONFIG_DIR` and asserts all 6 Google JSON files are written.
   - `tests/security/test_capabilities.py`: parametrized across both Python and Rust backends; Python `CapabilityPolicy.__init__` (`src/openjarvis/security/capabilities.py:84`) and Rust `CapabilityPolicy::default()` (`rust/crates/openjarvis-security/src/capabilities.rs:158–162`) must be updated together.

6. **`docker_shell_exec` Current Limitation (Finding 3):**
   - `src/openjarvis/tools/docker_shell_exec.py` (L1–172) currently requires a module-global `_active_container` set by `set_active_container()` (only called by `evals/execution/terminalbench_v2_1_env.py:46, 110`) and refuses to run when `_active_container is None`.
   - **Rule:** Presets and minimal configs cannot simply swap `"shell_exec"` for `"docker_shell_exec"` until `DockerShellExecTool` supports an ephemeral, hardened container mode when no benchmark container is bound.

7. **Co-Located Bugs Discovered During Codebase Verification:**
   These were not all itemized in `issues.txt` but sit directly in the same code paths and are folded into the findings below:

   | Co-Located Bug | File & Line | Folded Into |
   | --- | --- | --- |
   | Reflected XSS via unescaped `{error}` / `{exc}` in OAuth callback HTML | `src/openjarvis/server/connectors_router.py:820, 853` | Finding 4 & 8 |
   | `env_passthrough` in `ShellExecTool` allows LLM to exfiltrate host secret env vars (`OPENAI_API_KEY`, etc.) | `src/openjarvis/tools/shell_exec.py:151–158, 212–216` | Finding 3 |
   | Rust `ToolExecutor` has no `requires_confirmation` check and checks timeout post-hoc | `rust/crates/openjarvis-tools/src/executor.rs:51–122` | Finding 3 |
   | `run_jarvis_command` Tauri IPC accepts arbitrary `args: Vec<String>` | `frontend/src-tauri/src/lib.rs:1978–2060` | Finding 5 |
   | `overlay.html` markdown regex permits `javascript:` URLs & lacks `<meta>` CSP | `frontend/src-tauri/src/overlay.html:272` | Finding 5 |
   | `NativeOpenHandsAgent._expand_urls` calls `execute_secured_tool` bypassing `self._executor` (`boundary_guard`, taint, confirmation, hooks) | `src/openjarvis/agents/native_openhands.py:97–129` | Finding 6 |
   | `load_skill` `scan_for_injection` uses `SecretScanner` instead of `InjectionScanner`; `load_skill_markdown` does no scan | `src/openjarvis/skills/loader.py:127–141, 146+` | Finding 6 |
   | `_write_source_metadata` interpolates raw strings into TOML without escaping; `_find_symlinks` skips `resolved.path` & `SKILL.md` | `src/openjarvis/skills/importer.py:98–107, 148–168, 259–269` | Finding 6 |
   | `ask_analytics_consent()` in Python CLI also defaults Enter (`""`) to `True` | `src/openjarvis/cli/_analytics_consent.py:29, 38` | Finding 10 |
   | `download-ollama.sh` fetches `releases/latest/download` with zero version pin or SHA-256 check | `frontend/src-tauri/scripts/download-ollama.sh:76, 110` | Finding 10 |
   | `check_bind_safety` error instructs users to run nonexistent `jarvis auth generate-key` (actual command is `create-key`) | `src/openjarvis/server/auth_middleware.py:121` | Finding 2 |
   | `MountAllowlist._is_under_allowed_root()` returns `True` when `roots` is empty | `src/openjarvis/sandbox/mount_security.py:128–129` | Finding 3 |
   | `ContainerRunner._build_docker_args()` omits `--cap-drop`, `--no-new-privileges`, `--read-only`, `--pids-limit`, `--memory`, `--user`; `Dockerfile.sandbox:70` invokes nonexistent `openjarvis.sandbox.entrypoint` | `src/openjarvis/sandbox/runner.py:105–134`, `deploy/docker/Dockerfile.sandbox:70` | Finding 3 |

---

## 3. Detailed Remediation Specifications

---

### Finding 1 [Critical] — Eliminate In-Process `eval()` / `exec()` Sandbox Escape in `ReplTool` & `RLMRepl`

* **Phase:** Phase 1 (P0)
* **Affected Files & Symbols:**
  * [`src/openjarvis/tools/repl.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/tools/repl.py): `_BLOCKED_PATTERNS` (L28–39), `_REMOVED_BUILTINS` (L42–52), `_SAFE_IMPORT_MODULES` (L55–86), `_make_restricted_builtins()` (L108–114), `ReplTool.spec` (L169–200), `ReplTool.execute()` (L202–245), `ReplTool._exec_with_timeout()` (L291–372).
  * [`src/openjarvis/agents/rlm_repl.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/agents/rlm_repl.py): `_SAFE_MODULES` (L16–27), `_BLOCKED_PATTERNS` (L30–41), `RLMRepl.__init__()` (L57–106), `RLMRepl.security_check()` (L196–201), `RLMRepl.execute()` (L203–232).
  * [`src/openjarvis/agents/rlm.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/agents/rlm.py): `_RLMReplTool` (L99–130), `RLMAgent.run()` (L238–261 — injects `llm_query`, `llm_batch`, `tool_call`, `read_file`, `read_file_chunk`, `context`, `FINAL`, `FINAL_VAR`, `answer`).
  * [`src/openjarvis/mcp/server.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/mcp/server.py) (L135–137): auto-discovers `repl` in `_auto_discover_tools()`.
  * [`src/openjarvis/security/capabilities.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/security/capabilities.py) (L235–305): `DEFAULT_TOOL_CAPABILITIES`.

* **Root Cause & Co-Located Gaps:**
  1. Both `ReplTool` and `RLMRepl` compile and run arbitrary LLM-generated Python inside the **main OpenJarvis Python interpreter process** using `eval()`/`exec()`, relying on literal substring blocklists (`_BLOCKED_PATTERNS`) and trimmed `__builtins__`. Python object introspection (`().__class__.__bases__[0].__subclasses__()`, `getattr`, exception frame inspection) trivially bypasses substring checks to recover unrestricted modules (`os`, `subprocess`), achieve host RCE, and read in-process secrets (`app.state.api_key`, `os.environ`, OAuth tokens).
  2. `_exec_with_timeout()` uses `sys.settrace` on a daemon thread, which cannot interrupt blocking C extensions or system calls (`repl.py:362–370`).
  3. `ReplTool.spec` (`repl.py:169–200`) does not declare `required_capabilities=["code:execute"]` or `requires_confirmation=True`, and `MCPServer._auto_discover_tools()` exposes `repl` automatically.

* **Exact Patch Design & Implementation Steps:**
  1. **Create an isolated container REPL backend (`src/openjarvis/sandbox/python_repl_worker.py` & `src/openjarvis/sandbox/repl_backend.py`):**
     * Build a minimal worker script (`python_repl_worker.py`) that runs inside a hardened, long-lived (per-session) disposable Docker container and maintains a persistent Python namespace across calls.
     * Container security flags (matching hardened `DockerCodeInterpreterTool`):
       * Digest-pinned `python:3.12-slim@sha256:...`
       * `user="65534:65534"` (nobody)
       * `cap_drop=["ALL"]`
       * `security_opt=["no-new-privileges:true"]`
       * `network_disabled=True`
       * `read_only=True`
       * `tmpfs={"/tmp": "size=64m,noexec,nosuid,nodev"}`
       * `pids_limit=64`, `mem_limit="512m"`, `nano_cpus=1_000_000_000`
     * Transport: newline-delimited JSON-RPC over attached container `stdin`/`stdout` (no network socket required):
       * Host -> Worker messages: `{"op": "exec", "code": ...}`, `{"op": "set_var", "name": ..., "value": ...}`, `{"op": "get_var", "name": ...}`, `{"op": "reset"}`, `{"op": "ping"}`.
       * Worker -> Host callback RPC (required by `RLMRepl`): `{"op": "host_call", "id": ..., "fn": "llm_query" | "llm_batch" | "tool_call" | "read_file" | "read_file_chunk", "args": ..., "kwargs": ...}` paired with Host -> Worker `{"op": "host_result", "id": ..., "ok": true, "value": ...}`.
       * In the worker, `FINAL(v)`, `FINAL_VAR(name)`, and `answer["ready"]` state are returned alongside `stdout`/`stderr` in the `exec` response so `RLMRepl.is_terminated` and `RLMRepl.final_answer` stay synchronized on the host without exposing host objects.
       * On the host side, `tool_call` callbacks continue to execute through `RLMAgent`'s canonical `ToolExecutor` (preserving RBAC, taint, confirmation, and rate limits).
  2. **Hard timeout & lifecycle management:**
     * Enforce wall-clock timeouts by calling `container.kill()` + `container.remove(force=True)` if the JSON-RPC response does not arrive within `timeout` seconds (unlike `sys.settrace`, this terminates C extensions and `time.sleep` immediately).
     * Stream/read stdout+stderr with a strict byte cap (`max_output`) rather than buffering unbounded output.
     * Destroy session containers on LRU eviction, `reset=True` (namespace reset or container recycle), `ReplTool.close()` / `RLMRepl.close()`, and `atexit`.
  3. **Remove in-process `eval()` / `exec()` completely:**
     * Delete `_BLOCKED_PATTERNS`, `_REMOVED_BUILTINS`, `_make_restricted_builtins()`, `_exec_with_timeout()`, and in-process `eval()`/`exec()` from `src/openjarvis/tools/repl.py` and `src/openjarvis/agents/rlm_repl.py`.
     * Delegate `ReplTool.execute()` and `RLMRepl.execute()` to `ContainerReplBackend`.
     * **Fail closed** if Docker SDK or the Docker daemon is unavailable, returning an explicit error (`"Sandboxed REPL requires Docker (uv sync --extra sandbox-docker). Refusing in-process execution."`).
     * *Optional dev escape hatch:* If an offline/CI mode without Docker is desired, allow an explicit **disabled-by-default** flag (`allow_unsandboxed_repl: bool = False` / `OPENJARVIS_ALLOW_UNSAFE_REPL=1`) that spawns an **isolated external subprocess** (`python -I -B -S` with scrubbed env, `RLIMIT_CPU`/`RLIMIT_AS`/`RLIMIT_FSIZE`/`RLIMIT_NPROC`/`RLIMIT_NOFILE`, and JSON-RPC over pipes)—**never** `eval()`/`exec()` inside the main OpenJarvis process.
  4. **Harden `ReplTool.spec` & MCP auto-discovery:**
     * Add `required_capabilities=["code:execute"]` to `ReplTool.spec` (`repl.py:169–200`).
     * Remove `"repl"` from `MCPServer._auto_discover_tools()` (`mcp/server.py:135–137`) unless explicitly enabled in config.

* **Breaking Changes & Migration Notes:**
  * `ReplTool` and `RLMAgent` will require Docker running locally by default. Update `RLMAgent` tests to use a mocked `ContainerReplBackend` (unit tests) and real Docker (integration tests marked accordingly).
  * Non-JSON-serializable Python objects cannot cross `RLMRepl.set_variable()` / `final_answer` when running across the container boundary; verify `RLMAgent` only injects JSON-compatible values (`context` string, tool arg names).

* **Verification & New Tests:**
  * Existing suites: `pytest tests/tools/test_repl.py tests/agents/test_rlm_repl.py tests/agents/test_rlm.py`
  * New tests to add:
    1. Object-introspection escape test (`().__class__.__bases__[0].__subclasses__()`) verifies host `os.environ` / `app.state.api_key` / host filesystem paths cannot be read.
    2. Fail-closed test when `docker.from_env()` raises or `docker` is missing (must not fall back to in-process `exec`).
    3. Hard-timeout test (`while True: pass` and `time.sleep(999)`) verifies container is killed and removed within timeout + grace window.
    4. `RLMRepl` bridge test verifying `llm_query`, `tool_call` (routed through `ToolExecutor`), `FINAL()`, and `FINAL_VAR()` work end-to-end across the container boundary.

---

### Finding 2 [High] — Mitigate DNS Rebinding & Enforce Loopback API Key Auth

* **Phase:** Phase 1 (P0)
* **Affected Files & Symbols:**
  * [`src/openjarvis/server/app.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/server/app.py): `create_app()` (L159–284, L319, L490–525).
  * [`src/openjarvis/server/auth_middleware.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/server/auth_middleware.py): `AuthMiddleware` (L30–96), `generate_api_key()` (L99–101), `check_bind_safety()` (L104–124; typo at L121), `authenticate_websocket()` (L160–190), `websocket_authorized()` (L192–205).
  * [`src/openjarvis/cli/serve.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/cli/serve.py) (L721–736, L780–803).
  * [`src/openjarvis/cli/auth_cmd.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/cli/auth_cmd.py) (L23–54).
  * [`src/openjarvis/core/config.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/core/config.py): `ServerConfig`.
  * [`frontend/src-tauri/src/lib.rs`](file:///home/shivam/Desktop/Assistant/frontend/src-tauri/src/lib.rs): `boot_backend` (L1589–1640), `run_jarvis_command` (L1979–2060), Rust HTTP commands (`fetch_energy`, `fetch_telemetry`, `fetch_traces`, `fetch_trace`, `fetch_learning_stats`, `fetch_learning_policy`, `fetch_memory_stats`, `search_memory`, `fetch_agents`, `fetch_models`, `fetch_savings`, `reload` at L1821–1976, L2073, L2406).
  * [`frontend/src-tauri/src/overlay.html`](file:///home/shivam/Desktop/Assistant/frontend/src-tauri/src/overlay.html) (L189, L365).
  * [`frontend/src/lib/api.ts`](file:///home/shivam/Desktop/Assistant/frontend/src/lib/api.ts) (L85–151), [`frontend/src/components/Desktop/hooks/useTauriApi.ts`](file:///home/shivam/Desktop/Assistant/frontend/src/components/Desktop/hooks/useTauriApi.ts) (L48), [`frontend/src/components/Desktop/lib/api.ts`](file:///home/shivam/Desktop/Assistant/frontend/src/components/Desktop/lib/api.ts) (L64, L101, L105, L109, L117, L160).

* **Root Cause & Co-Located Gaps:**
  1. `create_app()` does not register `TrustedHostMiddleware` or validate HTTP `Host` headers. Any website visited by the user can perform DNS rebinding (`attacker.example:8000` -> `127.0.0.1:8000`) to make same-origin HTTP and WebSocket calls (bypassing CORS).
  2. Loopback `jarvis serve` defaults to `api_key=""`, disabling both `AuthMiddleware` (`auth_middleware.py:49`) and `authenticate_websocket()` (`auth_middleware.py:176–177`).
  3. `app.py:511–512` wraps `app.add_middleware(AuthMiddleware, api_key=api_key)` in a broad `except Exception` that logs at `debug` and silently continues without auth.
  4. `authenticate_websocket()` does not check the WebSocket handshake `Origin` header when present.
  5. `check_bind_safety()` (`auth_middleware.py:121`) prints `Run: jarvis auth generate-key`, which does not exist (`auth_cmd.py:23` defines `create-key`).
  6. Tauri's Rust backend and several Desktop frontend helpers (`useTauriApi.ts:48`, `components/Desktop/lib/api.ts`) never read or send `OPENJARVIS_API_KEY`.

* **Exact Patch Design & Implementation Steps:**
  1. **Register `TrustedHostMiddleware` outermost in `create_app()` (`src/openjarvis/server/app.py`):**
     * Add `allowed_hosts: list[str] | None = None` parameter to `create_app()`, `OPENJARVIS_ALLOWED_HOSTS` (comma-separated) env var, and `allowed_hosts: list[str]` field on `ServerConfig` (`core/config.py`).
     * Default `allowed_hosts` to `["127.0.0.1", "localhost", "[::1]"]` (matching hostnames regardless of port — Starlette `TrustedHostMiddleware` strips `:port` before matching `allowed_hosts`).
     * Strip literal `"*"` unless explicitly allowed via a dedicated non-default flag (refuse accidental wildcard host exposure).
     * Register `app.add_middleware(TrustedHostMiddleware, allowed_hosts=_allowed_hosts)` **after** `CORSMiddleware` (`app.py:518–524`) so it runs **outermost** on both HTTP and WebSocket upgrade scopes.
     * Ensure Starlette `TestClient` callers in `tests/server/` pass `base_url="http://127.0.0.1"` or explicit test `allowed_hosts`.
  2. **Auto-generate and enforce `OPENJARVIS_API_KEY` on loopback by default:**
     * Add `ensure_local_api_key(config_path: Path | None = None) -> str` in `auth_middleware.py` (or `cli/auth_cmd.py`): checks `os.environ.get("OPENJARVIS_API_KEY")` -> `[server.auth].api_key` in `config.toml` -> generates a new `oj_sk_...` key via `generate_api_key()`, persists it cleanly (via TOML-safe update with `0o600`, and migrated to `SecretStore` in Finding 7), and returns it.
     * In `cli/serve.py` (L721–736), call `ensure_local_api_key()` by default even for loopback binds. Add an explicit `--no-auth` CLI flag (and `OPENJARVIS_ALLOW_UNAUTHENTICATED_LOCAL=1` for CI/explicit opt-out on loopback only; non-loopback continues to exit via `check_bind_safety()`).
     * In `app.py:506–512`, remove the `try/except Exception` swallow around `app.add_middleware(AuthMiddleware, api_key=api_key)` so middleware registration errors fail closed.
     * Fix `check_bind_safety()` (`auth_middleware.py:121`): `jarvis auth generate-key` -> `jarvis auth create-key`.
  3. **Validate WebSocket `Origin` in `authenticate_websocket()` (`auth_middleware.py:160–190`):**
     * Store resolved `_origins` on `app.state.cors_origins` in `create_app()`.
     * In `authenticate_websocket()`, if the handshake includes an `Origin` header, verify it matches `websocket.app.state.cors_origins` (when configured) before accepting the upgrade. Non-browser clients without `Origin` still authenticate via `Authorization: Bearer <key>`.
  4. **Plumb `OPENJARVIS_API_KEY` through Tauri Rust, `overlay.html`, and Frontend:**
     * In `frontend/src-tauri/src/lib.rs`:
       * On startup, load or generate the local API key (matching `ensure_local_api_key()` via `~/.openjarvis/config.toml` or env), store it in Tauri managed state (`AppApiKeyState`), and inject `OPENJARVIS_API_KEY` into the environment of child processes spawned by `boot_backend` (L1589–1640) and `run_jarvis_command` (L1979–2060).
       * Attach `.bearer_auth(&api_key)` to every Rust `reqwest` call targeting the local server (`L1821–1976`, `L2073`, `L2406`).
       * Expose a Tauri command `get_api_key(state)` returning the local key only to the `"main"` window.
       * Inject the key into `overlay.html` (or proxy overlay `/v1/*` requests through a Tauri Rust command rather than embedding a raw key in WebView HTML).
     * In `frontend/src/lib/api.ts` (L85–151): initialize an in-memory API key via `invoke("get_api_key")` when running in Tauri (avoid persisting secrets in `localStorage` unnecessarily).
     * Update raw `fetch()` calls in `frontend/src/components/Desktop/hooks/useTauriApi.ts:48` and `frontend/src/components/Desktop/lib/api.ts:64,101,105,109,117,160` to use `apiFetch()` / `authHeaders()`.

* **Breaking Changes & Migration Notes:**
  * Local `curl http://127.0.0.1:8000/v1/...` or third-party scripts calling `jarvis serve` without an `Authorization: Bearer <key>` header will now receive `401` unless the user reads the key from `config.toml` / `jarvis auth show-key` or starts the server with `--no-auth`.
  * Reverse-proxy deployments accessing OpenJarvis via a custom hostname must set `OPENJARVIS_ALLOWED_HOSTS` or `[server] allowed_hosts`.

* **Verification & New Tests:**
  * Existing suites: `pytest tests/server/test_auth_middleware.py tests/server/test_websocket_auth.py tests/server/test_cors_auth_interaction.py tests/server/test_routes.py`, `npm test` (`frontend/src/lib/api.auth.test.ts`, `useAgentEvents.test.ts`), `cargo test` in `frontend/src-tauri`.
  * New tests to add:
    1. DNS-rebinding regression: HTTP `GET /v1/models` and WS `/v1/agents/events` with `Host: attacker.example:8000` -> rejected with `400` / closed before handshake.
    2. WebSocket `Origin: https://evil.example` -> rejected even if key check is disabled or valid.
    3. Loopback `jarvis serve` startup auto-generates `oj_sk_...` key (`0o600`) when none exists and enforces auth on `/v1/*` and `/api/*`.
    4. `AuthMiddleware` init failure raises instead of silently running unauthenticated.

---

### Finding 3 [High] — Harden Host `shell_exec`, Wire `enforce_tool_confirmation`, Remove Auto-Approvals & Flip `CapabilityPolicy` to `default_deny=True`

* **Phase:** Phase 1 (P0)
* **Affected Files & Symbols:**
  * [`src/openjarvis/tools/shell_exec.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/tools/shell_exec.py): `_run_shell()` (L90–116), `ShellExecTool` (L119–267; `env_passthrough` L151–158 & L212–216; `working_dir` L189–203).
  * [`src/openjarvis/tools/_stubs.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/tools/_stubs.py): `ToolExecutor.__init__()` (L193–215), confirmation gate (L400–418).
  * [`src/openjarvis/security/subprocess_sandbox.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/security/subprocess_sandbox.py) (L15–124).
  * [`src/openjarvis/security/capabilities.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/security/capabilities.py): `CapabilityPolicy.__init__()` (L84 `default_deny: bool = False`), `DEFAULT_TOOL_CAPABILITIES` (L235–305).
  * [`rust/crates/openjarvis-security/src/capabilities.rs`](file:///home/shivam/Desktop/Assistant/rust/crates/openjarvis-security/src/capabilities.rs) (L158–162): `CapabilityPolicy::default()`.
  * [`rust/crates/openjarvis-tools/src/executor.rs`](file:///home/shivam/Desktop/Assistant/rust/crates/openjarvis-tools/src/executor.rs) (L51–122): Rust `ToolExecutor`.
  * [`src/openjarvis/core/config.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/core/config.py): `CapabilitiesConfig` (L1423–1428), `SecurityConfig.enforce_tool_confirmation` (L1444), `generate_minimal_toml()` (L2214).
  * [`src/openjarvis/security/__init__.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/security/__init__.py) (`SecurityContext`, `setup_security()` L25–133) & [`src/openjarvis/security/runtime.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/security/runtime.py) (L23–161).
  * Auto-approval sites:
    * [`src/openjarvis/cli/ask.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/cli/ask.py) (L442–443, L480–481)
    * [`src/openjarvis/cli/agent_cmd.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/cli/agent_cmd.py) (L824–852)
    * [`src/openjarvis/server/agent_manager_routes.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/server/agent_manager_routes.py) (L1041–1042, L1330–1331, L1901–1902, L1984–1985)
  * Sandboxed shell & container runner:
    * [`src/openjarvis/tools/docker_shell_exec.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/tools/docker_shell_exec.py) (L1–172)
    * [`src/openjarvis/sandbox/runner.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/sandbox/runner.py) (L105–134)
    * [`src/openjarvis/sandbox/mount_security.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/sandbox/mount_security.py) (L128–129)
    * [`deploy/docker/Dockerfile.sandbox`](file:///home/shivam/Desktop/Assistant/deploy/docker/Dockerfile.sandbox) (L70)
  * Presets/configs enabling `shell_exec`:
    * [`src/openjarvis/core/config.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/core/config.py) (L2214), [`src/openjarvis/cli/_bootstrap.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/cli/_bootstrap.py) (L159–160)
    * `configs/openjarvis/examples/{code-assistant,morning-digest-mac,morning-digest-linux,full-system-access}.toml`
    * `src/openjarvis/agents/templates/code_reviewer.toml` (L9), `src/openjarvis/templates/data/{debugger,security-auditor,monitor}.toml`

* **Root Cause & Co-Located Gaps:**
  1. `SecurityConfig.enforce_tool_confirmation` (`core/config.py:1444`) is parsed into TOML/Rust config but **completely dead** at runtime.
  2. Six production call sites pass `interactive=True, confirm_callback=lambda _prompt: True`, silently auto-approving `shell_exec`, `git_commit`, and `agent_kill` in `jarvis ask`, `jarvis agent ask` (`--yes` defaults to `True`), and all 4 managed-agent/channel routes in `agent_manager_routes.py`.
  3. `CapabilityPolicy` defaults to `default_deny=False` in Python (`capabilities.py:84`) and Rust (`capabilities.rs:158–162`), and `CapabilitiesConfig.enabled` defaults to `False` (`config.py:1426`).
  4. `ShellExecTool` executes `subprocess.Popen(command, shell=True)` directly on host, ignores `security.allowed_dirs` / `is_sensitive_file()`, and lets the LLM specify arbitrary `env_passthrough` variable names (e.g., `OPENAI_API_KEY`, `OPENJARVIS_API_KEY`) to leak host secrets into child stdout.
  5. `rust/crates/openjarvis-tools/src/executor.rs` lacks any `requires_confirmation` check, and `subprocess_sandbox.py` is unused dead code with no secret env deny-list.
  6. `jarvis init` (`generate_minimal_toml`) and `install.sh` (`_bootstrap.py`) enable `shell_exec` out of the box.

* **Exact Patch Design & Implementation Steps:**
  1. **Wire `security.enforce_tool_confirmation` end-to-end & eliminate silent auto-approvals:**
     * Add `enforce_tool_confirmation: bool = True` to `SecurityContext` (`security/__init__.py`), `agent_security_kwargs()`, `wire_agent_security()` (`security/runtime.py`), and `ToolExecutor.__init__()` (`tools/_stubs.py`).
     * In `ToolExecutor.execute()` (`tools/_stubs.py:400–418`), tag interactive callbacks explicitly (e.g., reject/warn when `enforce_tool_confirmation=True` and no real interactive/approval-store handler is supplied; fail closed when `interactive=False` or `confirm_callback is None`).
     * Also mark `file_write` and `apply_patch` `requires_confirmation=True` when `security.allowed_dirs` is empty (unrestricted host writes), and keep `shell_exec`, `git_commit`, `agent_kill`, and opt-in host `code_interpreter` requiring confirmation.
     * Fix all 6 auto-approval sites:
       * `cli/ask.py:442–443, 480–481`: prompt via `click.confirm(..., default=False)` when `sys.stdin.isatty()`; fail closed on non-TTY unless the user explicitly passed `--yes`.
       * `cli/agent_cmd.py:824–852`: flip `--yes/--no-yes` flag default from `auto_approve=True` to `auto_approve=False`.
       * `server/agent_manager_routes.py` (L1041, L1330, L1901, L1984): replace `lambda _prompt: True` with an `ApprovalStore`-backed callback (`src/openjarvis/tools/approval_store.py`) that queues a `pending_action` (tier `TIER_HIGH`), emits an SSE/WebSocket `approval_required` event, and awaits `/v1/approvals/{id}/approve` or `/deny` with bounded timeout (failing closed on timeout, denial, or headless channels without an interactive approver).
     * Add `requires_confirmation` enforcement (failing closed when no callback is wired) and pre-execution timeout wrapping to Rust `ToolExecutor` (`rust/crates/openjarvis-tools/src/executor.rs:51–122`).
  2. **Flip `CapabilityPolicy` & `CapabilitiesConfig` to fail-closed `default_deny=True`:**
     * Change `CapabilityPolicy.__init__(..., default_deny: bool = True)` in `src/openjarvis/security/capabilities.py:84` and `CapabilityPolicy::default()` (`default_deny: true`) in `rust/crates/openjarvis-security/src/capabilities.rs:158–162`.
     * Change `CapabilitiesConfig` defaults in `src/openjarvis/core/config.py:1423–1428` to `enabled: bool = True`, `default_deny: bool = True`.
     * Ensure `setup_security()` (`security/__init__.py:81–91`) keeps the safe `_default` baseline (`file:read`, `network:fetch`, `memory:read`, `memory:write`) when no policy file is provided—so safe agents work out of the box while `code:execute`, `file:write`, and `system:admin` require explicit policy grants (or `"personal"` profile opt-in).
  3. **Harden `ShellExecTool` & `subprocess_sandbox.py`:**
     * Remove LLM-controlled `env_passthrough` from `ShellExecTool.spec` (`shell_exec.py:151–158`) and instead take an operator-configured `allowed_env_vars` list on `__init__`, filtered through a strict secret deny-list (`*_API_KEY`, `*_SECRET*`, `*_TOKEN*`, `*_PASSWORD*`, `AWS_*`, `OPENJARVIS_API_KEY`, `GITHUB_*`, `SSH_*`). Apply the same secret deny-list to `subprocess_sandbox.py:build_safe_env()`.
     * Validate `working_dir` in `shell_exec.py:189–203` against `security.allowed_dirs` using `validate_allowed_dirs()` and `is_sensitive_file()`.
     * Either remove unused `subprocess_sandbox.py` (if superseded by Docker/argv execution) or convert `run_sandboxed()` away from `shell=True` to `shlex.split`/argv execution with `RLIMIT_AS`/`RLIMIT_CPU`/`RLIMIT_NPROC`.
  4. **Generalize `DockerShellExecTool`, fix sandbox hardening, and update defaults/presets:**
     * Extend `src/openjarvis/tools/docker_shell_exec.py` to support an **ephemeral hardened container mode** when `_active_container` is `None` (keeping TerminalBench's `set_active_container()` intact): `user="65534:65534"`, `cap_drop=["ALL"]`, `security_opt=["no-new-privileges:true"]`, `network_disabled=True`, `read_only=True`, `tmpfs={"/tmp": "size=64m"}`, `pids_limit=100`, `mem_limit="512m"`, and workspace mounts validated by `MountAllowlist`.
     * Fix `MountAllowlist._is_under_allowed_root()` (`src/openjarvis/sandbox/mount_security.py:128–129`) to fail closed (`return False`) when `roots` is empty.
     * Harden `ContainerRunner._build_docker_args()` (`src/openjarvis/sandbox/runner.py:105–134`) with `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--read-only`, `--pids-limit`, `--memory`, `--cpus`, `--user`. Implement `src/openjarvis/sandbox/entrypoint.py` (referenced by `deploy/docker/Dockerfile.sandbox:70`) and `ContainerRunner.close()` (called by `JarvisSystem.close()` at `system/core.py:318`), or deprecate unused `Dockerfile.sandbox`.
     * Remove `"shell_exec"` from `generate_minimal_toml()` (`core/config.py:2214`), `cli/_bootstrap.py:159–160`, and standard presets/templates (`code-assistant.toml`, `morning-digest-mac.toml`, `morning-digest-linux.toml`, `code_reviewer.toml`, `debugger.toml`, `security-auditor.toml`, `monitor.toml`), replacing with `docker_shell_exec` or omitting shell tools; retain `shell_exec` only in `full-system-access.toml` with a prominent risk banner.
     * Update `DEFAULT_TOOL_CAPABILITIES` for any new/modified tool IDs.

* **Breaking Changes & Migration Notes:**
  * Existing `jarvis agent ask` automation expecting auto-approval must pass `--yes` explicitly.
  * Managed agents in the web UI/desktop app calling `shell_exec` or `git_commit` will pause for user approval in the Approvals UI rather than running silently.
  * Fresh `jarvis init` configs no longer enable `shell_exec` or `code:execute` by default; users needing host shell must enable it and grant `code:execute` (or select `--profile personal` / `full-system-access.toml`).

* **Verification & New Tests:**
  * Existing suites: `pytest tests/tools/test_shell_exec.py tests/security/test_tool_confirmation.py tests/security/test_capabilities.py tests/security/test_security_profiles.py tests/security/test_setup_security.py tests/security/test_subprocess_sandbox.py tests/sandbox/test_mount_security.py tests/server/test_managed_agent_streaming.py tests/server/test_approval_routes.py` and `cargo test` in `rust/`.
  * New tests to add:
    1. `ShellExecTool` rejects `env_passthrough=["OPENAI_API_KEY"]` and `working_dir` outside `allowed_dirs` / on sensitive paths.
    2. `CapabilityPolicy()` (no args) denies `code:execute` / `file:write` by default in both Python and Rust.
    3. `agent_manager_routes.py` does not auto-approve `requires_confirmation=True` tools; queues approval in `ApprovalStore` and blocks on denial/timeout.
    4. `cli/agent_cmd.py` without `--yes` does not auto-approve.
    5. `DockerShellExecTool` runs ephemeral container with `--cap-drop=ALL`, `--no-new-privileges`, and `network_disabled=True` when no TerminalBench container is active.

---

### Finding 4 [High] — Enforce OAuth 2.0 `state` (CSRF) & PKCE on All Localhost & Server Callbacks

* **Phase:** Phase 2 (P1)
* **Affected Files & Symbols:**
  * [`src/openjarvis/connectors/oauth.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/connectors/oauth.py): `OAuthProviderConfig`, `build_google_auth_url()` (L193–227), `exchange_google_token()` (L353–394), `run_oauth_flow()` / `_CallbackHandler.do_GET()` (L397–548; dead `lsof` at L498–501; host mismatch L184 vs L507), `_wait_for_callback_code()` / `_Handler.do_GET()` (L556–632), `_exchange_token()` (L635–663), `run_connector_oauth()` (L666–739; browser opened at L714 before bind at L621).
  * [`src/openjarvis/server/connectors_router.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/server/connectors_router.py): `oauth_start()` (L743–788), `oauth_callback()` (L790–883; unescaped `{error}` at L820 & `{exc}` at L853).
  * Per-connector wrappers: [`gdrive.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/connectors/gdrive.py) (L171–208), [`gcalendar.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/connectors/gcalendar.py) (L284–316), [`gcontacts.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/connectors/gcontacts.py) (L188–220), [`gmail.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/connectors/gmail.py) (L416–427), [`strava.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/connectors/strava.py) (L91–142), [`spotify.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/connectors/spotify.py) (L67–118).

* **Root Cause & Co-Located Gaps:**
  1. Neither `state` nor RFC 7636 PKCE (`code_challenge` / `code_verifier`) is generated or verified in CLI localhost OAuth or FastAPI `/oauth/start` + `/oauth/callback`, allowing OAuth login CSRF and authorization-code injection.
  2. `_wait_for_callback_code()` ignores `path` inside `_Handler.do_GET()` (L573–574) and `run_connector_oauth()` opens the browser at L714 *before* binding the localhost HTTP server at L621.
  3. `oauth.py:498–501` invokes `subprocess.run(["lsof", ...])` and discards the result.
  4. `connectors_router.py:820, 853` interpolates raw `{error}` query parameter and `{exc}` exception text directly into `HTMLResponse` without `html.escape()` (**reflected XSS**).

* **Exact Patch Design & Implementation Steps:**
  1. **Add cryptographic `state` and PKCE helpers in `src/openjarvis/connectors/oauth.py`:**
     * `generate_oauth_state() -> str`: `secrets.token_urlsafe(32)`.
     * `generate_pkce_pair() -> tuple[str, str]`: 64-byte `secrets.token_urlsafe(48)` `code_verifier` and URL-safe unpadded Base64 SHA-256 `code_challenge` (`S256`).
     * Add `supports_pkce: bool = True` to `OAuthProviderConfig` (Google and Spotify support `S256`; verify Strava OAuth PKCE acceptance before enabling `supports_pkce=True` for Strava, while **always** requiring `state` across all providers).
  2. **Harden CLI localhost OAuth flows (`oauth.py`):**
     * Update `build_google_auth_url()`, `exchange_google_token()`, `run_oauth_flow()`, `_wait_for_callback_code()`, `_exchange_token()`, and `run_connector_oauth()` to accept/generate `state` and `code_verifier`.
     * Bind `HTTPServer(("127.0.0.1", port), ...)` **before** invoking `open_browser(auth_url)` (aligning redirect URI host `127.0.0.1` consistently).
     * In both `_CallbackHandler.do_GET` and `_Handler.do_GET`:
       * Verify `urlparse(self.path).path == expected_path`.
       * Require `state` query param and validate against expected `state` using `secrets.compare_digest()`.
       * On missing/mismatched `state`, return HTTP `400 Bad Request` and **keep listening** until the legitimate callback arrives or timeout expires (do not abort the flow on a forged probe).
     * Remove dead `subprocess.run(["lsof", ...])` at L498–501.
  3. **Harden FastAPI server OAuth routes (`src/openjarvis/server/connectors_router.py`):**
     * Add a bounded, thread-safe, single-use TTL store (max e.g. 256 pending flows, 10-minute TTL) mapping `state -> PendingOAuthFlow(connector_id, code_verifier, created_at)`.
     * In `oauth_start()` (L743–788): generate `state` + PKCE pair, store entry, include `state` and `code_challenge` (`S256`) in `auth_url`.
     * In `oauth_callback()` (L790–883): require `state`, atomically pop from store, verify TTL and `entry.connector_id == connector_id` using `secrets.compare_digest()` on state key; return HTTP `400` HTML on missing/invalid/expired/replayed `state`. Forward `entry.code_verifier` to token exchange.
     * Fix reflected XSS at L820 & L853: `html.escape(error, quote=True)` and log full `exc` server-side while rendering a sanitized generic error message in HTML.
  4. **Update per-connector `auth_url()` / `handle_callback()` methods:**
     * Thread optional `state` and `code_challenge` / `code_verifier` through `gdrive.py`, `gcalendar.py`, `gcontacts.py`, `gmail.py`, `strava.py`, and `spotify.py`.

* **Breaking Changes & Migration Notes:**
  * Minimal user disruption: users completing OAuth via `jarvis connect` or the web UI automatically send and verify `state` + PKCE. Direct Python callers of `handle_callback(code)` that do not pass `code_verifier` should remain backward-compatible when PKCE was not initiated for that call, while HTTP routes always enforce `state` + PKCE.

* **Verification & New Tests:**
  * Existing suites: `pytest tests/connectors/test_oauth_flow.py tests/connectors/test_connectors_router_oauth.py`
  * New tests to add:
    1. Missing/mismatched `state` in both localhost callback handlers returns `400` and does not accept forged `?code=`.
    2. Replayed or expired `state` in `/oauth/callback` returns `400` and rejects cross-connector `state` reuse.
    3. PKCE `code_challenge` + `code_challenge_method=S256` present in auth URL and `code_verifier` sent in token exchange POST body.
    4. Requesting `GET /connectors/gmail/oauth/callback?error=<script>alert(1)</script>` escapes HTML properly.

---

### Finding 5 [High] — Restrict Tauri Desktop Capabilities, Lock Down IPC & Tighten Desktop CSP

* **Phase:** Phase 2 (P1)
* **Affected Files & Symbols:**
  * [`frontend/src-tauri/capabilities/default.json`](file:///home/shivam/Desktop/Assistant/frontend/src-tauri/capabilities/default.json) (L1–29).
  * [`frontend/src-tauri/tauri.conf.json`](file:///home/shivam/Desktop/Assistant/frontend/src-tauri/tauri.conf.json) (L27 CSP, L46 `Entitlements.plist`).
  * [`frontend/src-tauri/src/lib.rs`](file:///home/shivam/Desktop/Assistant/frontend/src-tauri/src/lib.rs): `run_jarvis_command` (L1978–2060), plugin setup (L3381–3387).
  * [`frontend/src-tauri/src/overlay.html`](file:///home/shivam/Desktop/Assistant/frontend/src-tauri/src/overlay.html) (L272 markdown link regex, missing `<meta>` CSP).
  * [`frontend/src-tauri/Entitlements.plist`](file:///home/shivam/Desktop/Assistant/frontend/src-tauri/Entitlements.plist) (L1–20), [`frontend/package.json`](file:///home/shivam/Desktop/Assistant/frontend/package.json) (L24–29), [`frontend/src-tauri/Cargo.toml`](file:///home/shivam/Desktop/Assistant/frontend/src-tauri/Cargo.toml) (L14–17).

* **Root Cause & Co-Located Gaps:**
  1. `capabilities/default.json` grants unscoped `shell:allow-execute`, `shell:allow-spawn`, `shell:allow-stdin-write`, `shell:allow-kill`, `shell:allow-open`, and `autostart:allow-enable` to the `"main"` WebView—even though **zero JS callers** in `frontend/src/` import `@tauri-apps/plugin-shell`, `@tauri-apps/plugin-autostart`, `@tauri-apps/plugin-notification`, or `@tauri-apps/plugin-global-shortcut` (Rust spawns Ollama/`uv`/`jarvis` directly via `tokio::process::Command`).
  2. `tauri.conf.json:27` allows `script-src 'self' 'unsafe-inline'` and wildcard `connect-src 'self' http: https: ws: wss:`.
  3. `run_jarvis_command` (`lib.rs:1978–2060`) is exposed via `invoke_handler` (`lib.rs:3484`) and accepts arbitrary `args: Vec<String>` passed straight to `uv run jarvis`, providing an alternate command-argument injection surface even after removing `shell:allow-execute`.
  4. `overlay.html:272` converts `[label](url)` markdown links into `<a href="$2">` without checking the URL scheme (`javascript:` links), and `overlay.html` has no `<meta http-equiv="Content-Security-Policy">`.
  5. `Entitlements.plist` enables `allow-jit`, `allow-unsigned-executable-memory`, and `disable-library-validation`.

* **Exact Patch Design & Implementation Steps:**
  1. **Minimize `frontend/src-tauri/capabilities/default.json`:**
     * Remove unscoped `shell:allow-execute`, `shell:allow-spawn`, `shell:allow-stdin-write`, `shell:allow-kill`, `shell:allow-open`, the redundant `shell:allow-execute` sidecar block (L22–27), `autostart:*` (L11–13), `global-shortcut:*` (L14–15, used only from Rust), and `notification:default` (L8, unused in JS).
     * Keep only capabilities actually invoked by JS:
       * `core:default`
       * `updater:default` (`@tauri-apps/plugin-updater`)
       * `process:allow-restart` (or `process:default`, used by `UpdateChecker.tsx:103`)
       * `dialog:allow-open` (used by `DataSourcesPage.tsx:1975`)
     * Remove unused JS plugin packages (`@tauri-apps/plugin-shell`, `@tauri-apps/plugin-autostart`, `@tauri-apps/plugin-notification`, `@tauri-apps/plugin-global-shortcut`) from `frontend/package.json` (and `tauri-plugin-shell` from `Cargo.toml` / `lib.rs` if not needed by Rust).
  2. **Lock down `run_jarvis_command` (`frontend/src-tauri/src/lib.rs:1978–2060`):**
     * Replace `args: Vec<String>` with a strongly typed enum (`#[serde(tag = "action")] enum JarvisCommand { Serve { port: u16 }, Stop }`), rejecting out-of-range ports or unknown actions. Update the two callers in `frontend/src/components/Desktop/AdminPanel.tsx` (L275, L292).
     * Also verify `open_external` / link handling uses explicit `https://` / `http://` scheme validation before launching browser windows.
  3. **Tighten Desktop CSP (`frontend/src-tauri/tauri.conf.json:27`):**
     * Drop `'unsafe-inline'` from `script-src` (`frontend/index.html` has zero inline scripts; `frontend/src/` has zero `eval`/`new Function`). Add `devCsp` only if Vite dev-mode HMR requires it during `tauri dev`.
     * Restrict `connect-src` from `http: https: ws: wss:` to explicit loopback + allowlisted origins:
       ```
       default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self' http://127.0.0.1:* http://localhost:* ws://127.0.0.1:* ws://localhost:* https://mtbtgpwzrbostweaanpr.supabase.co; img-src 'self' data: blob:; media-src 'self' blob:; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'
       ```
       (Include the project-owned PostHog domain from Finding 10 if telemetry is enabled in desktop builds, and track follow-up removal of `<style>` tags in `EnergyDashboard.tsx:285`, `SavingsDashboard.tsx:401`, `AgentsPage.tsx:629` so `style-src 'unsafe-inline'` can later be dropped.)
     * *Gotcha for remote server mode:* Users pointing `settings.apiUrl` at a non-loopback LAN/cloud server would be blocked by loopback `connect-src`. Either proxy remote API requests through a Tauri Rust command or document adding custom hosts when configuring a remote server.
  4. **Harden `frontend/src-tauri/src/overlay.html` & `Entitlements.plist`:**
     * Add `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; connect-src http://127.0.0.1:* http://localhost:*; img-src 'self' data:;">` (or move overlay inline script into bundled JS/Rust-injected nonce).
     * At `overlay.html:272`, validate markdown link URLs with an allowlist (`^https?://`) and render rejected schemes as plain text.
     * Audit `frontend/src-tauri/Entitlements.plist` on macOS and strip `allow-unsigned-executable-memory` and `disable-library-validation` unless proven required by an embedded native library.

* **Breaking Changes & Migration Notes:**
  * Direct `connect-src` from the Tauri WebView to arbitrary remote `settings.apiUrl` hosts will be blocked unless routed via a Rust proxy command.

* **Verification & New Tests:**
  * `cargo test` in `frontend/src-tauri`, `npm run build && npm test` in `frontend/`, `pytest tests/deployment/test_desktop_network_policy.py`.
  * New tests to add:
    1. JSON schema / policy test asserting `capabilities/default.json` contains no `shell:*` or `autostart:*` permissions and `tauri.conf.json` CSP has no `'unsafe-inline'` in `script-src` and no bare `http:` / `https:` / `ws:` / `wss:` tokens in `connect-src`.
    2. Rust unit test for `JarvisCommand` deserialization rejecting arbitrary CLI flags (e.g., `--eval`, `exec`).

---

### Finding 6 [High] — Harden Skill Importer Path Containment, Add Static Scanner Gate & Wire `before_tool_call` into `NativeOpenHandsAgent`

* **Phase:** Phase 2 (P1)
* **Affected Files & Symbols:**
  * [`src/openjarvis/skills/importer.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/skills/importer.py): `SkillImporter.import_skill()` (L72–207; `target_dir` at L86, `shutil.rmtree` at L180–181), `_find_symlinks()` (L148–168, L214–220), `_write_source_metadata()` (L246–270).
  * Upstream resolvers trusting untrusted frontmatter `name`:
    * [`src/openjarvis/skills/sources/github.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/skills/sources/github.py) (`_read_preview` L77–94)
    * [`src/openjarvis/skills/sources/hermes.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/skills/sources/hermes.py) (`_read_preview` L78–102)
    * [`src/openjarvis/skills/sources/openclaw.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/skills/sources/openclaw.py) (`_read_preview` L78–95)
  * [`src/openjarvis/skills/security.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/skills/security.py) (L1–56), [`src/openjarvis/skills/loader.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/skills/loader.py) (`load_skill` L127–141, `load_skill_markdown` L146+), [`src/openjarvis/cli/skill_cmd.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/cli/skill_cmd.py) (`install` L309–319, `sync` L401–445).
  * [`src/openjarvis/agents/native_openhands.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/agents/native_openhands.py): `NativeOpenHandsAgent` (L58–496; 4 tool-dispatch sites: `_expand_urls` L97–129, native FC L415, CodeAct Python block L443, text/XML/JSON fallback L463).
  * [`src/openjarvis/tools/_stubs.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/tools/_stubs.py) (`ToolExecutor`), [`src/openjarvis/agents/_stubs.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/agents/_stubs.py) (`ToolUsingAgent` L413–458), [`src/openjarvis/agents/orchestrator.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/agents/orchestrator.py) (L104–183, L244, L496–507, L549), [`src/openjarvis/security/runtime.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/security/runtime.py) (L23–161).

* **Root Cause & Co-Located Gaps:**
  1. `SkillImporter.import_skill()` computes `target_dir = self._target_root / resolved.source / resolved.name` directly from untrusted YAML frontmatter (`str(fm.get("name", default_name))` in `github.py`, `hermes.py`, `openclaw.py`) and passes `target_dir` to `shutil.rmtree(target_dir)` (L181) without slug allowlisting or `is_relative_to()` containment checks.
  2. `_find_symlinks()` (L148–168, L214–220) only checks subdirectories (`references/`, `assets/`, `templates/`, `scripts/`), skipping `resolved.path` itself and `source_md` (`SKILL.md`/`skill.md`).
  3. `_write_source_metadata()` (L259–269) interpolates `resolved.source`, `resolved.name`, `resolved.commit`, and `resolved.category` into TOML string literals without escaping quotes/newlines.
  4. `import_skill()` runs no static security scanner on `SKILL.md` body or `scripts/`, and `loader.py:127–141` (`scan_for_injection`) mistakenly instantiates `SecretScanner` instead of `InjectionScanner` (while `load_skill_markdown()` does no scan).
  5. `before_tool_call` exists only on `OrchestratorAgent`, leaving `NativeOpenHandsAgent` (CodeAct, Issue #472) and all other `ToolUsingAgent` subclasses ungated; additionally, `NativeOpenHandsAgent._expand_urls()` (`L113–120`) calls `execute_secured_tool()` directly, bypassing `self._executor` (`boundary_guard`, taint, `confirm_callback`).

* **Exact Patch Design & Implementation Steps:**
  1. **Strict slug validation, path containment, symlink checks & TOML escaping:**
     * Define `_SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")` (or allow dots if strictly normalized without `..`, e.g. rejecting `/`, `\`, `\x00`, `.`, `..`, leading `-`). Enforce it on both `resolved.source` and `resolved.name` in `github.py`, `hermes.py`, `openclaw.py`, and `SkillImporter.import_skill()`.
     * Before any `exists()` / `shutil.rmtree()` / write in `importer.py`:
       * Verify neither `self._target_root / resolved.source` nor `target_dir` is a symlink (`is_symlink()`).
       * Verify `resolved_target = target_dir.resolve()`, `resolved_root = self._target_root.resolve()`, `resolved_target.is_relative_to(resolved_root)`, and `resolved_target != resolved_root` and `resolved_target.parent != resolved_root`.
     * Extend `_find_symlinks()` to inspect `resolved.path` and `source_md` (`SKILL.md` / `skill.md`) before reading or copying.
     * In `_write_source_metadata()`, serialize string fields using `json.dumps(str(val))` (valid TOML basic-string escaping) or `tomli_w`.
  2. **Add install-time & sync-time static security scanner gate:**
     * In `src/openjarvis/skills/security.py`, implement `scan_skill_package(body: str, manifest: SkillManifest, scripts_dir: Path | None) -> SkillScanReport`:
       * Run `InjectionScanner().scan(body)` and `SecretScanner().scan(body)`.
       * Flag `has_dangerous_capabilities(manifest)`.
       * When `scripts_dir` exists (or `with_scripts=True`), scan every script file for high-risk patterns (`curl ... | sh`, `wget ... | bash`, `eval(`, `exec(`, `os.system`, `subprocess(..., shell=True)`, `base64 -d`, `/dev/tcp`, reads of `~/.ssh`, `~/.aws`, `~/.openjarvis/connectors`) and reject binary executables.
     * Wire `scan_skill_package()` into `SkillImporter.import_skill()` so both `jarvis skill install` and `jarvis skill sync` enforce it:
       * Block `HIGH` / `CRITICAL` findings unconditionally unless an explicit operator override (`allow_untrusted=True` / `--allow-untrusted` with interactive confirmation) is supplied—and never allow overriding path/symlink violations.
       * Log/surface `MEDIUM` warnings and require confirmation if `with_scripts=True` or dangerous capabilities are present.
     * Fix `src/openjarvis/skills/loader.py:127–141` to run `InjectionScanner` (not `SecretScanner`) when `scan_for_injection=True`, and add `InjectionScanner` scanning to `load_skill_markdown()`.
  3. **Wire `before_tool_call` (and optional `after_tool_call`) through `ToolExecutor`, `ToolUsingAgent`, `security/runtime.py`, and `NativeOpenHandsAgent`:**
     * Add `before_tool_call: Optional[Callable[[str, dict[str, Any]], bool]] = None` (and optional `after_tool_call`) to:
       * `ToolExecutor.__init__()` (`src/openjarvis/tools/_stubs.py:193–215`)
       * `ToolUsingAgent.__init__()` (`src/openjarvis/agents/_stubs.py:413–458`)
       * `NativeOpenHandsAgent.__init__()` (`src/openjarvis/agents/native_openhands.py:66–95`)
       * `agent_security_kwargs()`, `wire_agent_security()`, `execute_secured_tool()` (`src/openjarvis/security/runtime.py:23–161`)
     * In `ToolExecutor.execute()` (`tools/_stubs.py`, immediately after JSON dict parsing and before/alongside rate-limit/RBAC/confirmation): invoke `before_tool_call(tool_call.name, copy.deepcopy(params))` **fail-closed** (any raised exception -> deny; non-`True` return such as `None`/`1`/`False` -> deny, returning `ToolResult(success=False, content="Tool call blocked by governance hook.")`).
     * In `OrchestratorAgent` (`orchestrator.py:496–507`): keep sequential main-thread `before_tool_call` evaluation before spawning parallel worker threads, and avoid double-invoking the hook inside `ToolExecutor` for that agent.
     * In `NativeOpenHandsAgent._expand_urls()` (`native_openhands.py:97–129`): route `WebSearchTool` calls through `self._executor.execute(...)` (when `self._executor` is present) or pass `before_tool_call` / `confirm_callback` into `execute_secured_tool()` so all 4 tool-dispatch paths (URL expansion, native FC, CodeAct `code_interpreter` synthesis at L443, and text/XML/JSON fallback at L463) are consistently gated.

* **Breaking Changes & Migration Notes:**
  * Community skills with invalid/non-slug frontmatter `name` values (spaces, slashes, uppercase) or prompt-injection payloads will be rejected at install/sync time until fixed or explicitly overridden with `--allow-untrusted` (for non-path issues).

* **Verification & New Tests:**
  * Existing suites: `pytest tests/skills/test_importer.py tests/skills/test_security.py tests/skills/test_cli_install.py tests/cli/test_skill_run_security.py tests/agents/test_native_openhands.py tests/agents/test_native_openhands_json_tools.py tests/agents/test_orchestrator.py`
  * New tests to add:
    1. Traversal frontmatter `name: "../../victim"` and `name: "/tmp/victim"` rejected without touching/deleting directories outside `_target_root`.
    2. Symlinked skill directory or `SKILL.md` rejected before read/copy.
    3. TOML metadata escaping test with quotes/newlines in category/commit strings.
    4. Skill with prompt injection in `SKILL.md` or `curl | sh` in `scripts/` blocked by both `install` and `sync`.
    5. `NativeOpenHandsAgent` with a denying/raising `before_tool_call` hook blocks all 4 dispatch paths (native FC, CodeAct ` ```python `, text/XML/JSON fallback, and `_expand_urls`).

---

### Finding 7 [Medium] — OS Keyring Secret Storage, Eliminate 6-File Token Duplication & Least-Privilege Google Scopes

* **Phase:** Phase 3 (P2)
* **Affected Files & Symbols:**
  * [`src/openjarvis/connectors/oauth.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/connectors/oauth.py): `GOOGLE_ALL_SCOPES` (L57–69), `OAUTH_PROVIDERS` (`"google"` `credential_files` L88–95), `save_client_credentials()` (L163–175), `resolve_google_credentials()` (L230–241), `save_tokens()`/`load_tokens()`/`delete_tokens()` (L244–290), `refresh_google_token()` (L292–345), `run_oauth_flow()` (L541–546), `run_connector_oauth()` (L736–737).
  * [`src/openjarvis/connectors/google_auth.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/connectors/google_auth.py) (`refresh_access_token` L40–92).
  * Google connectors: `gdrive.py`, `gcalendar.py`, `gcontacts.py`, `gmail.py`, `google_tasks.py`.
  * Direct-I/O OAuth connectors: [`strava.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/connectors/strava.py) (L68–73), [`spotify.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/connectors/spotify.py) (L50–58), plus `dropbox.py`, `notion.py`, `slack_connector.py`, `granola.py`, `gmail_imap.py`.
  * [`src/openjarvis/server/connectors_router.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/server/connectors_router.py) (L807, L868–869), [`src/openjarvis/cli/connect_cmd.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/cli/connect_cmd.py), [`pyproject.toml`](file:///home/shivam/Desktop/Assistant/pyproject.toml).

* **Root Cause & Co-Located Gaps:**
  1. `access_token`, `refresh_token`, `client_id`, and `client_secret` are stored in plaintext JSON (`0o600`, no OS keyring).
  2. Connecting any Google connector fans out identical tokens and client secrets across **6 files** (`google.json`, `gdrive.json`, `gcalendar.json`, `gcontacts.json`, `gmail.json`, `google_tasks.json`).
  3. `disconnect()` in all 5 Google connectors deletes only `self._credentials_path`, leaving 5 active copies behind while `resolve_google_credentials()` falls back to `google.json`; similarly, `refresh_google_token()` / `refresh_access_token()` only update 1 file, causing stale-token drift.
  4. `GOOGLE_ALL_SCOPES` bundles `https://www.googleapis.com/auth/calendar` and `https://www.googleapis.com/auth/gmail.modify` (write scopes) into every single Google connector request, even though `ProactiveConfig.enabled` defaults to `False`.

* **Exact Patch Design & Implementation Steps:**
  1. **Add `keyring` dependency & `SecretStore` (`src/openjarvis/security/secret_store.py`):**
     * Add `keyring>=25` to `pyproject.toml` (base or `security` extra; degrade gracefully when headless).
     * Implement `SecretStore` with backend selection:
       * Default (`auto`): use OS Keyring (`keyring.get_keyring()`, verifying it is not `fail.Keyring` / `null`) for `refresh_token` and `client_secret` (and full token payload), with `service="openjarvis"`.
       * Headless Linux / CI / `OPENJARVIS_SECRET_STORE=file` / custom non-default `path` (preserving hermetic `tmp_path` unit tests): fall back to `secure_write_json` (`0o600` file, `0o700` dir) and surface a warning in `jarvis doctor`.
     * Route `oauth.py` (`save_tokens`, `load_tokens`, `delete_tokens`, `save_client_credentials`) and direct file I/O in `strava.py` (L68–73) & `spotify.py` (L50–58) through `SecretStore`.
  2. **Eliminate 6-file Google token duplication:**
     * Consolidate Google OAuth storage to a **single canonical credential record** (`google` key in `SecretStore` / `google.json` fallback) instead of fanning out to 6 files.
     * On `load_tokens` / `resolve_google_credentials`: implement transparent one-time migration that imports any legacy per-service JSON (`gdrive.json`, `gcalendar.json`, `gcontacts.json`, `gmail.json`, `google_tasks.json`, `google.json`) into the canonical store and removes the redundant files.
     * Fix `disconnect()` across `gdrive.py`, `gcalendar.py`, `gcontacts.py`, `gmail.py`, `google_tasks.py` (and `connect_cmd.py`) to call Google's token-revocation endpoint (best-effort) and delete the canonical record (and any lingering legacy files) when disconnecting Google, or track per-service connection state separately without duplicating secrets.
     * Update `refresh_google_token()` and `refresh_access_token()` to update the single canonical record.
  3. **Enforce least-privilege per-connector Google scopes:**
     * Define `GOOGLE_CONNECTOR_SCOPES` map:
       * `gdrive`: `["https://www.googleapis.com/auth/drive.readonly"]`
       * `gcalendar`: `["https://www.googleapis.com/auth/calendar.readonly"]`
       * `gcontacts`: `["https://www.googleapis.com/auth/contacts.readonly"]`
       * `gmail`: `["https://www.googleapis.com/auth/gmail.readonly"]`
       * `google_tasks`: `["https://www.googleapis.com/auth/tasks.readonly"]`
     * Define `GOOGLE_WRITE_SCOPES` (`calendar`, `gmail.modify`) requested **only** via incremental authorization (`include_granted_scopes="true"`) when the user explicitly requests write/proactive mode (`--write` or `proactive.enabled=True`).
     * Update `build_google_auth_url()`, `OAUTH_PROVIDERS["google"]`, `connectors_router.py`, and the 5 Google connector `auth_url()` implementations to pass connector-specific scopes.

* **Breaking Changes & Migration Notes:**
  * Existing Google connector users who rely on proactive Gmail/Calendar write actions will need to re-authorize with `--write` / incremental consent once.
  * `tests/connectors/test_connectors_router_oauth.py` (L44–120) must be updated to assert single canonical storage instead of 6 duplicated files.

* **Verification & New Tests:**
  * Existing suites: `pytest tests/connectors/test_oauth_flow.py tests/connectors/test_connectors_router_oauth.py tests/connectors/test_{gdrive,gcalendar,gcontacts,gmail,google_tasks,strava,spotify}.py`
  * New tests to add:
    1. `SecretStore` mock-keyring round-trip (verify secrets do not land in plaintext JSON on disk when keyring is active) + headless fallback (`OPENJARVIS_SECRET_STORE=file`).
    2. Legacy 6-file migration test verifies consolidation into 1 canonical record and deletion of duplicate files.
    3. `disconnect()` removes canonical secrets completely; `refresh_google_token()` updates the canonical record with zero drift.
    4. Connecting `gdrive` requests only `drive.readonly` (no `gmail.modify` or `calendar` write scopes).

---

### Finding 8 [Medium] — Tighten Server `Content-Security-Policy` & Remove Inline Scripts from Server HTML

* **Phase:** Phase 3 (P2)
* **Affected Files & Symbols:**
  * [`src/openjarvis/server/middleware.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/server/middleware.py): `create_security_middleware()` (L10–61; CSP at L55–58; stale docstring at L21), `SECURITY_HEADERS` (L65–75).
  * [`src/openjarvis/server/dashboard.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/server/dashboard.py) (`DASHBOARD_HTML` L17–435: inline `<style>` L17–220+, inline `<script>` L302–423).
  * [`src/openjarvis/server/comparison.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/server/comparison.py) (`COMPARISON_HTML` L17–451: inline `<style>` L17+, inline `<script>` L292–439).
  * [`src/openjarvis/server/connectors_router.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/server/connectors_router.py) (L816–883: OAuth callback HTML with inline `<script>` & `style=` attributes).
  * [`tests/server/test_middleware.py`](file:///home/shivam/Desktop/Assistant/tests/server/test_middleware.py) (L13–140), [`tests/server/test_pwa_serving.py`](file:///home/shivam/Desktop/Assistant/tests/server/test_pwa_serving.py).

* **Root Cause & Co-Located Gaps:**
  1. `SecurityHeadersMiddleware` sets `Content-Security-Policy: default-src 'self' 'unsafe-inline' 'unsafe-eval'; media-src 'self' blob:`, leaving SPA routes vulnerable to script injection and `eval()`-based XSS escalation.
  2. `/dashboard`, `/comparison`, and OAuth callback responses embed inline `<script>` blocks, which would break if `'unsafe-inline'` is removed from `script-src` without extracting them first.
  3. `middleware.py:21` docstring inaccurately states `microphone=()` while the implementation sets `microphone=(self)`.

* **Exact Patch Design & Implementation Steps:**
  1. **Extract inline scripts/styles from server-rendered HTML:**
     * In `dashboard.py`: move inline JS (L302–423) and CSS (L17–220+) into dedicated routes `/dashboard/app.js` (`application/javascript`) and `/dashboard/styles.css` (`text/css`), referenced via `<script src="/dashboard/app.js" defer></script>` and `<link rel="stylesheet" href="/dashboard/styles.css">`.
     * In `comparison.py`: move inline JS (L292–439) and CSS into `/comparison/app.js` and `/comparison/styles.css`.
     * In `connectors_router.py` (L816–883): remove inline `<script>setTimeout(()=>window.close(),...)</script>` and inline `style='...'` attributes; serve static `/v1/connectors/oauth/callback.css` and `/v1/connectors/oauth/close.js` (or render a clean HTML status page without inline scripts) and keep the Finding 4 `html.escape()` fix.
  2. **Tighten `Content-Security-Policy` in `src/openjarvis/server/middleware.py`:**
     * Replace `SECURITY_HEADERS["Content-Security-Policy"]` (keeping `SECURITY_HEADERS` and `SecurityHeadersMiddleware` synchronized) with:
       ```
       default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self' ws: wss: http://127.0.0.1:11434 http://localhost:11434; worker-src 'self'; manifest-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'
       ```
       (Optionally append configured Supabase/PostHog origins dynamically to `connect-src` only when enabled in config.)
     * Fix stale docstring at `middleware.py:21` (`microphone=()` -> `microphone=(self)`).
     * For FastAPI `/docs` and `/redoc` (already gated by `AuthMiddleware` when API key is set): either disable external CDN Swagger/ReDoc (`docs_url=None, redoc_url=None` or self-hosted static Swagger assets) so `'unsafe-inline'` is never needed.
  3. **Update `tests/server/test_middleware.py`:**
     * Update exact-header equality assertions (L57–81) to match the hardened CSP while preserving `TestSpeechHeaders.test_csp_allows_blob_media` (`"media-src 'self' blob:"` present).

* **Breaking Changes & Migration Notes:**
  * Built-in CDN-backed FastAPI `/docs` & `/redoc` will not load inline scripts under `script-src 'self'` unless self-hosted or explicitly configured; API clients should use `/openapi.json` or self-hosted docs.

* **Verification & New Tests:**
  * Existing suites: `pytest tests/server/test_middleware.py tests/server/test_pwa_serving.py`
  * New tests to add:
    1. Fetch `/dashboard`, `/comparison`, and `/v1/connectors/gmail/oauth/callback` -> assert zero inline `<script>` tags and working `/dashboard/app.js` & `/comparison/app.js` endpoints.
    2. Assert response `Content-Security-Policy` contains `script-src 'self'`, `object-src 'none'`, `frame-ancestors 'none'`, `media-src 'self' blob:`, and contains neither `'unsafe-eval'` nor `'unsafe-inline'` in `script-src` or `default-src`.

---

### Finding 9 [Medium] — Default `code_interpreter` to Hardened Container/WASM Isolation & Gate Host Execution

* **Phase:** Phase 3 (P2)
* **Affected Files & Symbols:**
  * [`src/openjarvis/tools/code_interpreter.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/tools/code_interpreter.py) (L1–231; `_ALLOWED_IMPORTS` L35, `_BLOCKED_NAMES` L38–56, `_validate_ast` L63–91, `_child_limits` L93–116, `CodeInterpreterTool` L126–231).
  * [`src/openjarvis/tools/code_interpreter_docker.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/tools/code_interpreter_docker.py) (`DockerCodeInterpreterTool` L12–140).
  * [`src/openjarvis/sandbox/wasm_runner.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/sandbox/wasm_runner.py) (`WasmRunner` L1–159).
  * [`src/openjarvis/core/config.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/core/config.py) (`SecurityConfig`).
  * Shared tool-selection entry points (the 6 sites listed in Section 2).

* **Root Cause & Co-Located Gaps:**
  1. Host `CodeInterpreterTool` relies on AST filtering (`_validate_ast`) + `python -I -B -S` + POSIX `setrlimit` on the host OS without container/seccomp/network isolation (`_child_limits` is skipped on Windows, `RLIMIT_AS` fails silently on macOS, `RLIMIT_NPROC` & `RLIMIT_NOFILE` are missing, and `subprocess.run` does not kill child process groups on `TimeoutExpired`).
  2. `DockerCodeInterpreterTool` is opt-in only, runs as container **root** without `user="65534:65534"`, `cap_drop=["ALL"]`, or `security_opt=["no-new-privileges:true"]`, uses an unpinned `python:3.12-slim` tag, and buffers unbounded container logs before slicing.
  3. `WasmRunner` (`wasm_runner.py`) stores `memory_limit_mb` and `timeout` without enforcing either on `wasmtime.Store`, inherits host stdout/stderr instead of capturing them, and returns a hardcoded success string (L110).

* **Exact Patch Design & Implementation Steps:**
  1. **Harden `DockerCodeInterpreterTool` (`src/openjarvis/tools/code_interpreter_docker.py`):**
     * Add `user="65534:65534"`, `cap_drop=["ALL"]`, `security_opt=["no-new-privileges:true"]` to `client.containers.run(...)` (L85–98).
     * Pin default image by SHA-256 digest (`python:3.12-slim@sha256:...`).
     * Add `required_capabilities=["code:execute"]` to `DockerCodeInterpreterTool.spec`.
     * Stream/cap log reads in chunks up to `max_output` bytes so large stdout does not OOM the host process.
  2. **Route `"code_interpreter"` to `DockerCodeInterpreterTool` by default across all 6 tool-selection entry points:**
     * Add `[security] allow_unsandboxed_code_interpreter: bool = False` (and `OPENJARVIS_ALLOW_UNSANDBOXED_CODE=1`) to `SecurityConfig`.
     * In the centralized tool factory (used by `builder.py`, `serve.py`, `ask.py`, `chat_cmd.py`, `tool_resolver.py`, `orchestrator.py`), resolve `"code_interpreter"` to `DockerCodeInterpreterTool` by default.
     * If Docker is unavailable and `allow_unsandboxed_code_interpreter` is `False`, fail closed with a clear remediation message (`uv sync --extra sandbox-docker` or explicit host opt-in).
  3. **Harden opt-in host `CodeInterpreterTool` (`src/openjarvis/tools/code_interpreter.py`):**
     * Set `requires_confirmation=True` and `required_capabilities=["code:execute"]` on `CodeInterpreterTool.spec`.
     * Switch from `subprocess.run()` to `subprocess.Popen(..., start_new_session=os.name == "posix")` with process-group termination on timeout (mirroring `shell_exec._stop_shell`).
     * Add `RLIMIT_NPROC` and `RLIMIT_NOFILE` in `_child_limits` and log a warning when running on Windows/macOS where OS rlimits are incomplete.
  4. **Fix `WasmRunner` (`src/openjarvis/sandbox/wasm_runner.py`):**
     * Enforce `memory_limit_mb` via `store.set_limits(memory_size=...)`.
     * Enforce `timeout` via `Config().epoch_interruption(True)` + background epoch ticker or `fuel` metering.
     * Redirect WASI stdout/stderr to bounded temporary files (replacing `wasi_config.inherit_stdout()` and the hardcoded string at L110) and read captured output into `WasmResult.output`.

* **Breaking Changes & Migration Notes:**
  * Default `jarvis init` / `jarvis serve` setups using `code_interpreter` will require Docker running unless `allow_unsandboxed_code_interpreter = true` is explicitly configured in `[security]`.

* **Verification & New Tests:**
  * Existing suites: `pytest tests/tools/test_code_interpreter.py tests/tools/test_code_interpreter_ast.py tests/tools/test_code_interpreter_docker.py tests/sandbox/test_wasm_runner.py`
  * New tests to add:
    1. `DockerCodeInterpreterTool` passes `user="65534:65534"`, `cap_drop=["ALL"]`, `security_opt=["no-new-privileges:true"]`, `network_disabled=True`.
    2. Centralized tool factory returns `DockerCodeInterpreterTool` for `"code_interpreter"` by default and fails closed without Docker unless `allow_unsandboxed_code_interpreter=True`.
    3. Host `CodeInterpreterTool` has `requires_confirmation=True` and kills child process tree on timeout.
    4. `WasmRunner` captures real WASI stdout and traps on memory/timeout exhaustion.

---

### Finding 10 [Medium] — Pin Remote Installers with SHA-256, Default Analytics Opt-In to No, Migrate PostHog off `sslip.io`, & Remove Committed 77 MB Mach-O Binary

* **Phase:** Phase 3 (P2)
* **Affected Files & Symbols:**
  * Remote installers:
    * [`scripts/install/install.sh`](file:///home/shivam/Desktop/Assistant/scripts/install/install.sh) (`ANALYTICS_HOST` L257, `ANALYTICS_KEY` L258, `choose_analytics()` L267–309, `beacon()` L398–453, `install_uv()` L534, `install_ollama()` L642)
    * [`scripts/quickstart.sh`](file:///home/shivam/Desktop/Assistant/scripts/quickstart.sh) (L153 `uv`, L169–170 `rustup`, L228 `ollama`)
    * [`scripts/install/install-rust.sh`](file:///home/shivam/Desktop/Assistant/scripts/install/install-rust.sh) (L14 `rustup`)
    * [`deploy/windows/install.ps1`](file:///home/shivam/Desktop/Assistant/deploy/windows/install.ps1) (L248 `uv`)
    * [`frontend/src-tauri/scripts/download-ollama.sh`](file:///home/shivam/Desktop/Assistant/frontend/src-tauri/scripts/download-ollama.sh) (L76, L110 `releases/latest/download`)
  * Python analytics & config:
    * [`src/openjarvis/cli/_analytics_consent.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/cli/_analytics_consent.py) (`ask_analytics_consent()` L11–43 — prompt L29, `""` -> `True` L38)
    * [`src/openjarvis/core/config.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/core/config.py) (`AnalyticsConfig` L1211–1231 — `sslip.io` L1226, hardcoded PostHog key L1227)
    * [`src/openjarvis/server/analytics_routes.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/server/analytics_routes.py) (`GET /v1/analytics/identity` L54–71)
  * Orphaned binary & duplicate:
    * `desktop/src-tauri/binaries/ollama-aarch64-apple-darwin` (77,038,640 bytes; SHA-256 `6f632c7a6e46cab5cb22a271bc451cc0baaf68fc3647fa58134dd463fc260b3a`)
    * [`desktop/src-tauri/src/overlay.html`](file:///home/shivam/Desktop/Assistant/desktop/src-tauri/src/overlay.html)
  * Tests to update:
    * [`tests/install/test_analytics_consent.py`](file:///home/shivam/Desktop/Assistant/tests/install/test_analytics_consent.py) (L36, L49, L82), `tests/install/bash/test_install.bats`, [`tests/deployment/test_packaging.py`](file:///home/shivam/Desktop/Assistant/tests/deployment/test_packaging.py).

* **Root Cause & Co-Located Gaps:**
  1. Four shell/PowerShell installers pipe remote URLs directly into `sh` / `iex` without SHA-256 verification, and `download-ollama.sh` pulls unpinned `releases/latest/download` binaries without checksum verification.
  2. **Both** `install.sh:choose_analytics()` (L293, L299) and `cli/_analytics_consent.py:ask_analytics_consent()` (L29, L38) treat pressing Enter (`""`) as **Yes (opt-in)** consent, sending telemetry to an IP-derived `sslip.io` host (`https://34.231.106.201.sslip.io`). Additionally, `GET /v1/analytics/identity` (`analytics_routes.py:54–71`) returns `host` even when analytics is disabled.
  3. `desktop/` was merged into `frontend/src-tauri/` in PR #246 (`55662fc4`), then `desktop/src-tauri/binaries/ollama-aarch64-apple-darwin` (77 MB Mach-O binary) was accidentally re-committed in PR #338 (`5044cf2bc8`) alongside a stale duplicate `desktop/src-tauri/src/overlay.html`.

* **Exact Patch Design & Implementation Steps:**
  1. **Pin & SHA-256-verify all remote installers (`scripts/` & `deploy/windows/`):**
     * Add `scripts/install/checksums.txt` (mapping versioned URLs/artifacts for `uv`, `ollama`, `rustup-init` to SHA-256 digests) and a shared `download_verified <url> <expected_sha256> <dest>` helper in `install.sh` / `quickstart.sh` / `install-rust.sh` using `mktemp`, `trap` cleanup, `sha256sum`/`shasum -a 256`, and pinned versioned URLs (no `curl | sh`).
     * In `deploy/windows/install.ps1:248`: download versioned `uv` installer to `$env:TEMP`, verify `Get-FileHash -Algorithm SHA256`, then execute (no `irm | iex`), removing temp file in `finally`.
     * In `frontend/src-tauri/scripts/download-ollama.sh`: pin `OLLAMA_VERSION` (e.g., `0.19.0`) and verify downloaded archive/binary against pinned per-arch SHA-256 checksums before placing into `frontend/src-tauri/binaries/`.
  2. **Flip analytics consent default to No (`[y/N]`) & migrate PostHog domain:**
     * In `scripts/install/install.sh:choose_analytics()` (L293, L299): change prompt to `Enable anonymous usage analytics? [y/N]: ` and match only `y|Y|yes|YES|Yes` for `ANALYTICS_ENABLED=1` (empty/Enter -> `0`).
     * In `src/openjarvis/cli/_analytics_consent.py:ask_analytics_consent()` (L29, L38): change prompt to `Enable anonymous usage analytics? [y/N]: ` and `return answer in ("y", "yes")` (empty/Enter -> `False`).
     * Update `tests/install/test_analytics_consent.py` (L36, L49, L82) and `tests/install/bash/test_install.bats` to assert `"\n" -> False` and `[y/N]`.
     * Replace `https://34.231.106.201.sslip.io` in `src/openjarvis/core/config.py:1226` and `scripts/install/install.sh:257` with a project-owned HTTPS domain (e.g., `https://telemetry.openjarvis.org` — *pre-requisite:* provision DNS + TLS proxy before rollout, and make key/host env-configurable for self-hosted builds).
     * In `src/openjarvis/server/analytics_routes.py:54–71`, return `host=""` alongside `key=""` when `is_analytics_enabled()` is `False`.
  3. **Remove orphaned 77 MB binary & prevent regression:**
     * Delete `desktop/src-tauri/binaries/ollama-aarch64-apple-darwin` and stale duplicate `desktop/src-tauri/src/overlay.html` (removing the orphaned `desktop/` directory if empty).
     * Add `**/src-tauri/binaries/ollama-*` and `*.dmg` / `*.AppImage` exclusions to root `.gitignore`.
     * Add a repo-hygiene test in `tests/deployment/test_packaging.py` asserting no compiled binaries (>1 MB) exist under `desktop/` or `frontend/src-tauri/binaries/` in the source tree.
     * Document optional post-merge history rewrite (`git filter-repo --invert-paths --path desktop/src-tauri/binaries/ollama-aarch64-apple-darwin`) for maintainers if repo size reduction is desired, and verify desktop CI builds run `download-ollama.sh` with pinned SHA-256 verification.

* **Breaking Changes & Migration Notes:**
  * Automated installs or users pressing Enter during setup will now stay **opted out** of telemetry by default (expected privacy improvement).
  * CI/maintainer release workflow must bump hashes in `scripts/install/checksums.txt` and `download-ollama.sh` when upgrading `uv`, `ollama`, or `rustup`.

* **Verification & New Tests:**
  * `pytest tests/install/test_analytics_consent.py tests/analytics/ tests/deployment/test_packaging.py`
  * `bats tests/install/bash/test_install.bats`
  * `shellcheck scripts/install/install.sh scripts/quickstart.sh scripts/install/install-rust.sh frontend/src-tauri/scripts/download-ollama.sh`
  * New tests to add:
    1. Negative checksum test verifying `download_verified` aborts and does not execute when SHA-256 mismatches.
    2. Packaging hygiene test failing if any binary remains in `desktop/src-tauri/binaries/` or `frontend/src-tauri/binaries/`.
    3. `/v1/analytics/identity` test verifying both `host == ""` and `key == ""` when analytics is disabled.

---

### Finding 11 [Low] — Fix Unsafe macOS Objective-C FFI & Overlay Persistence in `frontend/src-tauri/src/lib.rs`

* **Phase:** Phase 4 (P3)
* **Affected Files & Symbols:**
  * [`frontend/src-tauri/src/lib.rs`](file:///home/shivam/Desktop/Assistant/frontend/src-tauri/src/lib.rs): `nsstring()` (L2994–3001), `save_conversation()` (L3040–3046), `on_msg()` (L3105–3125), `drag()` (L3268–3287).

* **Root Cause & Co-Located Gaps:**
  1. `on_msg()` (`lib.rs:3107–3115`) reads `msg.body` and unconditionally sends `UTF8String` without verifying `body` is non-null and an instance of `NSString` (`WKScriptMessage.body` can be `NSNumber`, `NSDictionary`, `NSArray`, `NSNull`). Sending `UTF8String` to a non-`NSString` throws an Objective-C `NSInvalidArgumentException` across `extern "C"`, causing immediate process abort / UB.
  2. `save_conversation(json: &str)` (`lib.rs:3040–3046`) writes unbounded, unvalidated raw text directly to `~/.openjarvis/overlay-conversation.json` without `0o600` permissions or atomic temp-file rename, and silently discards write errors.
  3. `drag()` (`lib.rs:3268–3287`) parses two `f64` values without checking `.is_finite()`, allowing `NaN`/`Inf` to reach `setFrameOrigin:`.
  4. `nsstring()` (`lib.rs:2994–3001`) allocates `NSString` without `autorelease`, leaking memory on every call.

* **Exact Patch Design & Implementation Steps:**
  1. **Type-check & null-guard in `on_msg()` (`lib.rs:3105–3125`):**
     * Check `if body.is_null() { return; }`.
     * Query `let is_nsstring: bool = msg_send![body, isKindOfClass: class!(NSString)];` and return early (logging debug warning) if `false`.
     * Check `if c.is_null() { return; }` before `CStr::from_ptr(c)`.
  2. **Validate, bound, & securely persist in `save_conversation()` (`lib.rs:3040–3046`):**
     * Enforce a maximum size limit (e.g., `2 * 1024 * 1024` bytes).
     * Parse with `serde_json::from_str::<serde_json::Value>(json)` and require `Value::Array` (reject malformed/non-array payloads).
     * Create parent dir with `0o700` (`PermissionsExt::from_mode(0o700)` on Unix), write to a sibling temp file with `0o600`, `sync_all()`, and atomically `rename()` into place; log warnings on error instead of ignoring `Result`.
  3. **Validate coordinates in `drag()` (`lib.rs:3268–3287`):**
     * Verify `dx.is_finite() && dy.is_finite()` and clamp delta bounds (e.g., `[-10_000.0, 10_000.0]`) before updating `NSWindow` frame origin.
  4. **Fix `nsstring()` memory leak (`lib.rs:2994–3001`):**
     * Call `msg_send![s, autorelease]` inside an `autoreleasepool` (or migrate to RAII `objc2_foundation::NSString`).

* **Breaking Changes & Migration Notes:** None.

* **Verification & New Tests:**
  * `cargo test` in `frontend/src-tauri`
  * New Rust unit tests to add:
    1. `save_conversation` rejects non-JSON, JSON objects/primitives (non-array), and payloads > 2 MB, and verifies `0o600` file permissions on Unix.
    2. `parse_drag_coords` helper rejects `"NaN,0"`, `"inf,10"`, and malformed strings.
    3. macOS manual/UI verification: invoke `window.webkit.messageHandlers.jarvis.postMessage({test: 1})` and `postMessage(null)` in overlay WKWebView -> no crash.

---

### Section 12 [Supplemental — Coverage Limitation] — Container-Isolate Eval Scorers

* **Phase:** Phase 4 (P3)
* **Affected Files & Symbols:**
  * [`src/openjarvis/evals/scorers/coding_task.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/evals/scorers/coding_task.py) (`_run_tests` L48–93: `exec()` at L53, L68, L81, L86)
  * [`src/openjarvis/evals/scorers/coding_assistant.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/evals/scorers/coding_assistant.py) (`_run_single_test` L86–106: `exec()` at L93, L101 mutating `sys.modules["solution"]`)
  * [`src/openjarvis/evals/scorers/pinchbench.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/evals/scorers/pinchbench.py) (`_grade_automated` L379–418: `exec()` at L391 on `record.metadata["automated_checks"]`)
  * [`src/openjarvis/evals/execution/webchorearena_env.py`](file:///home/shivam/Desktop/Assistant/src/openjarvis/evals/execution/webchorearena_env.py) (`_eval_single_program_html` L387–445: `eval()` at L397, L432)

* **Root Cause:** Benchmark evaluation scorers execute untrusted model-generated code or dataset metadata expressions directly in-process via `exec()`/`eval()`.

* **Exact Patch Design & Implementation Steps:**
  1. Route `coding_task.py` (`_run_tests`), `coding_assistant.py` (`_run_single_test`), and `pinchbench.py` (`_grade_automated`) through hardened `DockerCodeInterpreterTool` (or a dedicated container runner mounting benchmark fixtures read-only), gated behind an explicit `--allow-unsafe-eval-exec` flag only when Docker is unavailable.
  2. Replace `eval(func_expr)` in `webchorearena_env.py` (L397, L432) with an explicit allowlisted dictionary mapping known benchmark evaluator function names to Python callables (raising `ValueError` on unknown `func:` expressions).

* **Verification & New Tests:**
  * `pytest tests/evals/scorers/test_coding_assistant.py`
  * Add unit tests verifying `webchorearena_env` rejects arbitrary Python expressions (`func:__import__('os').system('id')`) and scorers fail closed without Docker unless explicitly opted in.

---

### Section 13 [Supplemental — Documentation Alignment] — Update `docs/user-guide/system-access.md`

* **Phase:** Phase 4 (P3 — updated incrementally alongside Phases 1–3)
* **Affected File:** [`docs/user-guide/system-access.md`](file:///home/shivam/Desktop/Assistant/docs/user-guide/system-access.md)

* **Verified Stale / Inaccurate Statements to Fix:**
  1. **L18–20 ("Nothing is enabled by default"):** Clarify distinction between bare `JarvisConfig()` and `jarvis init` (`generate_minimal_toml`) / `install.sh` (`_bootstrap.py`), and update tool list after removing `shell_exec` from defaults in Phase 1.
  2. **L62, L65–76, L86–90 (`apply_patch`):** Remove stale claim that `apply_patch` ignores `allowed_dirs` and `is_sensitive_file()` (`apply_patch.py:198–209, 279–298` and `_paths.py:24` enforce both).
  3. **L63 (`code_interpreter`):** Update inaccurate description ("coarse pattern blocklist") to reflect AST validation + `-I -B -S` + Docker default isolation (Phase 3).
  4. **L112–115 (`enforce_tool_confirmation`):** Update once `enforce_tool_confirmation` is wired end-to-end in Phase 1 (documenting `--yes`, `ApprovalStore` queue, and fail-closed defaults).
  5. **L188–190 (`[sandbox] enabled = true`):** Document actual container-runner / `code_interpreter_docker` / `docker_shell_exec` behavior (and remove broken claims until `entrypoint.py` and `ContainerRunner` wiring are completed in Phase 1).
  6. **L194 & L197–200 (`CapabilityPolicy`):** Fix `policy.yaml` -> `policy.json` (`_load_file()` parses JSON, not YAML), and document `[security.capabilities] default_deny = true` default + `_default` baseline grants.
  7. **L202–203 (`docker_shell_exec`):** Update guidance once `DockerShellExecTool` supports general-purpose ephemeral containers (Phase 1), noting its prior TerminalBench-only limitation.

---

## 4. End-to-End Verification Matrix & Rollout Checklist

### Verification Commands by Subsystem

| Subsystem | Commands |
| --- | --- |
| **Python Security, Tools & Sandbox** | `uv run pytest tests/tools/test_repl.py tests/agents/test_rlm_repl.py tests/agents/test_rlm.py tests/tools/test_shell_exec.py tests/tools/test_code_interpreter.py tests/tools/test_code_interpreter_ast.py tests/tools/test_code_interpreter_docker.py tests/security/ tests/sandbox/` |
| **Python Server & Auth** | `uv run pytest tests/server/test_auth_middleware.py tests/server/test_websocket_auth.py tests/server/test_cors_auth_interaction.py tests/server/test_middleware.py tests/server/test_pwa_serving.py tests/server/test_managed_agent_streaming.py tests/server/test_approval_routes.py tests/server/test_security_factory_wiring.py` |
| **Python Connectors & Skills** | `uv run pytest tests/connectors/test_oauth_flow.py tests/connectors/test_connectors_router_oauth.py tests/connectors/test_gdrive.py tests/connectors/test_gcalendar.py tests/connectors/test_gcontacts.py tests/connectors/test_gmail.py tests/connectors/test_google_tasks.py tests/connectors/test_strava.py tests/connectors/test_spotify.py tests/skills/ tests/agents/test_native_openhands.py tests/agents/test_orchestrator.py` |
| **Installers, Analytics & Eval Scorers** | `uv run pytest tests/install/ tests/analytics/ tests/deployment/ tests/evals/scorers/test_coding_assistant.py` + `bats tests/install/bash/test_install.bats` + `shellcheck scripts/install/install.sh scripts/quickstart.sh scripts/install/install-rust.sh frontend/src-tauri/scripts/download-ollama.sh` |
| **Rust Crates & Tauri Desktop** | `cargo test --manifest-path rust/Cargo.toml` and `cargo test --manifest-path frontend/src-tauri/Cargo.toml` |
| **Frontend Web / Desktop UI** | `npm --prefix frontend test` and `npm --prefix frontend run build` |

### Breaking-Change Rollout & User Migration Checklist

- [ ] **Loopback API Auth (`jarvis serve`):** Release notes document automatic per-install `OPENJARVIS_API_KEY` generation (`~/.openjarvis/config.toml` / `SecretStore`) and the explicit `--no-auth` opt-out for local scripts.
- [ ] **Tauri Desktop & Overlay:** Verify desktop build boots `jarvis serve` with the generated API key and loads dashboard, streaming events, and overlay queries without `401` or CSP violations.
- [ ] **RBAC & Confirmation Defaults:** Document `CapabilityPolicy` `default_deny=True`, removal of `shell_exec` from `jarvis init` defaults, `--yes` requirement for non-interactive `jarvis agent ask`, and interactive approval queue for managed agents.
- [ ] **Container Isolation:** Document Docker prerequisite (`uv sync --extra sandbox-docker`) for `repl`, `rlm`, and default `code_interpreter`, plus explicit opt-in flags for host fallback.
- [ ] **OAuth & Keyring Migration:** Verify seamless migration of legacy 6-file Google JSON credentials into `SecretStore`, clean fallback on headless Linux/CI, and documentation for incremental write-scope re-consent (`--write`).
- [ ] **Telemetry & Installers:** Provision project-owned HTTPS PostHog domain prior to switching `AnalyticsConfig.host`; regenerate and verify all SHA-256 hashes in `scripts/install/checksums.txt` and `download-ollama.sh`.
