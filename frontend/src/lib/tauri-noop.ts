// Browser-only build shim: Tauri desktop runtime is intentionally removed.
export async function invoke<T = unknown>(_cmd: string, _args?: Record<string, unknown>): Promise<T> {
  throw new Error('Tauri runtime is disabled in browser-only build');
}
export async function check(): Promise<null> { return null; }
export async function relaunch(): Promise<void> {}
export async function open(_options?: unknown): Promise<null> { return null; }
export async function listen(_event: string, _handler: unknown): Promise<() => void> { return () => {}; }
