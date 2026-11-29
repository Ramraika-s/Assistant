declare module '@tauri-apps/*' {
  export function invoke<T = unknown>(
    cmd: string,
    args?: Record<string, unknown>,
  ): Promise<T>;
  export function check(): Promise<{ version: string; downloadAndInstall: () => Promise<void> } | null>;
  export function relaunch(): Promise<void>;
  export function open(options?: unknown): Promise<null>;
  export function listen(event: string, handler: unknown): Promise<() => void>;
}
