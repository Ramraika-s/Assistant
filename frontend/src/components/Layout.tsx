import { useEffect, useState } from 'react';
import { Outlet, useNavigate } from 'react-router';
import { ApprovalBell } from './ApprovalBell';
import { Sidebar } from './Sidebar/Sidebar';
import { SystemPulse } from './SystemPulse';
import { useAppStore } from '../lib/store';
import { checkHealth, authHeaders, getBase, setApiKey } from '../lib/api';

export function Layout() {
  const sidebarOpen = useAppStore((s) => s.sidebarOpen);
  const [apiReachable, setApiReachable] = useState<boolean | null>(null);
  const [authRequired, setAuthRequired] = useState(false);
  const [keyDraft, setKeyDraft] = useState('');

  const checkAuth = () => {
    fetch(`${getBase()}/v1/assistant/models`, { headers: authHeaders() })
      .then((res) => setAuthRequired(res.status === 401))
      .catch(() => {});
  };

  useEffect(() => {
    const check = () =>
      checkHealth().then((ok) => {
        setApiReachable(ok);
        if (ok) checkAuth();
      });
    check();
    const interval = setInterval(check, 30000);
    const onFocus = () => check();
    window.addEventListener('focus', onFocus);
    window.addEventListener('openjarvis-auth-updated', checkAuth);
    return () => {
      clearInterval(interval);
      window.removeEventListener('focus', onFocus);
      window.removeEventListener('openjarvis-auth-updated', checkAuth);
    };
  }, []);

  const navigate = useNavigate();

  return (
    <div className="flex flex-col h-full w-full overflow-hidden relative" style={{ paddingTop: '3px' }}>
      <div className="hud-backdrop" aria-hidden="true" />
      <SystemPulse apiReachable={apiReachable} />
      <ApprovalBell />

      {/* Health check banner */}
      {apiReachable === false && (
        <div
          className="flex items-center gap-3 px-4 py-2 text-sm shrink-0"
          style={{
            background: 'color-mix(in srgb, var(--color-error) 8%, transparent)',
            borderBottom: '1px solid color-mix(in srgb, var(--color-error) 15%, transparent)',
            color: 'var(--color-text)',
          }}
        >
          <span
            className="w-1.5 h-1.5 rounded-full shrink-0"
            style={{ background: 'var(--color-error)' }}
          />
          <span>Cannot reach OpenJarvis backend</span>
          <button
            onClick={() => navigate('/settings')}
            className="text-sm underline cursor-pointer ml-auto shrink-0"
            style={{ color: 'var(--color-accent)' }}
          >
            Change URL
          </button>
        </div>
      )}

      {/* API key auth banner (when server requires OPENJARVIS_API_KEY) */}
      {apiReachable && authRequired && (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (!keyDraft.trim()) return;
            setApiKey(keyDraft);
            setKeyDraft('');
          }}
          className="flex items-center gap-2 px-4 py-2 text-xs shrink-0"
          style={{
            background: 'color-mix(in srgb, var(--color-accent) 10%, transparent)',
            borderBottom: '1px solid var(--color-border)',
            color: 'var(--color-text)',
          }}
        >
          <span>Server requires <code className="font-mono">OPENJARVIS_API_KEY</code> from <code className="font-mono">.env</code>:</span>
          <input
            type="password"
            value={keyDraft}
            onChange={(e) => setKeyDraft(e.target.value)}
            placeholder="oj_sk_..."
            className="px-2 py-1 rounded text-xs font-mono outline-none min-w-[220px]"
            style={{
              background: 'var(--color-input-bg)',
              border: '1px solid var(--color-input-border)',
              color: 'var(--color-text)',
            }}
          />
          <button
            type="submit"
            className="px-2.5 py-1 rounded text-xs font-medium cursor-pointer"
            style={{ background: 'var(--color-accent)', color: 'var(--color-on-accent)' }}
          >
            Connect
          </button>
        </form>
      )}

      <div className="flex flex-1 min-h-0 relative z-10">
        <Sidebar />
        {sidebarOpen && (
          <div
            className="fixed inset-0 z-20 bg-black/40 md:hidden"
            onClick={() => useAppStore.getState().setSidebarOpen(false)}
          />
        )}
        <main className="flex-1 flex flex-col min-w-0 h-full relative overflow-hidden" style={{ background: 'transparent' }}>
          <div className="flex-1 flex flex-col min-w-0 min-h-0 relative z-[2]">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}
