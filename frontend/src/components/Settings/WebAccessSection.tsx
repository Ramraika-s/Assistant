import { useState, useEffect, useCallback } from 'react';
import { Globe, WifiOff, Trash2, Plus, X, Shield, Loader2, Check } from 'lucide-react';
import {
  fetchWebSettings,
  patchWebSettings,
  fetchWebStatus,
  clearWebCache,
  type WebSettingsResponse,
  type WebStatusResponse,
} from '../../lib/api';

export function StatusPill({ status }: { status: WebStatusResponse | null }) {
  if (!status) {
    return (
      <span
        className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-medium"
        style={{
          background: 'var(--color-bg-tertiary)',
          color: 'var(--color-text-tertiary)',
        }}
      >
        <Loader2 size={10} className="animate-spin" />
        Checking…
      </span>
    );
  }

  const palette: Record<
    WebStatusResponse['state'],
    { bg: string; border: string; dot: string; text: string }
  > = {
    searxng_active: {
      bg: 'rgba(16, 185, 129, 0.12)',
      border: 'rgba(16, 185, 129, 0.35)',
      dot: '#10b981',
      text: '#10b981',
    },
    ddgs_fallback: {
      bg: 'rgba(245, 158, 11, 0.12)',
      border: 'rgba(245, 158, 11, 0.35)',
      dot: '#f59e0b',
      text: '#f59e0b',
    },
    unavailable: {
      bg: 'rgba(239, 68, 68, 0.12)',
      border: 'rgba(239, 68, 68, 0.35)',
      dot: '#ef4444',
      text: '#ef4444',
    },
    offline: {
      bg: 'var(--color-bg-tertiary)',
      border: 'var(--color-border)',
      dot: 'var(--color-text-tertiary)',
      text: 'var(--color-text-secondary)',
    },
  };

  const style = palette[status.state] ?? palette.offline;

  return (
    <span
      data-testid="web-status-pill"
      title={status.reason || status.label}
      className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-medium"
      style={{
        background: style.bg,
        border: `1px solid ${style.border}`,
        color: style.text,
      }}
    >
      <span
        style={{
          width: 6,
          height: 6,
          borderRadius: '50%',
          background: style.dot,
          display: 'inline-block',
        }}
      />
      <span>{status.label}</span>
    </span>
  );
}

export function WebAccessSection() {
  const [data, setData] = useState<WebSettingsResponse | null>(null);
  const [status, setStatus] = useState<WebStatusResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [toast, setToast] = useState('');

  const [domainInput, setDomainInput] = useState('');
  const [proxyInput, setProxyInput] = useState('');

  const showToast = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(''), 2500);
  };

  const refresh = useCallback(async () => {
    try {
      const [settingsRes, statusRes] = await Promise.all([
        fetchWebSettings(),
        fetchWebStatus(),
      ]);
      setData(settingsRes);
      setStatus(statusRes);
      setProxyInput(settingsRes.proxy_url ?? '');
      setError('');
    } catch (e: any) {
      setError(e?.message || 'Failed to load web settings');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const applyPatch = async (patch: Parameters<typeof patchWebSettings>[0], toastMsg?: string) => {
    setSaving(true);
    setError('');
    try {
      const updated = await patchWebSettings(patch);
      setData(updated);
      setProxyInput(updated.proxy_url ?? '');
      const nextStatus = await fetchWebStatus();
      setStatus(nextStatus);
      if (toastMsg) showToast(toastMsg);
    } catch (e: any) {
      setError(e?.message || 'Failed to update web settings');
    } finally {
      setSaving(false);
    }
  };

  const handleAddDomain = () => {
    const raw = domainInput.trim();
    if (!raw || !data) return;
    const parts = raw
      .split(/[,\s]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (parts.length === 0) return;
    setDomainInput('');
    void applyPatch(
      { blocked_domains: [...data.blocked_domains, ...parts] },
      'Blocked domains updated',
    );
  };

  const handleRemoveDomain = (domain: string) => {
    if (!data) return;
    void applyPatch(
      { blocked_domains: data.blocked_domains.filter((d) => d !== domain) },
      `Removed ${domain}`,
    );
  };

  const handleSaveProxy = () => {
    const trimmed = proxyInput.trim();
    if (!trimmed) {
      void applyPatch({ clear_proxy: true }, 'Proxy cleared');
    } else {
      void applyPatch({ proxy_url: trimmed }, 'Proxy saved');
    }
  };

  const handleClearCache = async () => {
    setSaving(true);
    setError('');
    try {
      const res = await clearWebCache();
      setData((prev) => (prev ? { ...prev, cache_stats: res.cache_stats } : prev));
      showToast(`Cleared ${res.cleared_total} cached item${res.cleared_total === 1 ? '' : 's'}`);
    } catch (e: any) {
      setError(e?.message || 'Failed to clear web cache');
    } finally {
      setSaving(false);
    }
  };

  const globalOnline = data?.online_enabled ?? true;
  const cacheCount = data?.cache_stats?.total_entries ?? 0;

  return (
    <div
      className="rounded-xl p-5"
      style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)' }}
    >
      <div className="flex items-center justify-between gap-3 mb-4">
        <div className="flex items-center gap-2">
          {globalOnline ? (
            <Globe size={15} style={{ color: 'var(--color-accent)' }} />
          ) : (
            <WifiOff size={15} style={{ color: 'var(--color-text-tertiary)' }} />
          )}
          <h3 className="text-sm font-semibold" style={{ color: 'var(--color-text)' }}>
            Web &amp; Internet Access
          </h3>
        </div>
        <div className="flex items-center gap-2">
          {toast && (
            <span
              className="inline-flex items-center gap-1 text-[11px]"
              style={{ color: 'var(--color-success)' }}
            >
              <Check size={11} />
              {toast}
            </span>
          )}
          <StatusPill status={status} />
        </div>
      </div>

      {loading && !data ? (
        <div className="text-xs py-3" style={{ color: 'var(--color-text-tertiary)' }}>
          Loading web settings…
        </div>
      ) : (
        <div className="space-y-0">
          {/* Global Online / Offline Master Toggle */}
          <div
            className="flex items-center justify-between gap-4 py-3"
            style={{ borderBottom: '1px solid var(--color-border-subtle)' }}
          >
            <div className="min-w-0">
              <div className="text-sm" style={{ color: 'var(--color-text)' }}>
                Global Internet Access
              </div>
              <div className="text-xs mt-0.5" style={{ color: 'var(--color-text-tertiary)' }}>
                100% free local SearXNG + ddgs fallback. Turning Offline hides web &amp; browser tools immediately on the next turn.
              </div>
              {status?.reason && globalOnline && (
                <div className="text-[11px] mt-1" style={{ color: 'var(--color-warning)' }}>
                  {status.reason}
                </div>
              )}
            </div>
            <button
              type="button"
              role="switch"
              aria-label="Global Internet Access"
              aria-checked={globalOnline}
              disabled={saving}
              onClick={() => {
                void applyPatch(
                  { online_enabled: !globalOnline },
                  !globalOnline ? 'Online mode enabled' : 'Offline mode enabled',
                );
              }}
              className="relative w-11 h-6 rounded-full transition-colors cursor-pointer shrink-0"
              style={{
                background: globalOnline ? 'var(--color-accent)' : 'var(--color-bg-tertiary)',
              }}
            >
              <span
                className="absolute top-0.5 left-0.5 w-5 h-5 rounded-full transition-transform bg-white"
                style={{
                  transform: globalOnline ? 'translateX(20px)' : 'translateX(0)',
                  boxShadow: '0 1px 3px rgba(0,0,0,0.2)',
                }}
              />
            </button>
          </div>

          {/* Per-Agent Internet Toggles */}
          {data && data.agents.length > 0 && (
            <div
              className="py-3"
              style={{ borderBottom: '1px solid var(--color-border-subtle)' }}
            >
              <div className="flex items-center gap-1.5 text-sm mb-1" style={{ color: 'var(--color-text)' }}>
                <Shield size={13} style={{ color: 'var(--color-text-tertiary)' }} />
                <span>Per-Agent Internet Access</span>
              </div>
              <div className="text-xs mb-2.5" style={{ color: 'var(--color-text-tertiary)' }}>
                Restrict individual agents to local knowledge and offline tools only.
              </div>
              <div className="space-y-2">
                {data.agents.map((ag) => {
                  const agentOnline = !ag.offline_only;
                  return (
                    <div
                      key={ag.id}
                      className="flex items-center justify-between gap-3 px-3 py-2 rounded-lg"
                      style={{
                        background: 'var(--color-bg-secondary)',
                        border: '1px solid var(--color-border-subtle)',
                      }}
                    >
                      <div className="min-w-0">
                        <div className="text-xs font-medium truncate" style={{ color: 'var(--color-text)' }}>
                          {ag.name}
                        </div>
                        {!globalOnline && (
                          <div
                            className="text-[10px] mt-0.5"
                            style={{ color: 'var(--color-warning)' }}
                          >
                            Overridden by Global Offline
                          </div>
                        )}
                      </div>
                      <button
                        type="button"
                        role="switch"
                        aria-label={`Internet access for ${ag.name}`}
                        aria-checked={globalOnline && agentOnline}
                        disabled={saving || !globalOnline}
                        onClick={() => {
                          void applyPatch(
                            { agent_offline_only: { [ag.id]: agentOnline } },
                            `${ag.name}: ${agentOnline ? 'Offline only' : 'Online allowed'}`,
                          );
                        }}
                        className="relative w-9 h-5 rounded-full transition-colors shrink-0"
                        style={{
                          background:
                            globalOnline && agentOnline
                              ? 'var(--color-accent)'
                              : 'var(--color-bg-tertiary)',
                          opacity: globalOnline ? 1 : 0.45,
                          cursor: globalOnline ? 'pointer' : 'not-allowed',
                        }}
                      >
                        <span
                          className="absolute top-0.5 left-0.5 w-4 h-4 rounded-full transition-transform bg-white"
                          style={{
                            transform:
                              globalOnline && agentOnline ? 'translateX(16px)' : 'translateX(0)',
                            boxShadow: '0 1px 2px rgba(0,0,0,0.2)',
                          }}
                        />
                      </button>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Default Search Region Dropdown */}
          <div
            className="flex items-center justify-between gap-4 py-3"
            style={{ borderBottom: '1px solid var(--color-border-subtle)' }}
          >
            <div className="min-w-0">
              <div className="text-sm" style={{ color: 'var(--color-text)' }}>
                Default Search Region
              </div>
              <div className="text-xs mt-0.5" style={{ color: 'var(--color-text-tertiary)' }}>
                Applies to general &amp; news searches (code and science auto-widen to Global).
              </div>
            </div>
            <select
              aria-label="Default Search Region"
              value={data?.default_region ?? 'in-en'}
              disabled={saving}
              onChange={(e) => {
                void applyPatch({ default_region: e.target.value }, 'Default region saved');
              }}
              className="text-xs px-3 py-1.5 rounded-lg outline-none cursor-pointer shrink-0"
              style={{
                background: 'var(--color-bg-secondary)',
                color: 'var(--color-text)',
                border: '1px solid var(--color-border)',
              }}
            >
              {(data?.region_presets ?? []).map((preset) => (
                <option key={preset.key} value={preset.key}>
                  {preset.label}
                </option>
              ))}
            </select>
          </div>

          {/* Blocked Domains */}
          <div
            className="py-3"
            style={{ borderBottom: '1px solid var(--color-border-subtle)' }}
          >
            <div className="flex items-center justify-between gap-4">
              <div className="min-w-0">
                <div className="text-sm" style={{ color: 'var(--color-text)' }}>
                  Blocked Domains
                </div>
                <div className="text-xs mt-0.5" style={{ color: 'var(--color-text-tertiary)' }}>
                  Excluded from search results and blocked in web_fetch (e.g. pinterest.com, quora.com).
                </div>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <input
                  type="text"
                  aria-label="Add blocked domain"
                  value={domainInput}
                  onChange={(e) => setDomainInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      handleAddDomain();
                    }
                  }}
                  placeholder="pinterest.com"
                  disabled={saving}
                  className="w-40 px-2.5 py-1 rounded text-xs"
                  style={{
                    background: 'var(--color-bg)',
                    border: '1px solid var(--color-border)',
                    color: 'var(--color-text)',
                  }}
                />
                <button
                  type="button"
                  onClick={handleAddDomain}
                  disabled={saving || !domainInput.trim()}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs font-medium cursor-pointer"
                  style={{
                    background: 'var(--color-bg-secondary)',
                    color: 'var(--color-text)',
                    border: '1px solid var(--color-border)',
                  }}
                >
                  <Plus size={11} />
                  Add
                </button>
              </div>
            </div>
            {data && data.blocked_domains.length > 0 && (
              <div className="flex flex-wrap gap-1.5 mt-2.5">
                {data.blocked_domains.map((dom) => (
                  <span
                    key={dom}
                    className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-mono"
                    style={{
                      background: 'var(--color-bg-secondary)',
                      border: '1px solid var(--color-border)',
                      color: 'var(--color-text-secondary)',
                    }}
                  >
                    {dom}
                    <button
                      type="button"
                      aria-label={`Remove ${dom}`}
                      onClick={() => handleRemoveDomain(dom)}
                      className="cursor-pointer opacity-70 hover:opacity-100"
                    >
                      <X size={10} />
                    </button>
                  </span>
                ))}
              </div>
            )}
          </div>

          {/* Optional Proxy URL */}
          <div
            className="flex items-center justify-between gap-4 py-3"
            style={{ borderBottom: '1px solid var(--color-border-subtle)' }}
          >
            <div className="min-w-0">
              <div className="text-sm" style={{ color: 'var(--color-text)' }}>
                Outbound Proxy URL
              </div>
              <div className="text-xs mt-0.5" style={{ color: 'var(--color-text-tertiary)' }}>
                Optional http://, https://, or socks5h:// proxy (never applied to local SearXNG).
              </div>
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              <input
                type="text"
                aria-label="Outbound Proxy URL"
                value={proxyInput}
                onChange={(e) => setProxyInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    handleSaveProxy();
                  }
                }}
                placeholder="socks5h://127.0.0.1:1080"
                disabled={saving}
                className="w-48 px-2.5 py-1 rounded text-xs font-mono"
                style={{
                  background: 'var(--color-bg)',
                  border: '1px solid var(--color-border)',
                  color: 'var(--color-text)',
                }}
              />
              <button
                type="button"
                onClick={handleSaveProxy}
                disabled={saving}
                className="px-2.5 py-1 rounded text-xs font-medium cursor-pointer"
                style={{
                  background: 'var(--color-bg-secondary)',
                  color: 'var(--color-text)',
                  border: '1px solid var(--color-border)',
                }}
              >
                Save
              </button>
              {data?.proxy_configured && (
                <button
                  type="button"
                  onClick={() => {
                    void applyPatch({ clear_proxy: true }, 'Proxy cleared');
                  }}
                  disabled={saving}
                  className="px-2 py-1 rounded text-[11px] cursor-pointer"
                  style={{
                    color: 'var(--color-error)',
                    border: '1px solid var(--color-error)',
                  }}
                >
                  Clear
                </button>
              )}
            </div>
          </div>

          {/* Clear Web Cache */}
          <div className="flex items-center justify-between gap-4 pt-3">
            <div className="min-w-0">
              <div className="text-sm" style={{ color: 'var(--color-text)' }}>
                Web Cache
              </div>
              <div className="text-xs mt-0.5" style={{ color: 'var(--color-text-tertiary)' }}>
                {cacheCount} cached {cacheCount === 1 ? 'item' : 'items'} in .assistant/web_cache.db
              </div>
            </div>
            <button
              type="button"
              onClick={() => {
                void handleClearCache();
              }}
              disabled={saving}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer shrink-0"
              style={{
                background: 'var(--color-bg-secondary)',
                color: 'var(--color-text-secondary)',
                border: '1px solid var(--color-border)',
              }}
            >
              <Trash2 size={12} />
              Clear Web Cache ({cacheCount})
            </button>
          </div>

          {error && (
            <div
              className="mt-3 px-3 py-2 rounded-lg text-xs"
              style={{
                background: 'rgba(239, 68, 68, 0.1)',
                border: '1px solid rgba(239, 68, 68, 0.35)',
                color: 'var(--color-error)',
              }}
            >
              {error}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
