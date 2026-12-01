import { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import {
  Check,
  Sun,
  Moon,
  Monitor,
  Download,
  Upload,
  Trash2,
  Brain,
  Lock,
  Loader2,
} from 'lucide-react';
import { useAppStore, type ThemeMode } from '../lib/store';
import { deviceTimeZone, listTimeZones, resolveTimeZone, utcOffsetLabel } from '../lib/timezone';
import { isEmbedOnlyModel, isCloudModelId, inferModelProvider } from '../lib/model-capabilities';
import {
  checkHealth,
  fetchSpeechHealth,
  fetchTtsHealth,
  getMemoryStats,
  getMemoryConfig,
  updateMemoryConfig,
  fetchCloudStatus,
  saveServerCloudKey,
  deleteServerCloudKey,
  fetchAssistantModels,
  fetchAssistantSettings,
  patchAssistantSettings,
  selectAssistantModel,
  fetchServerInfo,
  setLocalContextPreset,
  fetchToolCredentialStatus,
  saveToolCredentials,
  deleteToolCredential,
  type MemoryStats,
  type MemoryConfig,
  type CloudKeyDetail,
  type CloudProviderSummary,
  type AssistantSettingsInfo,
} from '../lib/api';

const CLOUD_KEY_STATUS_CHANGED = 'openjarvis-cloud-key-status-changed';

const CLOUD_KEY_ROWS: Array<{ keyName: string; label: string; description: string; placeholder: string }> = [
  { keyName: 'NIM_API_KEY', label: 'NVIDIA NIM (Fallback Key)', description: 'Optional fallback key if a model is not in NIM_MODEL_KEYS', placeholder: 'nvapi-...' },
  { keyName: 'OPENAI_API_KEY', label: 'OpenAI', description: 'GPT models', placeholder: 'sk-...' },
  { keyName: 'ANTHROPIC_API_KEY', label: 'Anthropic', description: 'Claude models', placeholder: 'sk-ant-...' },
  { keyName: 'GEMINI_API_KEY', label: 'Google Gemini', description: 'Gemini models', placeholder: 'AIza...' },
  { keyName: 'OPENROUTER_API_KEY', label: 'OpenRouter', description: 'Multi-provider routing', placeholder: 'sk-or-...' },
  { keyName: 'ATLASCLOUD_API_KEY', label: 'Atlas Cloud', description: 'Models routed through Atlas Cloud', placeholder: 'Atlas Cloud API key' },
  { keyName: 'DEEPSEEK_API_KEY', label: 'DeepSeek', description: 'DeepSeek API models', placeholder: 'sk-...' },
  { keyName: 'MINIMAX_API_KEY', label: 'MiniMax', description: 'MiniMax models', placeholder: 'MiniMax API key' },
];

function CloudKeyRow({
  keyName,
  label,
  description,
  placeholder,
  detail,
  onChanged,
}: {
  keyName: string;
  label: string;
  description: string;
  placeholder: string;
  detail?: CloudKeyDetail;
  onChanged: () => void;
}) {
  const [value, setValue] = useState('');
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState('');

  const isLocked = !!detail?.locked;
  const isSet = !!detail?.set;

  const handleSave = async () => {
    const next = value.trim();
    if (!next || isLocked) return;
    setSaving(true);
    setError('');
    try {
      await saveServerCloudKey(keyName, next);
      setValue('');
      setSaved(true);
      onChanged();
      window.dispatchEvent(new Event(CLOUD_KEY_STATUS_CHANGED));
      setTimeout(() => setSaved(false), 2000);
    } catch (e: any) {
      setError(e?.message || 'Failed to save key');
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async () => {
    if (isLocked) return;
    setSaving(true);
    setError('');
    try {
      await deleteServerCloudKey(keyName);
      setValue('');
      setSaved(true);
      onChanged();
      window.dispatchEvent(new Event(CLOUD_KEY_STATUS_CHANGED));
      setTimeout(() => setSaved(false), 2000);
    } catch (e: any) {
      setError(e?.message || 'Failed to remove key');
    } finally {
      setSaving(false);
    }
  };

  return (
    <SettingRow label={label} description={description}>
      <div className="flex flex-col items-end gap-1">
        {isLocked ? (
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px]"
            style={{
              background: 'rgba(245, 158, 11, 0.12)',
              border: '1px solid rgba(245, 158, 11, 0.35)',
              color: 'var(--color-warning)',
            }}
          >
            <Lock size={11} />
            <span>Managed in .env &mdash; edit .env directly</span>
          </div>
        ) : (
          <div className="flex items-center gap-2">
            <input
              type="password"
              value={value}
              onChange={(e) => setValue(e.target.value)}
              onKeyDown={(e) => { if (e.key === 'Enter' && value.trim()) void handleSave(); }}
              onBlur={() => { if (value.trim()) void handleSave(); }}
              placeholder={isSet ? 'Saved in .assistant/cloud-keys.env' : placeholder}
              disabled={saving}
              className="w-52 px-2.5 py-1 rounded text-xs"
              style={{ background: 'var(--color-bg)', border: '1px solid var(--color-border)', color: 'var(--color-text)' }}
            />
            {isSet && (
              <button
                type="button"
                onClick={() => void handleDelete()}
                disabled={saving}
                className="px-2 py-1 rounded text-[10px] cursor-pointer"
                style={{ color: 'var(--color-error)', border: '1px solid var(--color-error)' }}
              >
                Remove
              </button>
            )}
            {saved && <span className="text-[10px]" style={{ color: 'var(--color-success)' }}>Saved</span>}
          </div>
        )}
        {error && <span className="text-[10px]" style={{ color: 'var(--color-error)' }}>{error}</span>}
      </div>
    </SettingRow>
  );
}

function ToolApiKeyInput({
  keyName,
  placeholder,
  toolName,
}: {
  keyName: string;
  placeholder: string;
  toolName: string;
}) {
  const [value, setValue] = useState('');
  const [saved, setSaved] = useState(false);
  const [hasKey, setHasKey] = useState(false);
  const [error, setError] = useState('');

  const refresh = useCallback(async () => {
    try {
      const status = await fetchToolCredentialStatus(toolName);
      setHasKey(!!status[keyName]);
    } catch {
      setHasKey(false);
    }
  }, [keyName, toolName]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const save = async (v: string) => {
    const next = v.trim();
    if (!next) return;
    setError('');
    try {
      await saveToolCredentials(toolName, { [keyName]: next });
      setValue('');
      setHasKey(true);
      setSaved(true);
      setTimeout(() => setSaved(false), 2000);
    } catch (e: any) {
      setError(e?.message || 'Failed to save API key');
    }
  };

  const remove = async () => {
    setError('');
    try {
      await deleteToolCredential(toolName, keyName);
      setValue('');
      setHasKey(false);
      setSaved(true);
      setTimeout(() => setSaved(false), 2000);
    } catch (e: any) {
      setError(e?.message || 'Failed to remove API key');
    }
  };

  return (
    <div className="flex items-center gap-2">
      <input
        type="password"
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onBlur={() => { if (value.trim()) void save(value); }}
        placeholder={hasKey ? 'Saved by local server' : placeholder}
        className="w-48 px-2 py-1 rounded text-xs"
        style={{ background: 'var(--color-bg)', border: '1px solid var(--color-border)', color: 'var(--color-text)' }}
      />
      {hasKey && (
        <button
          type="button"
          onClick={() => void remove()}
          className="px-2 py-1 rounded text-[10px] cursor-pointer"
          style={{ color: 'var(--color-error)', border: '1px solid var(--color-error)' }}
        >
          Remove
        </button>
      )}
      {saved && <span className="text-[10px]" style={{ color: 'var(--color-success)' }}>Saved</span>}
      {error && <span className="text-[10px]" style={{ color: 'var(--color-error)' }}>{error}</span>}
    </div>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div
      className="rounded-xl p-5"
      style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)' }}
    >
      <h3 className="text-sm font-semibold mb-4" style={{ color: 'var(--color-text)' }}>
        {title}
      </h3>
      {children}
    </div>
  );
}

function SettingRow({ label, description, children }: { label: string; description?: string; children: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-4 py-3" style={{ borderBottom: '1px solid var(--color-border-subtle)' }}>
      <div className="min-w-0">
        <div className="text-sm" style={{ color: 'var(--color-text)' }}>{label}</div>
        {description && (
          <div className="text-xs mt-0.5 break-words" style={{ color: 'var(--color-text-tertiary)' }}>{description}</div>
        )}
      </div>
      <div className="shrink-0">{children}</div>
    </div>
  );
}

type MemoryStatus =
  | { kind: 'loading' }
  | { kind: 'ready'; stats: MemoryStats }
  | { kind: 'error'; message: string };

export function MemoryStatusRow({
  status,
  onRetry,
}: {
  status: MemoryStatus;
  onRetry: () => void;
}) {
  const stats = status.kind === 'ready' ? status.stats : null;
  const description = status.kind === 'error'
    ? status.message
    : status.kind === 'loading'
      ? 'Checking memory backend...'
      : stats?.backend === 'none'
        ? 'Memory is not configured'
        : `${stats?.backend} backend — ${stats?.entries} entries`;
  const label = status.kind === 'loading'
    ? 'Checking...'
    : stats?.backend === 'none'
      ? 'Not configured'
      : stats
        ? `${stats.entries} entries`
        : 'Unavailable';

  return (
    <SettingRow label="Memory status" description={description}>
      <div className="flex items-center gap-2">
        <Brain size={14} style={{ color: stats && stats.backend !== 'none' ? 'var(--color-accent)' : 'var(--color-text-tertiary)' }} />
        <span className="text-xs whitespace-nowrap" style={{ color: 'var(--color-text-secondary)' }}>
          {label}
        </span>
        {status.kind === 'error' && (
          <button
            type="button"
            onClick={onRetry}
            className="text-xs underline cursor-pointer whitespace-nowrap"
            style={{ color: 'var(--color-accent)' }}
          >
            Retry
          </button>
        )}
      </div>
    </SettingRow>
  );
}

const themeOptions: { value: ThemeMode; label: string; icon: typeof Sun }[] = [
  { value: 'light', label: 'Light', icon: Sun },
  { value: 'dark', label: 'Dark', icon: Moon },
  { value: 'system', label: 'System', icon: Monitor },
];

function GroupedModelOptions({
  localModels,
  cloudModels,
  defaultLabel = 'Active server default',
}: {
  localModels: string[];
  cloudModels: string[];
  defaultLabel?: string;
}) {
  return (
    <>
      <option value="">{defaultLabel}</option>
      {localModels.length > 0 && (
        <optgroup label="Local (llama.cpp)">
          {localModels.map((m) => (
            <option key={`local:${m}`} value={m}>
              {m}
            </option>
          ))}
        </optgroup>
      )}
      {cloudModels.length > 0 && (
        <optgroup label="Cloud API">
          {cloudModels.map((m) => (
            <option key={`cloud:${m}`} value={m}>
              {m}
            </option>
          ))}
        </optgroup>
      )}
    </>
  );
}

export function SettingsPage() {
  const settings = useAppStore((s) => s.settings);
  const timeZones = useMemo(listTimeZones, []);
  const updateSettings = useAppStore((s) => s.updateSettings);
  const conversations = useAppStore((s) => s.conversations);
  const serverInfo = useAppStore((s) => s.serverInfo);
  const discoveredModels = useAppStore((s) => s.models);

  const [healthy, setHealthy] = useState<boolean | null>(null);
  const [speechBackendAvailable, setSpeechBackendAvailable] = useState<boolean | null>(null);
  const [ttsBackend, setTtsBackend] = useState<{ available: boolean; backend?: string; voice_id?: string } | null>(null);
  const [saved, setSaved] = useState(false);

  // Local llama.cpp + assistant runtime state
  const [localInfo, setLocalInfo] = useState<{
    port: number;
    models: string[];
    active_model: string | null;
    running: boolean;
    reloading: boolean;
    context_preset: string;
    context_tokens: number;
    idle_timeout_seconds: number;
  } | null>(null);
  const [allCloudModels, setAllCloudModels] = useState<string[]>([]);
  const [contextReloading, setContextReloading] = useState(false);
  const [assistantSettings, setAssistantSettings] = useState<AssistantSettingsInfo | null>(null);

  // Cloud provider & key provenance state
  const [cloudKeyDetails, setCloudKeyDetails] = useState<Record<string, CloudKeyDetail>>({});
  const [cloudProviders, setCloudProviders] = useState<Record<string, CloudProviderSummary>>({});

  // Memory status & live server config
  const [memoryStatus, setMemoryStatus] = useState<MemoryStatus>({ kind: 'loading' });
  const [memCfg, setMemCfg] = useState<MemoryConfig | null>(null);
  const memoryRequestId = useRef(0);

  const showSaved = useCallback(() => {
    setSaved(true);
    setTimeout(() => setSaved(false), 1500);
  }, []);

  const refreshCloudAndModels = useCallback(async () => {
    const [modelsRes, cloudRes, settingsRes] = await Promise.allSettled([
      fetchAssistantModels(),
      fetchCloudStatus(),
      fetchAssistantSettings(),
    ]);
    if (modelsRes.status === 'fulfilled' && modelsRes.value) {
      setLocalInfo(modelsRes.value.local || null);
      setAllCloudModels(modelsRes.value.cloud?.models || []);
    }
    if (cloudRes.status === 'fulfilled' && cloudRes.value) {
      setCloudKeyDetails(cloudRes.value.key_details || {});
      setCloudProviders(cloudRes.value.providers || {});
    }
    if (settingsRes.status === 'fulfilled' && settingsRes.value) {
      setAssistantSettings(settingsRes.value);
    }
  }, []);

  const refreshMemoryStatus = useCallback(async () => {
    const requestId = ++memoryRequestId.current;
    setMemoryStatus({ kind: 'loading' });
    try {
      const [stats, cfg] = await Promise.all([
        getMemoryStats(),
        getMemoryConfig().catch(() => null),
      ]);
      if (requestId === memoryRequestId.current) {
        setMemoryStatus({ kind: 'ready', stats });
        if (cfg) setMemCfg(cfg);
      }
    } catch (error) {
      if (requestId === memoryRequestId.current) {
        setMemoryStatus({
          kind: 'error',
          message: error instanceof Error ? error.message : String(error),
        });
      }
      getMemoryConfig().then((cfg) => {
        if (requestId === memoryRequestId.current) setMemCfg(cfg);
      }).catch(() => {});
    }
  }, []);

  useEffect(() => {
    void refreshMemoryStatus();
    void refreshCloudAndModels();
    const onFocus = () => {
      void refreshMemoryStatus();
      void refreshCloudAndModels();
    };
    window.addEventListener('focus', onFocus);
    return () => {
      window.removeEventListener('focus', onFocus);
      ++memoryRequestId.current;
    };
  }, [refreshMemoryStatus, refreshCloudAndModels, settings.apiUrl]);

  useEffect(() => {
    checkHealth().then(setHealthy);
    fetchSpeechHealth()
      .then((h) => setSpeechBackendAvailable(h.available))
      .catch(() => setSpeechBackendAvailable(false));
    fetchTtsHealth()
      .then((h) => setTtsBackend(h))
      .catch(() => setTtsBackend({ available: false }));
  }, []);

  const handleContextPresetChange = async (preset: string) => {
    setContextReloading(true);
    try {
      await setLocalContextPreset('llamacpp', preset);
      await refreshCloudAndModels();
      showSaved();
    } finally {
      setContextReloading(false);
    }
  };

  const handleTelegramDefaultModel = async (model: string) => {
    try {
      const updated = await patchAssistantSettings({ telegram_default_model: model });
      setAssistantSettings(updated);
      showSaved();
    } catch {
      // handled gracefully
    }
  };

  const handleDefaultModelChange = async (model: string) => {
    updateSettings({ defaultModel: model });
    showSaved();
    if (!model) return;
    const match = (discoveredModels || []).find((m) => m.id === model);
    const provider = inferModelProvider(model, match?.owned_by);
    try {
      await selectAssistantModel(provider, model);
      useAppStore.getState().setSelectedModel(model);
      const info = await fetchServerInfo().catch(() => null);
      if (info) useAppStore.getState().setServerInfo(info);
    } catch {
      // Keep saved preference in UI even if backend engine switch fails transiently
    }
  };

  const patchMemory = async (patch: Partial<MemoryConfig>) => {
    if (!memCfg) return;
    setMemCfg({ ...memCfg, ...patch });
    try {
      const updated = await updateMemoryConfig(patch);
      setMemCfg(updated);
      showSaved();
    } catch {
      // revert on next refresh
    }
  };

  const handleExport = () => {
    const data = localStorage.getItem('openjarvis-conversations') || '{}';
    const blob = new Blob([data], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `openjarvis-export-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImport = () => {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = '.json';
    input.onchange = (e) => {
      const file = (e.target as HTMLInputElement).files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => {
        try {
          const data = JSON.parse(ev.target?.result as string);
          if (data.version === 1) {
            localStorage.setItem('openjarvis-conversations', JSON.stringify(data));
            useAppStore.getState().loadConversations();
            showSaved();
          }
        } catch {}
      };
      reader.readAsText(file);
    };
    input.click();
  };

  const [confirmClear, setConfirmClear] = useState(false);
  const handleClear = () => {
    if (!confirmClear) {
      setConfirmClear(true);
      setTimeout(() => setConfirmClear(false), 3000);
      return;
    }
    localStorage.removeItem('openjarvis-conversations');
    useAppStore.getState().loadConversations();
    setConfirmClear(false);
    showSaved();
  };

  const { localSelectableModels, cloudSelectableModels } = useMemo(() => {
    const localSet = new Set<string>(localInfo?.models || []);
    const cloudSet = new Set<string>(allCloudModels);
    for (const m of discoveredModels || []) {
      if (!m?.id || isEmbedOnlyModel(m.id)) continue;
      if (isCloudModelId(m.id, m.owned_by)) {
        if (!localSet.has(m.id)) cloudSet.add(m.id);
      } else {
        localSet.add(m.id);
        cloudSet.delete(m.id);
      }
    }
    return {
      localSelectableModels: Array.from(localSet),
      cloudSelectableModels: Array.from(cloudSet),
    };
  }, [localInfo, allCloudModels, discoveredModels]);

  return (
    <div className="flex-1 overflow-y-auto px-6 py-10">
      <div className="max-w-2xl mx-auto">
        <header className="mb-6">
          <div className="flex items-center justify-between gap-3">
            <h1 className="text-lg font-semibold" style={{ color: 'var(--color-text)' }}>
              Settings
            </h1>
            {saved && (
              <span className="flex items-center gap-1 text-xs px-2 py-1 rounded-full" style={{
                background: 'var(--color-accent-subtle)',
                color: 'var(--color-success)',
              }}>
                <Check size={12} /> Saved
              </span>
            )}
          </div>
          <p className="text-sm mt-2 max-w-2xl" style={{ color: 'var(--color-text-secondary)' }}>
            Local llama.cpp runtime, cloud API keys, retrieval parameters, and interface preferences.
          </p>
        </header>

        <div className="flex flex-col gap-4">
          {/* Appearance */}
          <Section title="Appearance">
            <SettingRow label="Theme" description="Choose how Assistant looks">
              <div className="flex gap-1 p-0.5 rounded-lg" style={{ background: 'var(--color-bg-secondary)' }}>
                {themeOptions.map((opt) => {
                  const isActive = settings.theme === opt.value;
                  return (
                    <button
                      key={opt.value}
                      onClick={() => { updateSettings({ theme: opt.value }); showSaved(); }}
                      className="flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors cursor-pointer"
                      style={{
                        background: isActive ? 'var(--color-surface)' : 'transparent',
                        color: isActive ? 'var(--color-text)' : 'var(--color-text-tertiary)',
                        boxShadow: isActive ? 'var(--shadow-sm)' : 'none',
                      }}
                    >
                      <opt.icon size={14} />
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </SettingRow>
            <SettingRow label="Font size">
              <select
                value={settings.fontSize}
                onChange={(e) => { updateSettings({ fontSize: e.target.value as any }); showSaved(); }}
                className="text-sm px-3 py-1.5 rounded-lg outline-none cursor-pointer"
                style={{
                  background: 'var(--color-bg-secondary)',
                  color: 'var(--color-text)',
                  border: '1px solid var(--color-border)',
                }}
              >
                <option value="small">Small</option>
                <option value="default">Default</option>
                <option value="large">Large</option>
              </select>
            </SettingRow>
            <SettingRow
              label="Time zone"
              description={`Dates and times in answers use this zone. Now: ${resolveTimeZone(settings.timeZone)} (${utcOffsetLabel(resolveTimeZone(settings.timeZone))})`}
            >
              <select
                aria-label="Time zone"
                value={settings.timeZone}
                onChange={(e) => { updateSettings({ timeZone: e.target.value }); showSaved(); }}
                className="text-sm px-3 py-1.5 rounded-lg outline-none cursor-pointer max-w-[14rem]"
                style={{
                  background: 'var(--color-bg-secondary)',
                  color: 'var(--color-text)',
                  border: '1px solid var(--color-border)',
                }}
              >
                <option value="">Automatic ({deviceTimeZone()})</option>
                {timeZones.map((zone) => (
                  <option key={zone} value={zone}>{zone}</option>
                ))}
              </select>
            </SettingRow>
          </Section>

          {/* Connection */}
          <Section title="Connection">
            <SettingRow label="Server status" description={serverInfo ? `${serverInfo.engine} / ${serverInfo.model}` : 'Not connected'}>
              <div className="flex items-center gap-2">
                <span
                  className="w-2 h-2 rounded-full"
                  style={{ background: healthy === true ? 'var(--color-success)' : healthy === false ? 'var(--color-error)' : 'var(--color-text-tertiary)' }}
                />
                <span className="text-xs" style={{ color: 'var(--color-text-secondary)' }}>
                  {healthy === true ? 'Connected' : healthy === false ? 'Disconnected' : 'Checking...'}
                </span>
              </div>
            </SettingRow>
            <SettingRow label="API URL" description="Set if backend runs on a different port or host">
              <input
                type="text"
                value={settings.apiUrl}
                onChange={(e) => { updateSettings({ apiUrl: e.target.value }); showSaved(); }}
                placeholder="http://localhost:8000"
                className="text-sm px-3 py-1.5 rounded-lg outline-none w-56"
                style={{
                  background: 'var(--color-bg-secondary)',
                  color: 'var(--color-text)',
                  border: '1px solid var(--color-border)',
                }}
              />
            </SettingRow>
            <SettingRow label="API key" description="Required only if the server was started with an API key">
              <input
                type="password"
                value={settings.apiKey}
                onChange={(e) => { updateSettings({ apiKey: e.target.value }); showSaved(); }}
                placeholder="OPENJARVIS_API_KEY"
                autoComplete="off"
                className="text-sm px-3 py-1.5 rounded-lg outline-none w-56"
                style={{
                  background: 'var(--color-bg-secondary)',
                  color: 'var(--color-text)',
                  border: '1px solid var(--color-border)',
                }}
              />
            </SettingRow>
          </Section>

          {/* Local llama.cpp Runtime */}
          <Section title="Local llama.cpp">
            <SettingRow
              label="Chat server"
              description={localInfo
                ? `127.0.0.1:${localInfo.port} · Idle reap ${localInfo.idle_timeout_seconds}s`
                : 'Managed lazy llama-server'}
            >
              <div className="flex items-center gap-2 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
                {(contextReloading || localInfo?.reloading) ? (
                  <>
                    <Loader2 size={12} className="animate-spin" style={{ color: 'var(--color-accent)' }} />
                    <span>Reloading...</span>
                  </>
                ) : (
                  <>
                    <span
                      className="w-2 h-2 rounded-full"
                      style={{ background: localInfo?.running ? 'var(--color-success)' : 'var(--color-text-tertiary)' }}
                    />
                    <span>{localInfo?.running ? (localInfo.active_model || 'Running') : 'Idle'}</span>
                  </>
                )}
              </div>
            </SettingRow>
            <SettingRow label="Local GGUF models" description="Chat models in ./models/ (excludes ./models/retrieval/)">
              <div className="flex flex-wrap justify-end gap-1 max-w-xs">
                {localInfo && localInfo.models.length > 0 ? (
                  localInfo.models.map((m) => (
                    <span
                      key={m}
                      className="px-2 py-0.5 rounded text-[10px] font-mono"
                      style={{ background: 'var(--color-bg-tertiary)', color: 'var(--color-text)' }}
                    >
                      {m}
                    </span>
                  ))
                ) : (
                  <span className="text-xs" style={{ color: 'var(--color-text-tertiary)' }}>No .gguf models found</span>
                )}
              </div>
            </SettingRow>
            <SettingRow
              label="Context window preset"
              description="Reloads :8080 gracefully after active chat streams drain"
            >
              <select
                aria-label="Context window preset"
                value={localInfo?.context_preset || 'medium'}
                disabled={contextReloading || !!localInfo?.reloading}
                onChange={(e) => { void handleContextPresetChange(e.target.value); }}
                className="text-sm px-3 py-1.5 rounded-lg outline-none cursor-pointer"
                style={{
                  background: 'var(--color-bg-secondary)',
                  color: 'var(--color-text)',
                  border: '1px solid var(--color-border)',
                }}
              >
                <option value="low">4K (low)</option>
                <option value="medium">8K (medium)</option>
                <option value="high">16K (high)</option>
                <option value="extra_high">32K (extra high)</option>
              </select>
            </SettingRow>
            <SettingRow
              label="Pinned default model for Telegram"
              description="Default model for new Telegram conversations (Local & Cloud)"
            >
              <select
                aria-label="Pinned default model for Telegram"
                value={assistantSettings?.telegram_default_model || ''}
                onChange={(e) => { void handleTelegramDefaultModel(e.target.value); }}
                className="text-sm px-3 py-1.5 rounded-lg outline-none cursor-pointer max-w-[14rem]"
                style={{
                  background: 'var(--color-bg-secondary)',
                  color: 'var(--color-text)',
                  border: '1px solid var(--color-border)',
                }}
              >
                <GroupedModelOptions
                  localModels={localSelectableModels}
                  cloudModels={cloudSelectableModels}
                />
              </select>
            </SettingRow>
          </Section>

          {/* Cloud Providers & API Keys */}
          <Section title="Cloud Providers & API Keys">
            <SettingRow label="Provider status" description="Green dot means API key is configured">
              <div className="flex flex-wrap justify-end gap-3 max-w-sm">
                {Object.entries(cloudProviders).map(([id, info]) => (
                  <span key={id} className="flex items-center gap-1 text-xs" style={{ color: 'var(--color-text-secondary)' }}>
                    <span style={{
                      width: 6,
                      height: 6,
                      borderRadius: '50%',
                      display: 'inline-block',
                      background: info.connected ? 'var(--color-success)' : 'var(--color-text-tertiary)',
                    }} />
                    {info.label}
                  </span>
                ))}
              </div>
            </SettingRow>
            {cloudProviders.nim && cloudProviders.nim.models.length > 0 && (
              <SettingRow
                label="NVIDIA NIM models"
                description="Configured via NIM_MODEL_KEYS in .env"
              >
                <div className="flex flex-wrap justify-end gap-1 max-w-xs">
                  {cloudProviders.nim.models.map((m) => (
                    <span
                      key={m}
                      className="px-2 py-0.5 rounded text-[10px] font-mono"
                      style={{ background: 'var(--color-bg-tertiary)', color: 'var(--color-text)' }}
                    >
                      {m}
                    </span>
                  ))}
                </div>
              </SettingRow>
            )}
            {CLOUD_KEY_ROWS.map((row) => (
              <CloudKeyRow
                key={row.keyName}
                keyName={row.keyName}
                label={row.label}
                description={row.description}
                placeholder={row.placeholder}
                detail={cloudKeyDetails[row.keyName]}
                onChanged={() => { void refreshCloudAndModels(); }}
              />
            ))}
          </Section>

          {/* Tools */}
          <Section title="Tools">
            <SettingRow label="Web Search" description="Tavily key for web search tool">
              <ToolApiKeyInput keyName="TAVILY_API_KEY" placeholder="tvly-..." toolName="web_search" />
            </SettingRow>
          </Section>

          {/* Memory & Retrieval */}
          <Section title="Memory & Retrieval">
            <MemoryStatusRow status={memoryStatus} onRetry={() => { void refreshMemoryStatus(); }} />
            <SettingRow label="Default memory injection" description="Enable retrieval context on new conversations by default">
              <button
                type="button"
                onClick={() => { void patchMemory({ context_from_memory: !(memCfg?.context_from_memory ?? true) }); }}
                className="relative w-11 h-6 rounded-full transition-colors cursor-pointer"
                style={{
                  background: (memCfg?.context_from_memory ?? true) ? 'var(--color-accent)' : 'var(--color-bg-tertiary)',
                }}
              >
                <span
                  className="absolute top-0.5 left-0.5 w-5 h-5 rounded-full transition-transform bg-white"
                  style={{
                    transform: (memCfg?.context_from_memory ?? true) ? 'translateX(20px)' : 'translateX(0)',
                    boxShadow: '0 1px 3px rgba(0,0,0,0.2)',
                  }}
                />
              </button>
            </SettingRow>
            <SettingRow label="Reranker score gate" description={`${(memCfg?.rerank_min_score ?? 0.25).toFixed(2)} minimum relevance`}>
              <input
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={memCfg?.rerank_min_score ?? 0.25}
                onChange={(e) => { void patchMemory({ rerank_min_score: parseFloat(e.target.value) }); }}
                className="w-32 cursor-pointer accent-[var(--color-accent)]"
              />
            </SettingRow>
            <SettingRow label="Stage 1 candidate pool" description={`${memCfg?.stage1_top_k ?? 32} RRF candidates`}>
              <input
                type="range"
                min="8"
                max="64"
                step="4"
                value={memCfg?.stage1_top_k ?? 32}
                onChange={(e) => { void patchMemory({ stage1_top_k: parseInt(e.target.value) }); }}
                className="w-32 cursor-pointer accent-[var(--color-accent)]"
              />
            </SettingRow>
            <SettingRow label="Final injected chunks (Top-K)" description={`${memCfg?.final_top_k ?? 6} chunks`}>
              <input
                type="range"
                min="1"
                max="16"
                step="1"
                value={memCfg?.final_top_k ?? 6}
                onChange={(e) => { void patchMemory({ final_top_k: parseInt(e.target.value) }); }}
                className="w-32 cursor-pointer accent-[var(--color-accent)]"
              />
            </SettingRow>
            <SettingRow label="Max context tokens" description={`${memCfg?.context_max_tokens ?? 2048} tokens`}>
              <input
                type="range"
                min="256"
                max="8192"
                step="256"
                value={memCfg?.context_max_tokens ?? 2048}
                onChange={(e) => { void patchMemory({ context_max_tokens: parseInt(e.target.value) }); }}
                className="w-32 cursor-pointer accent-[var(--color-accent)]"
              />
            </SettingRow>
            <SettingRow label="MRL embedding dimension" description="Qwen3-Embedding-0.6B Matryoshka slice">
              <select
                value={memCfg?.mrl_dim ?? 512}
                onChange={(e) => { void patchMemory({ mrl_dim: parseInt(e.target.value) }); }}
                className="text-sm px-3 py-1.5 rounded-lg outline-none cursor-pointer"
                style={{
                  background: 'var(--color-bg-secondary)',
                  color: 'var(--color-text)',
                  border: '1px solid var(--color-border)',
                }}
              >
                <option value={256}>256</option>
                <option value={512}>512 (default)</option>
                <option value={768}>768</option>
                <option value={1024}>1024</option>
              </select>
            </SettingRow>
            <SettingRow
              label="Fact extraction cadence"
              description={`Prompt after ${memCfg?.extract_turn_threshold ?? 5} turns AND ${memCfg?.extract_minutes_threshold ?? 5} min`}
            >
              <div className="flex items-center gap-2 text-xs">
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={memCfg?.extract_turn_threshold ?? 5}
                  onChange={(e) => {
                    const v = parseInt(e.target.value);
                    if (!Number.isNaN(v)) void patchMemory({ extract_turn_threshold: v });
                  }}
                  aria-label="Extraction turn threshold"
                  className="w-14 px-2 py-1 rounded text-xs"
                  style={{ background: 'var(--color-bg-secondary)', color: 'var(--color-text)', border: '1px solid var(--color-border)' }}
                />
                <span style={{ color: 'var(--color-text-tertiary)' }}>turns /</span>
                <input
                  type="number"
                  min={1}
                  max={120}
                  value={memCfg?.extract_minutes_threshold ?? 5}
                  onChange={(e) => {
                    const v = parseInt(e.target.value);
                    if (!Number.isNaN(v)) void patchMemory({ extract_minutes_threshold: v });
                  }}
                  aria-label="Extraction minutes threshold"
                  className="w-14 px-2 py-1 rounded text-xs"
                  style={{ background: 'var(--color-bg-secondary)', color: 'var(--color-text)', border: '1px solid var(--color-border)' }}
                />
                <span style={{ color: 'var(--color-text-tertiary)' }}>min</span>
              </div>
            </SettingRow>
          </Section>

          {/* Model defaults */}
          <Section title="Model Defaults">
            <SettingRow
              label="Default model"
              description="Preferred model for Web UI and unpinned Telegram chats (Local & Cloud)"
            >
              <select
                aria-label="Default model"
                value={settings.defaultModel}
                onChange={(e) => { void handleDefaultModelChange(e.target.value); }}
                className="text-sm px-3 py-1.5 rounded-lg outline-none cursor-pointer max-w-[16rem]"
                style={{
                  background: 'var(--color-bg-secondary)',
                  color: 'var(--color-text)',
                  border: '1px solid var(--color-border)',
                }}
              >
                <GroupedModelOptions
                  localModels={localSelectableModels}
                  cloudModels={cloudSelectableModels}
                />
              </select>
            </SettingRow>
            <SettingRow label="Temperature" description={`${settings.temperature}`}>
              <input
                type="range"
                min="0"
                max="2"
                step="0.1"
                value={settings.temperature}
                onChange={(e) => { updateSettings({ temperature: parseFloat(e.target.value) }); showSaved(); }}
                className="w-32 cursor-pointer accent-[var(--color-accent)]"
              />
            </SettingRow>
            <SettingRow label="Max tokens" description={`${settings.maxTokens}`}>
              <input
                type="range"
                min="256"
                max="32768"
                step="256"
                value={settings.maxTokens}
                onChange={(e) => { updateSettings({ maxTokens: parseInt(e.target.value) }); showSaved(); }}
                className="w-32 cursor-pointer accent-[var(--color-accent)]"
              />
            </SettingRow>
          </Section>

          {/* Speech */}
          <Section title="Speech">
            <SettingRow label="Speech-to-Text" description="Enable microphone input for voice dictation">
              <button
                onClick={() => { updateSettings({ speechEnabled: !settings.speechEnabled }); showSaved(); }}
                className="relative w-11 h-6 rounded-full transition-colors cursor-pointer"
                style={{
                  background: settings.speechEnabled ? 'var(--color-accent)' : 'var(--color-bg-tertiary)',
                }}
              >
                <span
                  className="absolute top-0.5 left-0.5 w-5 h-5 rounded-full transition-transform bg-white"
                  style={{
                    transform: settings.speechEnabled ? 'translateX(20px)' : 'translateX(0)',
                    boxShadow: '0 1px 3px rgba(0,0,0,0.2)',
                  }}
                />
              </button>
            </SettingRow>
            <SettingRow label="Text-to-Speech" description="Show a read-aloud button on assistant replies">
              <button
                onClick={() => { updateSettings({ voiceOutputEnabled: !settings.voiceOutputEnabled }); showSaved(); }}
                className="relative w-11 h-6 rounded-full transition-colors cursor-pointer"
                style={{
                  background: settings.voiceOutputEnabled ? 'var(--color-accent)' : 'var(--color-bg-tertiary)',
                }}
              >
                <span
                  className="absolute top-0.5 left-0.5 w-5 h-5 rounded-full transition-transform bg-white"
                  style={{
                    transform: settings.voiceOutputEnabled ? 'translateX(20px)' : 'translateX(0)',
                    boxShadow: '0 1px 3px rgba(0,0,0,0.2)',
                  }}
                />
              </button>
            </SettingRow>
            <SettingRow label="Speak replies automatically" description="Read every assistant reply aloud as soon as it finishes">
              <button
                onClick={() => { updateSettings({ voiceAutoplay: !settings.voiceAutoplay }); showSaved(); }}
                disabled={!settings.voiceOutputEnabled}
                className="relative w-11 h-6 rounded-full transition-colors cursor-pointer"
                style={{
                  background: settings.voiceAutoplay && settings.voiceOutputEnabled ? 'var(--color-accent)' : 'var(--color-bg-tertiary)',
                  opacity: settings.voiceOutputEnabled ? 1 : 0.4,
                  cursor: settings.voiceOutputEnabled ? 'pointer' : 'default',
                }}
              >
                <span
                  className="absolute top-0.5 left-0.5 w-5 h-5 rounded-full transition-transform bg-white"
                  style={{
                    transform: settings.voiceAutoplay && settings.voiceOutputEnabled ? 'translateX(20px)' : 'translateX(0)',
                    boxShadow: '0 1px 3px rgba(0,0,0,0.2)',
                  }}
                />
              </button>
            </SettingRow>
            <SettingRow label="Voice" description="Backend and voice used for spoken replies">
              <div className="flex items-center gap-2">
                <span
                  className="w-2 h-2 rounded-full"
                  style={{
                    background: ttsBackend?.available ? 'var(--color-success)' : 'var(--color-text-tertiary)',
                  }}
                />
                <span className="text-xs" style={{ color: 'var(--color-text-secondary)' }}>
                  {ttsBackend === null ? 'Checking...'
                    : ttsBackend.available ? `${ttsBackend.backend}${ttsBackend.voice_id ? ` / ${ttsBackend.voice_id}` : ''}`
                    : 'Not configured'}
                </span>
              </div>
            </SettingRow>
            <SettingRow label="Backend status" description="Requires Whisper, Deepgram, or another speech backend">
              <div className="flex items-center gap-2">
                <span
                  className="w-2 h-2 rounded-full"
                  style={{
                    background: speechBackendAvailable === true ? 'var(--color-success)' : 'var(--color-text-tertiary)',
                  }}
                />
                <span className="text-xs" style={{ color: 'var(--color-text-secondary)' }}>
                  {speechBackendAvailable === null ? 'Checking...'
                    : speechBackendAvailable ? 'Available'
                    : 'Not configured'}
                </span>
              </div>
            </SettingRow>
          </Section>

          {/* Data */}
          <Section title="Data">
            <SettingRow label="Conversations" description={`${conversations.length} stored`}>
              <div className="flex gap-2">
                <button
                  onClick={handleExport}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer"
                  style={{ background: 'var(--color-bg-secondary)', color: 'var(--color-text-secondary)', border: '1px solid var(--color-border)' }}
                  onMouseEnter={(e) => (e.currentTarget.style.background = 'var(--color-bg-tertiary)')}
                  onMouseLeave={(e) => (e.currentTarget.style.background = 'var(--color-bg-secondary)')}
                >
                  <Download size={12} /> Export
                </button>
                <button
                  onClick={handleImport}
                  className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer"
                  style={{ background: 'var(--color-bg-secondary)', color: 'var(--color-text-secondary)', border: '1px solid var(--color-border)' }}
                  onMouseEnter={(e) => (e.currentTarget.style.background = 'var(--color-bg-tertiary)')}
                  onMouseLeave={(e) => (e.currentTarget.style.background = 'var(--color-bg-secondary)')}
                >
                  <Upload size={12} /> Import
                </button>
              </div>
            </SettingRow>
            <SettingRow label="Clear all data" description="Permanently delete all conversations">
              <button
                onClick={handleClear}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer"
                style={{
                  color: confirmClear ? 'white' : 'var(--color-error)',
                  background: confirmClear ? 'var(--color-error)' : 'transparent',
                  border: '1px solid var(--color-error)',
                }}
                onMouseEnter={(e) => { if (!confirmClear) e.currentTarget.style.background = 'rgba(220,38,38,0.1)'; }}
                onMouseLeave={(e) => { if (!confirmClear) e.currentTarget.style.background = 'transparent'; }}
              >
                <Trash2 size={12} /> {confirmClear ? 'Click again to confirm' : 'Clear'}
              </button>
            </SettingRow>
          </Section>

          {/* About */}
          <Section title="About">
            <SettingRow label="Runtime version" description="Local Assistant (OpenJarvis)">
              <span className="text-xs font-mono" style={{ color: 'var(--color-text-secondary)' }}>
                {assistantSettings?.version || 'local'}
              </span>
            </SettingRow>
            <SettingRow label="State directory" description="Databases, credentials, and config">
              <span className="text-xs font-mono break-all" style={{ color: 'var(--color-text-secondary)' }}>
                {assistantSettings?.assistant_dir || './.assistant'}
              </span>
            </SettingRow>
            <SettingRow label="Workspace directory" description="Allowed agent workspace root">
              <span className="text-xs font-mono break-all" style={{ color: 'var(--color-text-secondary)' }}>
                {assistantSettings?.workspace_dir || './workspace'}
              </span>
            </SettingRow>
          </Section>
        </div>
      </div>
    </div>
  );
}
