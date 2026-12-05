import { create } from 'zustand';
import type {
  Conversation,
  ChatMessage,
  ContextProvenance,
  LiveEnergyMetrics,
  LogEntry,
  ModelInfo,
  MessageTelemetry,
  ResearchSearchTrace,
  ResearchSource,
  SavingsData,
  ServerInfo,
  StreamState,
  ToolCallInfo,
  TokenUsage,
} from '../types';
import type { ManagedAgent, ServerConversation, ServerConversationMessage } from './api';
import type { SyncStatus } from '../types/connectors';
import {
  apiFetch,
  listServerConversations,
  createServerConversation,
  getServerConversation,
  patchServerConversation,
  deleteServerConversation,
  appendServerMessage,
} from './api';
import { isNonChatModel } from './model-capabilities';
import { splitThinkTags } from './message-text';
import { serializeToolCallArguments } from './tool-call';

function mapServerMessage(m: ServerConversationMessage): ChatMessage {
  const parsed = splitThinkTags(m.content || '');
  return {
    id: m.id,
    role: m.role,
    content: m.content,
    reasoning: parsed.reasoning || undefined,
    timestamp: (m.created_at || 0) * 1000,
    context: m.context ?? undefined,
    telemetry:
      m.model_id || m.tok_per_sec || m.latency_ms
        ? {
          model_id: m.model_id || undefined,
          tokens_per_sec: m.tok_per_sec ?? undefined,
          total_ms: m.latency_ms ?? undefined,
        }
        : undefined,
  };
}

function mergeChatMessage(existing: ChatMessage | undefined, incoming: ChatMessage): ChatMessage {
  if (!existing) return incoming;
  return {
    ...existing,
    ...incoming,
    reasoning: incoming.reasoning || existing.reasoning,
    toolCalls: existing.toolCalls ?? incoming.toolCalls,
    usage: existing.usage ?? incoming.usage,
    audio: existing.audio ?? incoming.audio,
    researchTraces: existing.researchTraces ?? incoming.researchTraces,
    researchSources: existing.researchSources ?? incoming.researchSources,
    telemetry:
      existing.telemetry || incoming.telemetry
        ? { ...existing.telemetry, ...incoming.telemetry }
        : undefined,
  };
}

function mapServerConversation(c: ServerConversation): Conversation {
  return {
    id: c.id,
    title: c.title,
    createdAt: (c.created_at || 0) * 1000,
    updatedAt: (c.updated_at || 0) * 1000,
    model: c.model_id || '',
    messages: (c.messages ?? []).map(mapServerMessage),
    memoryEnabled: c.memory_enabled,
    source: c.source,
    externalChatId: c.external_chat_id,
    telegramActive: c.telegram_active,
    lastExtractedMsgId: c.last_extracted_msg_id,
    lastPromptedMsgId: c.last_prompted_msg_id,
    lastPromptedAt: c.last_prompted_at,
  };
}

export interface CachedConnector {
  connector_id: string;
  display_name: string;
  connected: boolean;
  chunks: number;
  auth_type: string;
}

export interface AgentEvent {
  type: string;
  timestamp: number;
  data: Record<string, unknown>;
}

// ── localStorage persistence ──────────────────────────────────────────

const CONVERSATIONS_KEY = 'openjarvis-conversations';
const SETTINGS_KEY = 'openjarvis-settings';
const pendingServerCreations = new Map<string, Promise<unknown>>();

interface ConversationStore {
  version: 1;
  conversations: Record<string, Conversation>;
  activeId: string | null;
}

function generateId(): string {
  return Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
}

function loadConversations(): ConversationStore {
  try {
    const raw = localStorage.getItem(CONVERSATIONS_KEY);
    if (!raw) return { version: 1, conversations: {}, activeId: null };
    const parsed = JSON.parse(raw);
    if (parsed.version === 1) {
      let repaired = false;
      for (const conversation of Object.values(parsed.conversations ?? {}) as Conversation[]) {
        for (const message of conversation.messages ?? []) {
          for (const toolCall of message.toolCalls ?? []) {
            const argumentsText = serializeToolCallArguments(toolCall.arguments);
            if (argumentsText !== toolCall.arguments) {
              toolCall.arguments = argumentsText;
              repaired = true;
            }
          }
        }
      }
      if (repaired) {
        try {
          localStorage.setItem(CONVERSATIONS_KEY, JSON.stringify(parsed));
        } catch {
          // Keep the repaired conversations usable in memory when storage is
          // read-only or full. A failed best-effort writeback must not make
          // otherwise readable conversation history disappear from the UI.
        }
      }
      return parsed;
    }
    return { version: 1, conversations: {}, activeId: null };
  } catch {
    return { version: 1, conversations: {}, activeId: null };
  }
}

function saveConversations(store: ConversationStore): void {
  localStorage.setItem(CONVERSATIONS_KEY, JSON.stringify(store));
}

export type ThemeMode = 'light' | 'dark' | 'system';

interface Settings {
  theme: ThemeMode;
  apiUrl: string;
  // Local server API key (OPENJARVIS_API_KEY). Sent as a Bearer token on
  // /v1 + /api requests so a key-protected `jarvis serve` doesn't 401 the
  // frontend (#266). Empty = no auth header (keyless local default).
  apiKey: string;
  fontSize: 'small' | 'default' | 'large';
  defaultModel: string;
  defaultAgent: string;
  temperature: number;
  maxTokens: number;
  speechEnabled: boolean;
  voiceOutputEnabled: boolean;
  voiceAutoplay: boolean;
  // IANA time zone for dates in answers; '' = this device's zone.
  timeZone: string;
}

function loadSettings(): Settings {
  const defaults: Settings = {
    theme: 'system',
    apiUrl: '',
    apiKey: '',
    fontSize: 'default',
    defaultModel: '',
    defaultAgent: '',
    temperature: 0.7,
    maxTokens: 4096,
    speechEnabled: false,
    voiceOutputEnabled: false,
    voiceAutoplay: false,
    timeZone: '',
  };
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (!raw) return defaults;
    return { ...defaults, ...JSON.parse(raw) };
  } catch {
    return defaults;
  }
}

function saveSettings(settings: Settings): void {
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
}

// ── Store ─────────────────────────────────────────────────────────────

const INITIAL_STREAM: StreamState = {
  conversationId: null,
  isStreaming: false,
  phase: '',
  elapsedMs: 0,
  activeToolCalls: [],
  content: '',
  reasoning: '',
};

interface AppState {
  // Conversations
  conversations: Conversation[];
  activeId: string | null;
  messages: ChatMessage[];
  streamState: StreamState;

  // Models & server
  models: ModelInfo[];
  modelsLoading: boolean;
  selectedModel: string;
  serverInfo: ServerInfo | null;
  savings: SavingsData | null;

  // Settings
  settings: Settings;

  // Command palette
  commandPaletteOpen: boolean;

  // Sidebar
  sidebarOpen: boolean;

  // System panel
  systemPanelOpen: boolean;

  // Actions: conversations
  loadConversations: () => void;
  syncConversationsFromServer: () => Promise<void>;
  connectConversationEvents: () => () => void;
  importOverlayConversation: () => Promise<void>;
  createConversation: (model?: string) => string;
  selectConversation: (id: string) => void;
  deleteConversation: (id: string) => void;
  loadMessages: (conversationId: string | null) => void;
  addMessage: (conversationId: string, message: ChatMessage) => void;
  updateLastAssistant: (
    conversationId: string,
    content: string,
    toolCalls?: ToolCallInfo[],
    usage?: TokenUsage,
    telemetry?: MessageTelemetry,
    audio?: { url: string },
    researchTraces?: ResearchSearchTrace[],
    researchSources?: ResearchSource[],
    reasoning?: string,
    context?: ContextProvenance,
  ) => void;
  setConversationMemoryEnabled: (conversationId: string, enabled: boolean) => void;
  setStreamState: (state: Partial<StreamState>) => void;
  resetStream: () => void;

  // Deep Research toggle
  deepResearch: boolean;
  setDeepResearch: (on: boolean) => void;

  // Actions: models & server
  setModels: (models: ModelInfo[]) => void;
  setModelsLoading: (loading: boolean) => void;
  setSelectedModel: (model: string) => void;
  setServerInfo: (info: ServerInfo | null) => void;
  setSavings: (data: SavingsData | null) => void;
  incrementSavings: (usage: TokenUsage) => void;

  // Live GPU metrics — streamed from /api/research system_metrics events.
  // When non-null, the System panel renders this instead of polled values
  // so Power (W) and Energy (kJ) update in real time during a research run.
  liveEnergy: LiveEnergyMetrics | null;
  setLiveEnergy: (data: LiveEnergyMetrics | null) => void;

  // Actions: settings
  updateSettings: (partial: Partial<Settings>) => void;

  // Actions: UI
  setCommandPaletteOpen: (open: boolean) => void;
  toggleSidebar: () => void;
  setSidebarOpen: (open: boolean) => void;
  toggleSystemPanel: () => void;
  setSystemPanelOpen: (open: boolean) => void;

  // Data sources (cached between visits to avoid empty-state flicker)
  cachedConnectors: CachedConnector[] | null;
  setCachedConnectors: (list: CachedConnector[] | null) => void;

  // Agents
  managedAgents: ManagedAgent[];
  managedAgentsLoading: boolean;
  selectedAgentId: string | null;

  // Actions: agents
  setManagedAgents: (agents: ManagedAgent[]) => void;
  setManagedAgentsLoading: (loading: boolean) => void;
  setSelectedAgentId: (id: string | null) => void;

  // Agent events (live stream)
  agentEvents: AgentEvent[];
  addAgentEvent: (event: AgentEvent) => void;
  clearAgentEvents: () => void;

  // Logs
  logEntries: LogEntry[];
  addLogEntry: (entry: LogEntry) => void;
  clearLogs: () => void;

  // Model loading
  modelLoading: boolean;
  setModelLoading: (loading: boolean) => void;

  // Connector indexing progress (SSE indexing_progress)
  indexingProgress: Record<string, SyncStatus>;
}

export const useAppStore = create<AppState>((set, get) => {
  const initial = loadConversations();
  const convList = Object.values(initial.conversations).sort(
    (a, b) => b.updatedAt - a.updatedAt,
  );

  return {
    conversations: convList,
    activeId: initial.activeId,
    messages:
      initial.activeId && initial.conversations[initial.activeId]
        ? initial.conversations[initial.activeId].messages
        : [],
    streamState: INITIAL_STREAM,
    indexingProgress: {},

    models: [],
    modelsLoading: true,
    selectedModel: '',
    serverInfo: null,
    savings: null,

    settings: loadSettings(),

    commandPaletteOpen: false,
    sidebarOpen: true,
    systemPanelOpen: true,

    // ── Conversations ───────────────────────────────────────────────

    loadConversations: () => {
      const store = loadConversations();
      set({
        conversations: Object.values(store.conversations).sort(
          (a, b) => b.updatedAt - a.updatedAt,
        ),
        activeId: store.activeId,
      });
    },

    syncConversationsFromServer: async () => {
      try {
        // Clear legacy localStorage conversations once on first server-backed load
        const migKey = 'openjarvis-conversations-migrated-v1';
        if (typeof localStorage !== 'undefined' && !localStorage.getItem(migKey)) {
          localStorage.removeItem(CONVERSATIONS_KEY);
          localStorage.setItem(migKey, '1');
        }
        const serverList = await listServerConversations(100);
        const mapped = serverList.map(mapServerConversation);
        const curActive = get().activeId;
        const activeExists = curActive && mapped.some((c) => c.id === curActive);
        const nextActive = activeExists ? curActive : (mapped[0]?.id ?? null);

        // Keep local cache aligned with server list
        const nextRecord: Record<string, Conversation> = {};
        for (const c of mapped) nextRecord[c.id] = c;
        saveConversations({ version: 1, conversations: nextRecord, activeId: nextActive });
        set({ conversations: mapped, activeId: nextActive });

        if (nextActive) {
          const full = await getServerConversation(nextActive);
          const fullConv = mapServerConversation(full);
          nextRecord[fullConv.id] = fullConv;
          saveConversations({ version: 1, conversations: nextRecord, activeId: nextActive });
          set({
            messages: fullConv.messages,
            conversations: mapped.map((c) => (c.id === fullConv.id ? fullConv : c)),
          });
          if (fullConv.model && !isNonChatModel(fullConv.model)) {
            set({ selectedModel: fullConv.model });
          }
        } else {
          set({ messages: [] });
        }
      } catch {
        // Server offline — keep current state
      }
    },

    connectConversationEvents: () => {
      if (typeof fetch === 'undefined' || typeof AbortController === 'undefined') {
        return () => { };
      }

      let stopped = false;
      let activeController: AbortController | null = null;
      let retryTimer: ReturnType<typeof setTimeout> | null = null;
      let needsResync = false;

      const refreshActiveAndList = () => {
        get().syncConversationsFromServer().catch(() => { });
      };

      const dispatchEvent = (evType: string, rawData: string) => {
        if (evType === 'message_streaming') {
          try {
            const data = JSON.parse(rawData);
            const cid = data.conversation_id as string | undefined;
            const streamMsgId = (data.message_id as string | undefined) || (cid ? `stream-${cid}` : undefined);
            const convMeta = data.conversation as ServerConversation | undefined;
            if (!cid || !streamMsgId) return;

            const content = typeof data.content === 'string' ? data.content : '';
            const reasoning = typeof data.reasoning === 'string' ? data.reasoning : '';
            const status = typeof data.status === 'string' ? data.status : 'streaming';
            const now = Date.now();
            const streamingMsg: ChatMessage = {
              id: streamMsgId,
              role: 'assistant',
              content,
              reasoning: reasoning || undefined,
              timestamp: now,
            };

            const upsertStreaming = (list: ChatMessage[]): ChatMessage[] => {
              const existingIdx = list.findIndex((m) => m.id === streamMsgId);
              if (existingIdx >= 0) {
                const next = [...list];
                next[existingIdx] = { ...next[existingIdx], ...streamingMsg, timestamp: next[existingIdx].timestamp };
                return next;
              }
              return [...list, streamingMsg];
            };

            const state = get();
            const updatedConvs = [...state.conversations];
            const idx = updatedConvs.findIndex((c) => c.id === cid);
            if (idx >= 0) {
              const existing = updatedConvs[idx];
              updatedConvs[idx] = {
                ...existing,
                ...(convMeta
                  ? mapServerConversation(convMeta)
                  : { updatedAt: Math.max(existing.updatedAt, now) }),
                messages: upsertStreaming(existing.messages),
              };
            } else if (convMeta) {
              updatedConvs.unshift({
                ...mapServerConversation(convMeta),
                messages: [streamingMsg],
              });
            }
            updatedConvs.sort((a, b) => b.updatedAt - a.updatedAt);

            if (state.activeId === cid) {
              const isStillStreaming = status === 'streaming';
              set({
                conversations: updatedConvs,
                messages: upsertStreaming(state.messages),
                streamState: isStillStreaming
                  ? {
                      ...state.streamState,
                      conversationId: cid,
                      isStreaming: true,
                      phase: '',
                      content,
                      reasoning,
                    }
                  : { ...INITIAL_STREAM },
              });
            } else {
              set({ conversations: updatedConvs });
            }
          } catch {
            // ignore malformed SSE frame
          }
          return;
        }

        if (evType === 'message_created') {
          try {
            const data = JSON.parse(rawData);
            const cid = data.conversation_id as string | undefined;
            const msg = data.message as ServerConversationMessage | undefined;
            const convMeta = data.conversation as ServerConversation | undefined;
            const replacesId = data.replaces_message_id as string | undefined;
            if (!cid || !msg) return;

            const mappedMsg = mapServerMessage(msg);
            const mergeCreated = (list: ChatMessage[]): ChatMessage[] => {
              const already = list.some((m) => m.id === mappedMsg.id);
              if (already) {
                return list.map((m) =>
                  m.id === mappedMsg.id ? mergeChatMessage(m, mappedMsg) : m,
                );
              }
              if (replacesId && list.some((m) => m.id === replacesId)) {
                return list.map((m) =>
                  m.id === replacesId ? mergeChatMessage(m, mappedMsg) : m,
                );
              }
              return [...list, mappedMsg];
            };

            const state = get();
            const updatedConvs = [...state.conversations];
            const idx = updatedConvs.findIndex((c) => c.id === cid);
            if (idx >= 0) {
              const existing = updatedConvs[idx];
              updatedConvs[idx] = {
                ...existing,
                ...(convMeta
                  ? mapServerConversation(convMeta)
                  : { updatedAt: Math.max(existing.updatedAt, mappedMsg.timestamp) }),
                messages: mergeCreated(existing.messages),
              };
            } else if (convMeta) {
              updatedConvs.unshift({
                ...mapServerConversation(convMeta),
                messages: [mappedMsg],
              });
            }
            updatedConvs.sort((a, b) => b.updatedAt - a.updatedAt);

            if (state.activeId === cid) {
              const shouldClearStream =
                mappedMsg.role === 'assistant' && state.streamState.conversationId === cid;
              set({
                conversations: updatedConvs,
                messages: mergeCreated(state.messages),
                ...(shouldClearStream ? { streamState: { ...INITIAL_STREAM } } : {}),
              });
            } else {
              set({ conversations: updatedConvs });
            }
          } catch {
            // ignore malformed SSE frame
          }
          return;
        }

        if (evType === 'conversation_updated' || evType === 'extraction_completed') {
          refreshActiveAndList();
          return;
        }

        if (evType === 'conversation_deleted') {
          try {
            const data = JSON.parse(rawData);
            const cid = data.conversation_id as string | undefined;
            if (!cid) return;
            const next = get().conversations.filter((c) => c.id !== cid);
            const activeId = get().activeId === cid ? (next[0]?.id ?? null) : get().activeId;
            set({ conversations: next, activeId });
          } catch {
            // ignore
          }
          return;
        }

        if (evType === 'indexing_progress') {
          try {
            const data = JSON.parse(rawData) as Partial<SyncStatus> & {
              connector_id?: string;
              processed_chunks?: number;
              total_chunks?: number;
            };
            const cid = data.connector_id;
            if (!cid) return;
            set((state) => {
              const prev = state.indexingProgress[cid];
              return {
                indexingProgress: {
                  ...state.indexingProgress,
                  [cid]: {
                    state: (data.state as SyncStatus['state']) ?? prev?.state ?? 'syncing',
                    items_synced: data.items_synced ?? data.processed_chunks ?? prev?.items_synced ?? 0,
                    items_total: data.items_total ?? data.total_chunks ?? prev?.items_total ?? 0,
                    new_items_synced: data.new_items_synced ?? prev?.new_items_synced ?? null,
                    last_sync: data.last_sync ?? prev?.last_sync ?? null,
                    oldest_item_date: data.oldest_item_date ?? prev?.oldest_item_date ?? null,
                    error: data.error !== undefined ? data.error : (prev?.error ?? null),
                  },
                },
              };
            });
          } catch {
            // ignore malformed SSE frame
          }
        }
      };

      const consumeFrames = (chunkBuffer: string): string => {
        const normalized = chunkBuffer.replace(/\r\n/g, '\n');
        let rest = normalized;
        let sepIdx = rest.indexOf('\n\n');
        while (sepIdx >= 0) {
          const rawFrame = rest.slice(0, sepIdx);
          rest = rest.slice(sepIdx + 2);
          let evType = 'message';
          const dataLines: string[] = [];
          for (const line of rawFrame.split('\n')) {
            if (!line || line.startsWith(':')) continue;
            if (line.startsWith('event:')) {
              evType = line.slice(6).trim() || 'message';
            } else if (line.startsWith('data:')) {
              dataLines.push(line.slice(5).trimStart());
            }
          }
          if (dataLines.length > 0) {
            dispatchEvent(evType, dataLines.join('\n'));
          }
          sepIdx = rest.indexOf('\n\n');
        }
        return rest;
      };

      const waitDelay = (ms: number, signal: AbortSignal) =>
        new Promise<void>((resolve) => {
          if (stopped || signal.aborted) {
            resolve();
            return;
          }
          const onAbort = () => {
            if (retryTimer !== null) clearTimeout(retryTimer);
            resolve();
          };
          signal.addEventListener('abort', onAbort, { once: true });
          retryTimer = setTimeout(() => {
            signal.removeEventListener('abort', onAbort);
            resolve();
          }, ms);
        });

      const pump = async () => {
        let retryMs = 1500;
        while (!stopped) {
          const controller = new AbortController();
          activeController = controller;
          try {
            const res = await apiFetch('/v1/conversations/events', {
              headers: { Accept: 'text/event-stream' },
              signal: controller.signal,
            });
            if (!res.ok || !res.body) {
              needsResync = true;
              throw new Error(`SSE HTTP ${res.status}`);
            }
            if (needsResync) {
              needsResync = false;
              refreshActiveAndList();
            }
            retryMs = 1500;

            const reader = res.body.getReader();
            const onStreamAbort = () => {
              void reader.cancel().catch(() => { });
            };
            controller.signal.addEventListener('abort', onStreamAbort, { once: true });
            const decoder = new TextDecoder();
            let buffer = '';
            try {
              while (!stopped) {
                const { value, done } = await reader.read();
                if (done) break;
                buffer = consumeFrames(buffer + decoder.decode(value, { stream: true }));
              }
              buffer = consumeFrames(buffer + decoder.decode());
            } finally {
              controller.signal.removeEventListener('abort', onStreamAbort);
            }
            if (!stopped) needsResync = true;
          } catch {
            if (stopped) break;
            needsResync = true;
            await waitDelay(retryMs, controller.signal);
            retryMs = Math.min(retryMs * 2, 15000);
          }
        }
      };

      const onAuthUpdated = () => {
        if (stopped) return;
        needsResync = true;
        activeController?.abort();
      };
      if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
        window.addEventListener('openjarvis-auth-updated', onAuthUpdated);
      }

      void pump();

      return () => {
        stopped = true;
        if (retryTimer !== null) clearTimeout(retryTimer);
        activeController?.abort();
        if (typeof window !== 'undefined' && typeof window.removeEventListener === 'function') {
          window.removeEventListener('openjarvis-auth-updated', onAuthUpdated);
        }
      };
    },

    importOverlayConversation: async () => {
      try {
        const { invoke } = await import('@tauri-apps/api/core');
        const raw = await invoke<string>('get_overlay_conversation');
        if (!raw || raw === '[]') return;
        const overlay = JSON.parse(raw);
        if (!overlay.id || !overlay.messages?.length) return;
        const store = loadConversations();
        const existing = store.conversations[overlay.id];
        // Only update if the overlay has newer/more messages
        if (existing && existing.messages.length >= overlay.messages.length) return;
        store.conversations[overlay.id] = {
          id: overlay.id,
          title: overlay.title || 'Overlay chat',
          createdAt: overlay.createdAt || Date.now(),
          updatedAt: overlay.updatedAt || Date.now(),
          model: overlay.model || 'default',
          messages: overlay.messages,
        };
        saveConversations(store);
        set({
          conversations: Object.values(store.conversations).sort(
            (a, b) => b.updatedAt - a.updatedAt,
          ),
        });
      } catch {
        // Overlay command unavailable (non-Tauri or no overlay data)
      }
    },

    createConversation: (model?: string) => {
      const store = loadConversations();
      const conv: Conversation = {
        id: generateId(),
        title: 'New chat',
        createdAt: Date.now(),
        updatedAt: Date.now(),
        model: model || get().selectedModel || 'default',
        messages: [],
      };
      store.conversations[conv.id] = conv;
      store.activeId = conv.id;
      saveConversations(store);
      set({
        conversations: Object.values(store.conversations).sort(
          (a, b) => b.updatedAt - a.updatedAt,
        ),
        activeId: conv.id,
        messages: [],
      });
      const creation = createServerConversation({
        id: conv.id,
        title: conv.title,
        model_id: conv.model,
        memory_enabled: conv.memoryEnabled ?? true,
      })
        .catch(() => { })
        .finally(() => {
          pendingServerCreations.delete(conv.id);
        });
      pendingServerCreations.set(conv.id, creation);
      return conv.id;
    },

    selectConversation: (id: string) => {
      const store = loadConversations();
      store.activeId = id;
      saveConversations(store);
      const conv = store.conversations[id] ?? get().conversations.find((c) => c.id === id);
      set({
        activeId: id,
        messages: conv ? conv.messages : [],
        ...(conv?.model && !isNonChatModel(conv.model) ? { selectedModel: conv.model } : {}),
      });
      getServerConversation(id)
        .then((full) => {
          if (get().activeId !== id) return;
          const mapped = mapServerConversation(full);
          set((s) => ({
            messages: mapped.messages,
            conversations: s.conversations.map((c) => (c.id === id ? mapped : c)),
            ...(mapped.model && !isNonChatModel(mapped.model) ? { selectedModel: mapped.model } : {}),
          }));
        })
        .catch(() => { });
    },

    deleteConversation: (id: string) => {
      const streamState = get().streamState;
      if (streamState.isStreaming && streamState.conversationId === id) return;

      const store = loadConversations();
      delete store.conversations[id];
      if (store.activeId === id) {
        const remaining = Object.keys(store.conversations);
        store.activeId = remaining.length > 0 ? remaining[0] : null;
      }
      saveConversations(store);
      const convList = Object.values(store.conversations).sort(
        (a, b) => b.updatedAt - a.updatedAt,
      );
      const activeConv = store.activeId
        ? store.conversations[store.activeId]
        : null;
      set({
        conversations: convList,
        activeId: store.activeId,
        messages: activeConv ? activeConv.messages : [],
      });
      deleteServerConversation(id).catch(() => { });
    },

    loadMessages: (conversationId: string | null) => {
      if (!conversationId) {
        set({ messages: [] });
        return;
      }
      const store = loadConversations();
      const conv = store.conversations[conversationId];
      set({ messages: conv ? conv.messages : [] });
    },

    addMessage: (conversationId: string, message: ChatMessage) => {
      const store = loadConversations();
      let conv = store.conversations[conversationId];
      if (!conv) {
        const memConv = get().conversations.find((c) => c.id === conversationId);
        if (!memConv) return;
        conv = { ...memConv, messages: [...memConv.messages] };
        store.conversations[conversationId] = conv;
      }
      if (!conv.messages.some((m) => m.id === message.id)) {
        conv.messages.push(message);
      }
      conv.updatedAt = Date.now();
      if (message.role === 'user' && conv.title === 'New chat') {
        conv.title =
          message.content.slice(0, 50) +
          (message.content.length > 50 ? '...' : '');
      }
      saveConversations(store);
      const conversations = Object.values(store.conversations).sort(
        (a, b) => b.updatedAt - a.updatedAt,
      );
      if (get().activeId === conversationId) {
        set({ messages: [...conv.messages], conversations });
      } else {
        set({ conversations });
      }
      if (message.role === 'user' && message.content.trim()) {
        const pending = pendingServerCreations.get(conversationId) ?? Promise.resolve();
        pending
          .then(() =>
            appendServerMessage(conversationId, {
              id: message.id,
              role: 'user',
              content: message.content,
              model_id: get().selectedModel || '',
              mirror_to_telegram: true,
            }),
          )
          .catch(() => { });
      }
    },

    updateLastAssistant: (
      conversationId: string,
      content: string,
      toolCalls?: ToolCallInfo[],
      usage?: TokenUsage,
      telemetry?: MessageTelemetry,
      audio?: { url: string },
      researchTraces?: ResearchSearchTrace[],
      researchSources?: ResearchSource[],
      reasoning?: string,
      context?: ContextProvenance,
    ) => {
      const store = loadConversations();
      let conv = store.conversations[conversationId];
      if (!conv) {
        const memConv = get().conversations.find((c) => c.id === conversationId);
        if (!memConv) return;
        conv = { ...memConv, messages: [...memConv.messages] };
        store.conversations[conversationId] = conv;
      }
      const lastMsg = conv.messages[conv.messages.length - 1];
      if (lastMsg && lastMsg.role === 'assistant') {
        lastMsg.content = content;
        if (reasoning !== undefined) lastMsg.reasoning = reasoning;
        if (toolCalls) lastMsg.toolCalls = toolCalls;
        if (usage) lastMsg.usage = usage;
        if (telemetry) lastMsg.telemetry = telemetry;
        if (audio) lastMsg.audio = audio;
        if (researchTraces) lastMsg.researchTraces = researchTraces;
        if (researchSources) lastMsg.researchSources = researchSources;
        if (context) lastMsg.context = context;
        conv.updatedAt = Date.now();
        saveConversations(store);
        if (get().activeId === conversationId) {
          set({ messages: [...conv.messages] });
        }
      }
    },

    setConversationMemoryEnabled: (conversationId: string, enabled: boolean) => {
      const store = loadConversations();
      const conv = store.conversations[conversationId];
      if (!conv) return;
      conv.memoryEnabled = enabled;
      conv.updatedAt = Date.now();
      saveConversations(store);
      set({
        conversations: Object.values(store.conversations).sort(
          (a, b) => b.updatedAt - a.updatedAt,
        ),
      });
      patchServerConversation(conversationId, { memory_enabled: enabled }).catch(() => { });
    },

    setStreamState: (partial: Partial<StreamState>) => {
      set((s) => ({ streamState: { ...s.streamState, ...partial } }));
    },

    resetStream: () => {
      set({ streamState: INITIAL_STREAM });
    },

    // ── Deep Research ─────────────────────────────────────────────
    deepResearch: false,
    setDeepResearch: (on: boolean) => set({ deepResearch: on }),

    // ── Models & server ────────────────────────────────────────────

    setModels: (models: ModelInfo[]) =>
      set((state) => {
        // Engines like Ollama and NVIDIA NIM can advertise embedders and
        // non-chat models (e.g. starcoder2, gliner2-pii, guardrails) in the
        // same catalog as chat models. Auto-picking them fails on chat
        // completions with HTTP 400/404/422. Prefer a real chat model.
        const chatModels = models.filter((m) => !isNonChatModel(m.id));
        const preferred =
          (state.settings.defaultModel &&
            chatModels.some((m) => m.id === state.settings.defaultModel) &&
            state.settings.defaultModel) ||
          chatModels[0]?.id ||
          models.find((m) => !isNonChatModel(m.id))?.id ||
          '';

        const currentIsBad =
          !!state.selectedModel && isNonChatModel(state.selectedModel);
        const currentMissing =
          !!state.selectedModel &&
          !models.some((m) => m.id === state.selectedModel);

        if (!state.selectedModel || currentIsBad || currentMissing) {
          // Prefer a real chat model. If none exist, clear a bad/missing
          // selection rather than keeping an embed-only id that 400s on chat.
          return {
            models,
            selectedModel: preferred,
          };
        }
        return { models };
      }),
    setModelsLoading: (loading: boolean) => set({ modelsLoading: loading }),
    setSelectedModel: (model: string) => {
      set({ selectedModel: model });
      const activeId = get().activeId;
      if (activeId && model) {
        const store = loadConversations();
        if (store.conversations[activeId]) {
          store.conversations[activeId].model = model;
          saveConversations(store);
        }
        set((s) => ({
          conversations: s.conversations.map((c) =>
            c.id === activeId ? { ...c, model } : c,
          ),
        }));
        const pending = pendingServerCreations.get(activeId) ?? Promise.resolve();
        pending.then(() => patchServerConversation(activeId, { model_id: model })).catch(() => { });
      }
    },
    setServerInfo: (info: ServerInfo | null) => set({ serverInfo: info }),
    setSavings: (data: SavingsData | null) => set({ savings: data }),
    incrementSavings: (usage: TokenUsage) => {
      const cur = get().savings;
      const prompt = usage.prompt_tokens ?? 0;
      const completion = usage.completion_tokens ?? 0;
      const total = usage.total_tokens ?? prompt + completion;
      set({
        savings: {
          total_calls: (cur?.total_calls ?? 0) + 1,
          total_prompt_tokens: (cur?.total_prompt_tokens ?? 0) + prompt,
          total_completion_tokens: (cur?.total_completion_tokens ?? 0) + completion,
          total_tokens: (cur?.total_tokens ?? 0) + total,
          local_cost: cur?.local_cost ?? 0,
          per_provider: cur?.per_provider ?? [],
          token_counting_version: cur?.token_counting_version,
        },
      });
    },

    liveEnergy: null,
    setLiveEnergy: (data: LiveEnergyMetrics | null) => set({ liveEnergy: data }),

    cachedConnectors: null,
    setCachedConnectors: (list) => set({ cachedConnectors: list }),

    // ── Settings ───────────────────────────────────────────────────

    updateSettings: (partial: Partial<Settings>) => {
      const updated = { ...get().settings, ...partial };
      saveSettings(updated);
      set({ settings: updated });
    },

    // ── UI ──────────────────────────────────────────────────────────

    setCommandPaletteOpen: (open: boolean) => set({ commandPaletteOpen: open }),
    toggleSidebar: () => set((s) => ({ sidebarOpen: !s.sidebarOpen })),
    setSidebarOpen: (open: boolean) => set({ sidebarOpen: open }),
    toggleSystemPanel: () => set((s) => ({ systemPanelOpen: !s.systemPanelOpen })),
    setSystemPanelOpen: (open: boolean) => set({ systemPanelOpen: open }),

    // ── Agents ─────────────────────────────────────────────────────

    managedAgents: [],
    managedAgentsLoading: false,
    selectedAgentId: null,

    setManagedAgents: (agents) => set({ managedAgents: agents }),
    setManagedAgentsLoading: (loading) => set({ managedAgentsLoading: loading }),
    setSelectedAgentId: (id) => set({ selectedAgentId: id }),

    agentEvents: [],
    addAgentEvent: (event) => set((s) => ({
      agentEvents: [...s.agentEvents.slice(-99), event],
    })),
    clearAgentEvents: () => set({ agentEvents: [] }),

    // ── Logs ────────────────────────────────────────────────────────
    logEntries: [],
    addLogEntry: (entry) => set((s) => ({
      logEntries: [...s.logEntries.slice(-499), entry],
    })),
    clearLogs: () => set({ logEntries: [] }),

    // ── Model loading ───────────────────────────────────────────────
    modelLoading: false,
    setModelLoading: (loading) => set({ modelLoading: loading }),
  };
});

export { generateId };
