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
  listServerConversations,
  createServerConversation,
  getServerConversation,
  patchServerConversation,
  deleteServerConversation,
  appendServerMessage,
  getConversationEventsUrl,
} from './api';
import { isEmbedOnlyModel } from './model-capabilities';
import { serializeToolCallArguments } from './tool-call';

function mapServerMessage(m: ServerConversationMessage): ChatMessage {
  return {
    id: m.id,
    role: m.role,
    content: m.content,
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
          if (fullConv.model) {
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
      if (typeof EventSource === 'undefined') return () => { };
      let es: EventSource | null = null;
      let hadError = false;
      try {
        es = new EventSource(getConversationEventsUrl());
      } catch {
        return () => { };
      }

      const refreshActiveAndList = () => {
        get().syncConversationsFromServer().catch(() => { });
      };

      es.onopen = () => {
        // Reconnect resync: after sleep or server restart, pull missed Telegram messages
        if (hadError) {
          hadError = false;
          refreshActiveAndList();
        }
      };

      es.onerror = () => {
        hadError = true;
      };

      es.addEventListener('message_created', (ev: MessageEvent) => {
        try {
          const data = JSON.parse(ev.data);
          const cid = data.conversation_id as string | undefined;
          const msg = data.message as ServerConversationMessage | undefined;
          const convMeta = data.conversation as ServerConversation | undefined;
          if (!cid || !msg) return;

          const mappedMsg = mapServerMessage(msg);
          const state = get();
          let updatedConvs = [...state.conversations];
          const idx = updatedConvs.findIndex((c) => c.id === cid);
          if (idx >= 0) {
            const existing = updatedConvs[idx];
            const already = existing.messages.some((m) => m.id === mappedMsg.id);
            const nextMsgs = already ? existing.messages : [...existing.messages, mappedMsg];
            updatedConvs[idx] = {
              ...existing,
              ...(convMeta ? mapServerConversation(convMeta) : {}),
              messages: nextMsgs,
            };
          } else if (convMeta) {
            updatedConvs.unshift({
              ...mapServerConversation(convMeta),
              messages: [mappedMsg],
            });
          }
          updatedConvs.sort((a, b) => b.updatedAt - a.updatedAt);

          if (state.activeId === cid) {
            const alreadyInActive = state.messages.some((m) => m.id === mappedMsg.id);
            set({
              conversations: updatedConvs,
              messages: alreadyInActive ? state.messages : [...state.messages, mappedMsg],
            });
          } else {
            set({ conversations: updatedConvs });
          }
        } catch {
          // ignore malformed SSE frame
        }
      });

      es.addEventListener('conversation_updated', () => {
        refreshActiveAndList();
      });

      es.addEventListener('conversation_deleted', (ev: MessageEvent) => {
        try {
          const data = JSON.parse(ev.data);
          const cid = data.conversation_id as string | undefined;
          if (!cid) return;
          const next = get().conversations.filter((c) => c.id !== cid);
          const activeId = get().activeId === cid ? (next[0]?.id ?? null) : get().activeId;
          set({ conversations: next, activeId });
        } catch {
          // ignore
        }
      });

      es.addEventListener('extraction_completed', () => {
        refreshActiveAndList();
      });

      es.addEventListener('indexing_progress', (ev: MessageEvent) => {
        try {
          const data = JSON.parse(ev.data) as Partial<SyncStatus> & {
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
      });

      return () => {
        try {
          es?.close();
        } catch {
          // ignore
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
        ...(conv?.model ? { selectedModel: conv.model } : {}),
      });
      getServerConversation(id)
        .then((full) => {
          if (get().activeId !== id) return;
          const mapped = mapServerConversation(full);
          set((s) => ({
            messages: mapped.messages,
            conversations: s.conversations.map((c) => (c.id === id ? mapped : c)),
            ...(mapped.model ? { selectedModel: mapped.model } : {}),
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
        // Ollama returns embed-only models (e.g. nomic-embed-text) in the
        // same list as chat models. Auto-picking models[0] selected the
        // embedder and every chat failed with HTTP 400 "does not support
        // chat". Prefer a real chat model for selection / fallback.
        const chatModels = models.filter((m) => !isEmbedOnlyModel(m.id));
        const preferred =
          (state.settings.defaultModel &&
            chatModels.some((m) => m.id === state.settings.defaultModel) &&
            state.settings.defaultModel) ||
          chatModels[0]?.id ||
          models.find((m) => !isEmbedOnlyModel(m.id))?.id ||
          '';

        const currentIsBad =
          !!state.selectedModel && isEmbedOnlyModel(state.selectedModel);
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
