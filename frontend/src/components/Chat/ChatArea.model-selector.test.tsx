import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import type { ModelInfo } from '../../types';

const mockModels: ModelInfo[] = [
  { id: 'Huihui-Qwen3.5-4B-abliterated.Q5_K_M.gguf', object: 'model', created: 0, owned_by: 'llamacpp' },
  { id: 'nvidia/cosmos-reason2-8b', object: 'model', created: 0, owned_by: 'nim' },
];

const mockState = {
  activeId: null,
  messages: [],
  streamState: {
    conversationId: null,
    isStreaming: false,
    phase: '',
    elapsedMs: 0,
    activeToolCalls: [],
    content: '',
    reasoning: '',
  },
  systemPanelOpen: false,
  toggleSystemPanel: vi.fn(),
  selectedModel: 'Huihui-Qwen3.5-4B-abliterated.Q5_K_M.gguf',
  setSelectedModel: vi.fn(),
  models: mockModels,
  modelLoading: false,
  setModelLoading: vi.fn(),
  settings: { voiceOutputEnabled: false, voiceAutoplay: false },
};

vi.mock('react-router', () => ({
  useNavigate: () => vi.fn(),
}));
vi.mock('../../lib/store', () => ({
  useAppStore: Object.assign(
    (selector: (s: typeof mockState) => unknown) => selector(mockState),
    {
      getState: () => ({ addLogEntry: vi.fn(), ...mockState }),
      setState: vi.fn(),
    },
  ),
}));
vi.mock('./MessageBubble', () => ({ MessageBubble: () => null }));
vi.mock('./InputArea', () => ({ InputArea: () => null }));
vi.mock('./StreamingDots', () => ({ StreamingDots: () => null }));
vi.mock('../../lib/connectors-api', () => ({
  listConnectors: async () => [],
}));

describe('ChatArea model selector', () => {
  it('renders custom dark-safe Select trigger instead of native <select>', async () => {
    vi.stubGlobal('navigator', {
      platform: 'Linux',
      userAgent: 'Mozilla/5.0 (X11; Linux x86_64)',
    });
    vi.stubGlobal('localStorage', { getItem: () => null });

    const { ChatArea } = await import('./ChatArea');
    const html = renderToStaticMarkup(<ChatArea />);

    expect(html).toContain('aria-label="Active model"');
    expect(html).toContain('Huihui-Qwen3.5-4B-abliterated.Q5_K_M.gguf');
    expect(html).not.toMatch(/<select[^>]*aria-label="Active model"/);
    expect(html).not.toContain('Slack');
    vi.unstubAllGlobals();
  });
});
