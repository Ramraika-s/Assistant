import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import type { ModelInfo } from '../types';

const mockModels: ModelInfo[] = [
  { id: 'Huihui-Qwen3.5-4B-abliterated.Q5_K_M.gguf', object: 'model', created: 0, owned_by: 'llamacpp' },
  { id: 'moonshotai/kimi-k3.1-pro', object: 'model', created: 0, owned_by: 'nim' },
  { id: 'gpt-4o', object: 'model', created: 0, owned_by: 'cloud' },
];

const mockState = {
  settings: {
    theme: 'dark' as const,
    fontSize: 'default' as const,
    timeZone: '',
    apiUrl: '',
    apiKey: '',
    temperature: 0.7,
    maxTokens: 2048,
    defaultModel: 'moonshotai/kimi-k3.1-pro',
    speechEnabled: false,
    voiceOutputEnabled: false,
    voiceAutoplay: false,
  },
  updateSettings: vi.fn(),
  conversations: [],
  serverInfo: null,
  models: mockModels,
  loadConversations: vi.fn(),
};

vi.mock('../lib/store', () => ({
  useAppStore: Object.assign(
    (selector: (s: typeof mockState) => unknown) => selector(mockState),
    { getState: () => ({ ...mockState, setSelectedModel: vi.fn(), setServerInfo: vi.fn() }) },
  ),
}));

describe('SettingsPage default model selection', () => {
  it('shows all local and cloud models in both Default model and Telegram default selectors', async () => {
    vi.stubGlobal('localStorage', { getItem: () => null });
    const { SettingsPage } = await import('./SettingsPage');
    const html = renderToStaticMarkup(<SettingsPage />);

    expect(html).toContain('aria-label="Default model"');
    expect(html).toContain('aria-label="Pinned default model for Telegram"');
    expect(html).toContain('optgroup label="Local (llama.cpp)"');
    expect(html).toContain('optgroup label="Cloud API"');
    expect(html).toContain('Huihui-Qwen3.5-4B-abliterated.Q5_K_M.gguf');
    expect(html).toContain('moonshotai/kimi-k3.1-pro');
    expect(html).toContain('gpt-4o');
    vi.unstubAllGlobals();
  });
});
