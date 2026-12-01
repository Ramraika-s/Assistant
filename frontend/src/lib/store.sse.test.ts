import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

describe('connectConversationEvents authenticated SSE sync', () => {
  const fetchMock = vi.fn();

  beforeEach(() => {
    vi.resetModules();
    fetchMock.mockReset();
    vi.stubGlobal('fetch', fetchMock);
    vi.stubGlobal('localStorage', {
      getItem: (key: string) =>
        key === 'openjarvis-settings'
          ? JSON.stringify({ apiUrl: 'https://jarvis.example', apiKey: 'test-key' })
          : null,
      setItem: () => {},
      removeItem: () => {},
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('sends Bearer authorization on /v1/conversations/events and pushes Telegram messages live', async () => {
    const encoder = new TextEncoder();
    const ssePayload = [
      ': connected\n\n',
      `event: message_created\ndata: ${JSON.stringify({
        conversation_id: 'tg-conv-1',
        message: {
          id: 'msg-1',
          conversation_id: 'tg-conv-1',
          role: 'user',
          content: 'Hello from Telegram',
          model_id: 'moonshotai/kimi-k3.1-pro',
          created_at: 1700000001,
        },
        conversation: {
          id: 'tg-conv-1',
          title: 'Hello from Telegram',
          source: 'telegram',
          external_chat_id: '7316922120',
          telegram_active: true,
          model_id: 'moonshotai/kimi-k3.1-pro',
          memory_enabled: true,
          last_extracted_msg_id: '',
          last_prompted_msg_id: '',
          last_prompted_at: 1700000001,
          created_at: 1700000001,
          updated_at: 1700000002,
        },
      })}\n\n`,
    ].join('');

    let stopCalled = false;
    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(encoder.encode(ssePayload));
      },
      cancel() {
        stopCalled = true;
      },
    });

    fetchMock.mockResolvedValueOnce(
      new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      }),
    );

    const { useAppStore } = await import('./store');
    const disconnect = useAppStore.getState().connectConversationEvents();

    // Flush microtasks for async reader pump
    for (let i = 0; i < 8; i++) {
      await Promise.resolve();
    }

    expect(fetchMock).toHaveBeenCalledWith(
      'https://jarvis.example/v1/conversations/events',
      expect.objectContaining({
        headers: expect.objectContaining({
          Accept: 'text/event-stream',
          Authorization: 'Bearer test-key',
        }),
      }),
    );

    const convs = useAppStore.getState().conversations;
    expect(convs).toHaveLength(1);
    expect(convs[0].id).toBe('tg-conv-1');
    expect(convs[0].source).toBe('telegram');
    expect(convs[0].messages[0]?.content).toBe('Hello from Telegram');

    disconnect();
    await new Promise((r) => setTimeout(r, 10));
    expect(stopCalled).toBe(true);
  });

  it('streams message_streaming deltas live into the active chat and replaces cleanly on message_created', async () => {
    const encoder = new TextEncoder();
    const ssePayload = [
      `event: message_created\ndata: ${JSON.stringify({
        conversation_id: 'tg-stream-1',
        message: {
          id: 'u-1',
          conversation_id: 'tg-stream-1',
          role: 'user',
          content: 'Stream test',
          model_id: 'moonshotai/kimi-k3.1-pro',
          created_at: 1700000001,
        },
        conversation: {
          id: 'tg-stream-1',
          title: 'Stream test',
          source: 'telegram',
          external_chat_id: '7316922120',
          telegram_active: true,
          model_id: 'moonshotai/kimi-k3.1-pro',
          memory_enabled: true,
          last_extracted_msg_id: '',
          last_prompted_msg_id: '',
          last_prompted_at: 1700000001,
          created_at: 1700000001,
          updated_at: 1700000002,
        },
      })}\n\n`,
      `event: message_streaming\ndata: ${JSON.stringify({
        conversation_id: 'tg-stream-1',
        message_id: 'stream-temp-1',
        content: '<think>Planning answer',
        reasoning: 'Planning answer',
        model_id: 'moonshotai/kimi-k3.1-pro',
        status: 'streaming',
      })}\n\n`,
      `event: message_created\ndata: ${JSON.stringify({
        conversation_id: 'tg-stream-1',
        replaces_message_id: 'stream-temp-1',
        message: {
          id: 'a-final-1',
          conversation_id: 'tg-stream-1',
          role: 'assistant',
          content: '<think>Planning answer</think>\n\nFinal streamed reply',
          model_id: 'moonshotai/kimi-k3.1-pro',
          created_at: 1700000003,
        },
      })}\n\n`,
    ].join('');

    const frames = ssePayload.split('\n\n').filter(Boolean).map((f) => `${f}\n\n`);
    let frameIndex = 0;
    const stream = new ReadableStream({
      pull(controller) {
        if (frameIndex < frames.length) {
          controller.enqueue(encoder.encode(frames[frameIndex++]));
        } else {
          // Keep stream open until disconnect
        }
      },
    });

    fetchMock.mockResolvedValueOnce(
      new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      }),
    );

    const { useAppStore } = await import('./store');
    useAppStore.setState({ activeId: 'tg-stream-1', messages: [] });
    const disconnect = useAppStore.getState().connectConversationEvents();

    for (let i = 0; i < 16; i++) {
      await new Promise((r) => setTimeout(r, 2));
    }

    const msgs = useAppStore.getState().messages;
    expect(msgs).toHaveLength(2);
    expect(msgs[1].id).toBe('a-final-1');
    expect(msgs[1].content).toContain('<think>Planning answer</think>');
    expect(msgs[1].content).toContain('Final streamed reply');
    expect(useAppStore.getState().streamState.isStreaming).toBe(false);

    disconnect();
  });

  it('preserves streamed reasoning and telemetry when message_created echoes back from server', async () => {
    const encoder = new TextEncoder();
    const { formatPersistedContent } = await import('./message-text');
    const persisted = formatPersistedContent('Final answer', 'Step 1\nStep 2');
    expect(persisted).toBe('<think>Step 1\nStep 2</think>\n\nFinal answer');
    expect(formatPersistedContent(persisted, 'Step 1\nStep 2')).toBe(persisted);

    const ssePayload = `event: message_created\ndata: ${JSON.stringify({
      conversation_id: 'web-conv-1',
      message: {
        id: 'local-asst-1',
        conversation_id: 'web-conv-1',
        role: 'assistant',
        content: 'Final answer',
        model_id: 'Huihui-Qwen3.5-4B-abliterated.Q5_K_M.gguf',
        created_at: 1700000005,
        tok_per_sec: 12.5,
        latency_ms: 800,
      },
    })}\n\n`;

    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(encoder.encode(ssePayload));
      },
    });
    fetchMock.mockResolvedValueOnce(
      new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      }),
    );

    const { useAppStore } = await import('./store');
    useAppStore.setState({
      activeId: 'web-conv-1',
      conversations: [
        {
          id: 'web-conv-1',
          title: 'Web test',
          createdAt: 1700000000000,
          updatedAt: 1700000000000,
          model: 'Huihui-Qwen3.5-4B-abliterated.Q5_K_M.gguf',
          messages: [
            {
              id: 'local-asst-1',
              role: 'assistant',
              content: 'Final answer',
              reasoning: 'Step 1\nStep 2',
              timestamp: 1700000005000,
              telemetry: { ttft_ms: 250, tokens_per_sec: 12.5, total_ms: 800 },
              usage: { prompt_tokens: 10, completion_tokens: 20, total_tokens: 30 },
            },
          ],
        },
      ],
      messages: [
        {
          id: 'local-asst-1',
          role: 'assistant',
          content: 'Final answer',
          reasoning: 'Step 1\nStep 2',
          timestamp: 1700000005000,
          telemetry: { ttft_ms: 250, tokens_per_sec: 12.5, total_ms: 800 },
          usage: { prompt_tokens: 10, completion_tokens: 20, total_tokens: 30 },
        },
      ],
    });

    const disconnect = useAppStore.getState().connectConversationEvents();
    for (let i = 0; i < 10; i++) {
      await new Promise((r) => setTimeout(r, 2));
    }

    const msg = useAppStore.getState().messages[0];
    expect(msg.reasoning).toBe('Step 1\nStep 2');
    expect(msg.telemetry?.ttft_ms).toBe(250);
    expect(msg.usage?.total_tokens).toBe(30);

    disconnect();
  });
});
