import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';

vi.mock('./SpeakMessageButton', () => ({ SpeakMessageButton: () => null }));
vi.mock('./XRayFooter', () => ({ XRayFooter: () => null }));

import { MessageBubble } from './MessageBubble';
import { splitThinkTags, stripThinkTags } from '../../lib/message-text';
import type { ChatMessage } from '../../types';

function render(message: Partial<ChatMessage>, isLive = false) {
  return renderToStaticMarkup(
    <MessageBubble
      message={{ id: 'm1', timestamp: 0, ...message } as ChatMessage}
      isLive={isLive}
    />,
  );
}

describe('message text direction', () => {
  it('lets each assistant block pick its own direction', () => {
    const html = render({
      role: 'assistant',
      content: 'آخر إيميل من **Meta for Business**.\n\n- **المحتوى:** إيصال\n\n```\ncode\n```',
    });

    expect(html).toMatch(/<p dir="auto">آخر إيميل/);
    expect(html).toMatch(/<ul dir="auto">/);
    expect(html).toMatch(/<li dir="auto">/);
    expect(html).not.toMatch(/<pre[^>]*dir=/);
  });

  it('lets the user bubble pick its direction', () => {
    expect(render({ role: 'user', content: 'إيه آخر إيميل عندي؟' })).toContain('dir="auto"');
  });

  it('keeps code left-to-right inside a right-to-left blockquote', () => {
    const html = render({
      role: 'assistant',
      content: '> فقرة عربية\n>\n> ```js\n> const value = 1;\n> ```',
    });

    expect(html).toMatch(/<blockquote dir="auto">/);
    expect(html).toMatch(/<blockquote dir="auto">[\s\S]*<div[^>]*dir="ltr"/);
    expect(html.replace(/<[^>]*>/g, '')).toContain('const value = 1;');
  });

  it('lets mixed-language table cells choose their direction independently', () => {
    const html = render({
      role: 'assistant',
      content: '| العنوان | Name |\n| --- | --- |\n| محتوى | English |',
    });

    expect(html).toContain('<th dir="auto">العنوان</th>');
    expect(html).toContain('<th dir="auto">Name</th>');
    expect(html).toContain('<td dir="auto">محتوى</td>');
    expect(html).toContain('<td dir="auto">English</td>');
  });
});

describe('think tag dropdown rendering', () => {
  it('extracts closed and streaming <think> blocks cleanly via splitThinkTags', () => {
    expect(splitThinkTags('<think>step 1\nstep 2</think>\nFinal answer')).toEqual({
      reasoning: 'step 1\nstep 2',
      content: 'Final answer',
      isThinking: false,
    });
    expect(splitThinkTags('<think>thinking live')).toEqual({
      reasoning: 'thinking live',
      content: '',
      isThinking: true,
    });
    expect(stripThinkTags('<think>hidden thought</think>\nVisible reply')).toBe('Visible reply');
  });

  it('renders a collapsible Thought process dropdown for inline <think> tags', () => {
    const html = render({
      role: 'assistant',
      content: '<think>Consider options A and B.</think>\n\nOption B wins.',
    });

    expect(html).toContain('Thought process');
    expect(html).toContain('Option B wins.');
    expect(html).not.toContain('&lt;think&gt;');
  });

  it('renders Thinking... status while streaming inside an open <think> tag', () => {
    const html = render(
      {
        role: 'assistant',
        content: '<think>Working through step 1',
      },
      true,
    );

    expect(html).toContain('Thinking...');
  });
});
