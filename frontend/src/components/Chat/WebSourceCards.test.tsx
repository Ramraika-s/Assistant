import { renderToStaticMarkup } from 'react-dom/server';
import { describe, it, expect } from 'vitest';
import {
  WebSourceCards,
  extractWebSourcesFromToolCall,
  extractWebSourcesFromToolCalls,
} from './WebSourceCards';

describe('WebSourceCards', () => {
  it('extracts sources from metadata and falls back to parsing tool result text', () => {
    const fromMeta = extractWebSourcesFromToolCall({
      id: '1',
      tool: 'web_search',
      arguments: '{"query":"test"}',
      status: 'success',
      metadata: {
        sources: [{ title: 'Python Docs', url: 'https://docs.python.org/3/', domain: 'docs.python.org' }],
      },
    });
    expect(fromMeta).toHaveLength(1);
    expect(fromMeta[0].title).toBe('Python Docs');

    const fromResult = extractWebSourcesFromToolCall({
      id: '2',
      tool: 'web_search',
      arguments: '{"query":"test"}',
      status: 'success',
      result: '### 1. FastAPI Guide\nSource: https://fastapi.tiangolo.com/\nSummary: Great framework',
    });
    expect(fromResult).toHaveLength(1);
    expect(fromResult[0].url).toBe('https://fastapi.tiangolo.com/');

    const fromFetch = extractWebSourcesFromToolCall({
      id: '3',
      tool: 'web_fetch',
      arguments: '{"url":"https://example.org/doc"}',
      status: 'success',
      result: '<untrusted_web_content_deadbeef1234 url="https://example.org/doc" title="Example Doc">\nBody\n</untrusted_web_content_deadbeef1234>',
    });
    expect(fromFetch).toHaveLength(1);
    expect(fromFetch[0].title).toBe('Example Doc');

    // Deduplicates across tool calls
    const combined = extractWebSourcesFromToolCalls([
      {
        id: 'a',
        tool: 'web_search',
        arguments: '{}',
        status: 'success',
        metadata: { sources: [{ title: 'Python Docs', url: 'https://docs.python.org/3/' }] },
      },
      {
        id: 'b',
        tool: 'web_fetch',
        arguments: '{}',
        status: 'success',
        metadata: { sources: [{ title: 'Python Docs', url: 'https://docs.python.org/3/' }] },
      },
    ]);
    expect(combined).toHaveLength(1);
  });

  it('renders source cards with Save to KB buttons', () => {
    const html = renderToStaticMarkup(
      <WebSourceCards
        sources={[
          { title: 'Python Docs', url: 'https://docs.python.org/3/', domain: 'docs.python.org' },
          { title: 'FastAPI', url: 'https://fastapi.tiangolo.com/', domain: 'fastapi.tiangolo.com' },
        ]}
      />,
    );
    expect(html).toContain('Web Sources (2)');
    expect(html).toContain('Python Docs');
    expect(html).toContain('docs.python.org');
    expect(html).toContain('Save to KB');
  });
});
