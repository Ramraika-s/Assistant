import { useState } from 'react';
import { BookmarkPlus, Check, ExternalLink, Loader2, WifiOff, Globe } from 'lucide-react';
import { saveWebPageToKb } from '../../lib/api';
import type { ToolCallInfo, WebSourceItem } from '../../types';

const SOURCE_LINE_RE = /###\s*(?:\d+\.\s*)?([^\n]+)\nSource:\s*(https?:\/\/\S+)/g;
const FETCH_ATTR_RE = /<untrusted_web_content_[0-9a-f]+\b[^>]*\burl="([^"]+)"(?:[^>]*\btitle="([^"]*)")?/i;

function hostnameOf(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, '');
  } catch {
    return '';
  }
}

export function extractWebSourcesFromToolCall(toolCall: ToolCallInfo): WebSourceItem[] {
  if (toolCall.tool !== 'web_search' && toolCall.tool !== 'web_fetch') {
    return [];
  }
  const out: WebSourceItem[] = [];
  const seen = new Set<string>();

  const metaSources = (toolCall.metadata as { sources?: unknown } | undefined)?.sources;
  if (Array.isArray(metaSources)) {
    for (const raw of metaSources) {
      if (!raw || typeof raw !== 'object') continue;
      const item = raw as Record<string, unknown>;
      const url = typeof item.url === 'string' ? item.url.trim() : '';
      if (!url || !/^https?:\/\//i.test(url) || seen.has(url)) continue;
      seen.add(url);
      out.push({
        url,
        title: (typeof item.title === 'string' && item.title.trim()) || hostnameOf(url) || url,
        domain: (typeof item.domain === 'string' && item.domain.trim()) || hostnameOf(url),
        snippet: typeof item.snippet === 'string' ? item.snippet : undefined,
        published_date: typeof item.published_date === 'string' ? item.published_date : undefined,
        engine: typeof item.engine === 'string' ? item.engine : undefined,
        tier: typeof item.tier === 'string' ? item.tier : undefined,
      });
    }
  }

  // Fallback for persisted/reloaded tool calls without metadata.sources
  if (out.length === 0 && typeof toolCall.result === 'string' && toolCall.result) {
    if (toolCall.tool === 'web_search') {
      let match: RegExpExecArray | null;
      SOURCE_LINE_RE.lastIndex = 0;
      while ((match = SOURCE_LINE_RE.exec(toolCall.result)) !== null) {
        const title = match[1].trim();
        const url = match[2].trim();
        if (!url || seen.has(url)) continue;
        seen.add(url);
        out.push({ url, title: title || hostnameOf(url) || url, domain: hostnameOf(url) });
      }
    } else if (toolCall.tool === 'web_fetch') {
      const m = FETCH_ATTR_RE.exec(toolCall.result);
      if (m && m[1]) {
        const url = m[1].trim();
        const title = (m[2] || '').trim() || hostnameOf(url) || url;
        if (!seen.has(url)) {
          seen.add(url);
          out.push({ url, title, domain: hostnameOf(url) });
        }
      }
    }
  }

  return out;
}

export function extractWebSourcesFromToolCalls(toolCalls?: ToolCallInfo[]): WebSourceItem[] {
  if (!toolCalls || toolCalls.length === 0) return [];
  const all: WebSourceItem[] = [];
  const seen = new Set<string>();
  for (const tc of toolCalls) {
    for (const src of extractWebSourcesFromToolCall(tc)) {
      if (!seen.has(src.url)) {
        seen.add(src.url);
        all.push(src);
      }
    }
  }
  return all;
}

type SaveState = 'idle' | 'saving' | 'saved' | 'already_saved' | 'offline_miss' | 'error';

function SourceCard({ source }: { source: WebSourceItem }) {
  const [state, setState] = useState<SaveState>('idle');
  const [errMsg, setErrMsg] = useState('');

  const handleSave = async () => {
    if (state === 'saving' || state === 'saved' || state === 'already_saved') return;
    setState('saving');
    setErrMsg('');
    try {
      const res = await saveWebPageToKb({ url: source.url, title: source.title });
      setState(res.status === 'already_saved' ? 'already_saved' : 'saved');
    } catch (e: any) {
      if (e?.status === 409) {
        setState('offline_miss');
        setErrMsg('Offline — page not in local cache');
      } else {
        setState('error');
        setErrMsg(e?.message || 'Save failed');
      }
    }
  };

  return (
    <div
      className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-md text-xs"
      style={{
        background: 'var(--color-surface)',
        border: '1px solid var(--color-border-subtle, var(--color-border))',
      }}
    >
      <div className="min-w-0 flex items-center gap-2">
        <Globe size={11} style={{ color: 'var(--color-accent)', flexShrink: 0 }} />
        <div className="min-w-0">
          <a
            href={source.url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 font-medium hover:underline truncate max-w-[260px]"
            style={{ color: 'var(--color-text)' }}
            title={source.title}
          >
            <span className="truncate">{source.title}</span>
            <ExternalLink size={10} style={{ flexShrink: 0, opacity: 0.6 }} />
          </a>
          <div className="text-[10px] truncate" style={{ color: 'var(--color-text-tertiary)' }}>
            {source.domain || hostnameOf(source.url)}
            {errMsg ? ` · ${errMsg}` : ''}
          </div>
        </div>
      </div>

      <button
        type="button"
        onClick={() => {
          void handleSave();
        }}
        disabled={state === 'saving' || state === 'saved' || state === 'already_saved'}
        className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10.5px] font-medium shrink-0 transition-colors"
        style={{
          background:
            state === 'saved' || state === 'already_saved'
              ? 'rgba(16, 185, 129, 0.12)'
              : state === 'offline_miss'
                ? 'rgba(245, 158, 11, 0.12)'
                : 'var(--color-bg-secondary)',
          border:
            state === 'saved' || state === 'already_saved'
              ? '1px solid rgba(16, 185, 129, 0.35)'
              : state === 'offline_miss'
                ? '1px solid rgba(245, 158, 11, 0.35)'
                : '1px solid var(--color-border)',
          color:
            state === 'saved' || state === 'already_saved'
              ? '#10b981'
              : state === 'offline_miss'
                ? '#f59e0b'
                : 'var(--color-text-secondary)',
          cursor:
            state === 'saving' || state === 'saved' || state === 'already_saved'
              ? 'default'
              : 'pointer',
        }}
      >
        {state === 'saving' && <Loader2 size={10} className="animate-spin" />}
        {(state === 'saved' || state === 'already_saved') && <Check size={10} />}
        {state === 'offline_miss' && <WifiOff size={10} />}
        {(state === 'idle' || state === 'error') && <BookmarkPlus size={10} />}
        <span>
          {state === 'saving'
            ? 'Saving…'
            : state === 'saved'
              ? 'Saved to web_captures'
              : state === 'already_saved'
                ? 'Already in web_captures'
                : state === 'offline_miss'
                  ? 'Offline (uncached)'
                  : 'Save to KB'}
        </span>
      </button>
    </div>
  );
}

export function WebSourceCards({
  sources,
  compact = false,
}: {
  sources: WebSourceItem[];
  compact?: boolean;
}) {
  if (!sources || sources.length === 0) return null;
  const visible = compact ? sources.slice(0, 5) : sources.slice(0, 8);

  return (
    <div className={compact ? 'mt-1.5 space-y-1' : 'mt-2.5 space-y-1.5'}>
      {!compact && (
        <div
          className="text-[10px] font-semibold uppercase tracking-wider"
          style={{ color: 'var(--color-text-tertiary)' }}
        >
          Web Sources ({sources.length})
        </div>
      )}
      <div className="space-y-1">
        {visible.map((src) => (
          <SourceCard key={src.url} source={src} />
        ))}
      </div>
    </div>
  );
}
