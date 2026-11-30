import { useEffect, useState } from 'react';
import { Trash2, Send } from 'lucide-react';
import { useNavigate } from 'react-router';
import { useAppStore } from '../../lib/store';
import { searchServerConversations } from '../../lib/api';
import type { Conversation } from '../../types';

interface Props {
  searchQuery: string;
}

function formatRelativeTime(timestamp: number): string {
  const diff = Date.now() - timestamp;
  const minutes = Math.floor(diff / 60000);
  if (minutes < 1) return 'Just now';
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  if (days < 7) return `${days}d ago`;
  return new Date(timestamp).toLocaleDateString();
}

export function ConversationList({ searchQuery }: Props) {
  const navigate = useNavigate();
  const conversations = useAppStore((s) => s.conversations);
  const activeId = useAppStore((s) => s.activeId);
  const streamingConversationId = useAppStore((s) =>
    s.streamState.isStreaming ? s.streamState.conversationId : null,
  );
  const selectConversation = useAppStore((s) => s.selectConversation);
  const deleteConversation = useAppStore((s) => s.deleteConversation);
  const [serverHits, setServerHits] = useState<Array<Conversation & { snippet?: string }> | null>(null);

  useEffect(() => {
    const q = searchQuery.trim();
    if (!q) {
      setServerHits(null);
      return;
    }
    let cancelled = false;
    const timer = setTimeout(() => {
      searchServerConversations(q, 25)
        .then((rows) => {
          if (cancelled) return;
          setServerHits(
            rows.map((r) => ({
              id: r.id,
              title: r.title,
              createdAt: r.created_at * 1000,
              updatedAt: r.updated_at * 1000,
              model: r.model_id || '',
              messages: [],
              memoryEnabled: r.memory_enabled,
              source: r.source,
              externalChatId: r.external_chat_id,
              telegramActive: r.telegram_active,
              snippet: r.snippet,
            })),
          );
        })
        .catch(() => {
          if (!cancelled) setServerHits(null);
        });
    }, 200);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [searchQuery]);

  const trimmed = searchQuery.trim();
  const filtered: Array<Conversation & { snippet?: string }> = trimmed
    ? serverHits ??
      conversations.filter((c) =>
        c.title.toLowerCase().includes(trimmed.toLowerCase()),
      )
    : conversations;

  if (filtered.length === 0) {
    return (
      <div className="px-3 py-8 text-center text-xs" style={{ color: 'var(--color-text-tertiary)' }}>
        {trimmed ? 'No matching chats' : 'No conversations yet'}
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-0.5 py-1">
      {filtered.map((conv) => {
        const isActive = conv.id === activeId;
        const isStreaming = conv.id === streamingConversationId;
        const isTelegram = conv.source === 'telegram';
        const isArchived = isTelegram && conv.telegramActive === false;
        return (
          <div
            key={conv.id}
            className="group flex items-center rounded-lg cursor-pointer transition-colors"
            style={{
              background: isActive ? 'var(--color-bg-tertiary)' : 'transparent',
            }}
            onMouseEnter={(e) => {
              if (!isActive) e.currentTarget.style.background = 'var(--color-bg-secondary)';
            }}
            onMouseLeave={(e) => {
              if (!isActive) e.currentTarget.style.background = 'transparent';
            }}
          >
            <button
              onClick={() => {
                selectConversation(conv.id);
                navigate('/');
              }}
              className="flex-1 text-left px-3 py-2 min-w-0 cursor-pointer"
            >
              <div className="flex items-center gap-1.5 min-w-0">
                <span
                  className="text-sm truncate flex-1"
                  style={{
                    color: isActive ? 'var(--color-text)' : 'var(--color-text-secondary)',
                    fontWeight: isActive ? 500 : 400,
                  }}
                >
                  {conv.title}
                </span>
                {isTelegram && (
                  <span
                    className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded text-[9px] font-medium shrink-0"
                    style={{
                      background: isArchived ? 'var(--color-bg-tertiary)' : 'rgba(56, 189, 248, 0.14)',
                      color: isArchived ? 'var(--color-text-tertiary)' : '#38bdf8',
                    }}
                    title={isArchived ? 'Archived Telegram thread' : 'Live Telegram thread'}
                  >
                    <Send size={8} />
                    {isArchived ? 'Archived' : 'Telegram'}
                  </span>
                )}
              </div>
              {conv.snippet && (
                <div className="text-[11px] truncate mt-0.5" style={{ color: 'var(--color-text-secondary)' }}>
                  {conv.snippet}
                </div>
              )}
              <div className="text-[11px] mt-0.5" style={{ color: 'var(--color-text-tertiary)' }}>
                {formatRelativeTime(conv.updatedAt)}
              </div>
            </button>
            <button
              onClick={(e) => {
                e.stopPropagation();
                deleteConversation(conv.id);
              }}
              disabled={isStreaming}
              className="p-1.5 mr-1 rounded opacity-0 group-hover:opacity-100 transition-opacity cursor-pointer disabled:cursor-not-allowed disabled:opacity-30"
              style={{ color: 'var(--color-text-tertiary)' }}
              onMouseEnter={(e) => {
                if (!isStreaming) e.currentTarget.style.color = 'var(--color-error)';
              }}
              onMouseLeave={(e) => (e.currentTarget.style.color = 'var(--color-text-tertiary)')}
              title={
                isStreaming
                  ? 'Stop generating before deleting this conversation'
                  : 'Delete conversation'
              }
            >
              <Trash2 size={14} />
            </button>
          </div>
        );
      })}
    </div>
  );
}
