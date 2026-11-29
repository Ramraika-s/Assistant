import React, { useState } from 'react';

export type LocalContextPreset = 'low' | 'medium' | 'high' | 'extra_high';

const LOCAL_PRESETS: { value: LocalContextPreset; label: string; tokens: string }[] = [
  { value: 'low', label: 'Low', tokens: '4K' },
  { value: 'medium', label: 'Medium', tokens: '8K' },
  { value: 'high', label: 'High', tokens: '16K' },
  { value: 'extra_high', label: 'Extra High', tokens: '32K' },
];

interface ContextWindowSelectorProps {
  isCloudModel: boolean;
  preset: LocalContextPreset;
  onPresetChange: (preset: LocalContextPreset) => Promise<void> | void;
  onCompact: () => Promise<void> | void;
  disabled?: boolean;
}

export const ContextWindowSelector: React.FC<ContextWindowSelectorProps> = ({
  isCloudModel,
  preset,
  onPresetChange,
  onCompact,
  disabled = false,
}) => {
  const [busy, setBusy] = useState(false);

  const handleSelect = async (next: LocalContextPreset) => {
    if (busy || disabled || next === preset) return;
    setBusy(true);
    try {
      await onPresetChange(next);
    } finally {
      setBusy(false);
    }
  };

  const handleCompact = async () => {
    if (busy || disabled) return;
    setBusy(true);
    try {
      await onCompact();
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex items-center gap-2 text-xs">
      <span className="text-zinc-400">Context:</span>
      {isCloudModel ? (
        <span
          className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-emerald-300"
          title="Cloud API model uses its native adequate context window"
        >
          Adequate
        </span>
      ) : (
        <div className="inline-flex rounded border border-zinc-700 bg-zinc-900 p-0.5">
          {LOCAL_PRESETS.map((item) => {
            const active = preset === item.value;
            return (
              <button
                key={item.value}
                type="button"
                disabled={busy || disabled}
                onClick={() => handleSelect(item.value)}
                title={`${item.label} (${item.tokens} tokens, KV cache q8_0)`}
                className={`rounded px-2 py-0.5 transition ${
                  active
                    ? 'bg-zinc-700 text-white font-medium'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      )}
      <button
        type="button"
        disabled={busy || disabled}
        onClick={handleCompact}
        title="Compact conversation history (/compact)"
        className="rounded border border-zinc-700 bg-zinc-800 px-2 py-0.5 text-zinc-200 hover:bg-zinc-700 disabled:opacity-50"
      >
        /compact
      </button>
    </div>
  );
};
