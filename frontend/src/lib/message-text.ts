/** Text helpers shared between the message renderer and voice output. */

export interface SplitThinkResult {
  reasoning: string;
  content: string;
  isThinking: boolean;
}

/**
 * Split `<think>...</think>` blocks (including unclosed live streaming tags)
 * into collapsible reasoning text and clean answer content.
 */
export function splitThinkTags(text: string, existingReasoning?: string): SplitThinkResult {
  const extracted: string[] = [];
  let isThinking = false;
  let remaining = text;

  const orphanClose = /^([\s\S]*?)<\/think>\s*/i.exec(remaining);
  if (orphanClose && !/<think>/i.test(orphanClose[1])) {
    const inner = orphanClose[1].trim();
    if (inner) extracted.push(inner);
    remaining = remaining.slice(orphanClose[0].length);
  }

  remaining = remaining.replace(/<think>([\s\S]*?)<\/think>\s*/gi, (_match, inner: string) => {
    const trimmed = inner.trim();
    if (trimmed) extracted.push(trimmed);
    return '';
  });

  const openIdx = remaining.search(/<think>/i);
  if (openIdx >= 0) {
    const openMatch = /<think>([\s\S]*)$/i.exec(remaining.slice(openIdx));
    if (openMatch) {
      const trimmed = openMatch[1].trim();
      if (trimmed) extracted.push(trimmed);
      isThinking = true;
    }
    remaining = remaining.slice(0, openIdx);
  }

  const inlineReasoning = extracted.join('\n\n').trim();
  const extra = (existingReasoning ?? '').trim();
  let reasoning = '';
  if (extra && inlineReasoning) {
    reasoning = extra.includes(inlineReasoning)
      ? extra
      : inlineReasoning.includes(extra)
        ? inlineReasoning
        : `${extra}\n\n${inlineReasoning}`;
  } else {
    reasoning = extra || inlineReasoning;
  }

  return {
    reasoning,
    content: remaining.trim(),
    isThinking,
  };
}

/** Remove `<think>` reasoning blocks for voice output and plain-text copy. */
export function stripThinkTags(text: string): string {
  return splitThinkTags(text).content;
}

/** Combine answer text and reasoning with `<think>` tags for server persistence. */
export function formatPersistedContent(content: string, reasoning?: string): string {
  const cleanReasoning = (reasoning ?? '').trim();
  if (!cleanReasoning) return content;
  if (/<think>[\s\S]*?<\/think>/i.test(content)) return content;
  return content.trim()
    ? `<think>${cleanReasoning}</think>\n\n${content}`
    : `<think>${cleanReasoning}</think>`;
}

/**
 * Turn a (usually markdown) answer into text that sounds right when read aloud: no emphasis
 * markers, heading hashes, list bullets, link syntax, bare URLs or emoji, code blocks replaced
 * by a short note, and a pause after lines that lack final punctuation.
 */
export function toSpeakableText(text: string): string {
  let t = stripThinkTags(text);
  t = t.replace(/```[\s\S]*?```/g, ' (code block omitted). ');
  t = t.replace(/`([^`]*)`/g, '$1');
  t = t.replace(/\[([^\]]+)\]\([^)]+\)/g, '$1');
  t = t.replace(/https?:\/\/\S+/g, '');
  t = t.replace(/^\s{0,3}#{1,6}\s*/gm, '');
  t = t.replace(/^\s*(?:[-*•]|\d+[.)])\s+/gm, '');
  t = t.replace(/\*{1,3}|~~/g, '');
  t = t.replace(/(?<![\p{L}\p{N}])_+|_+(?![\p{L}\p{N}])/gu, '');
  t = t.replace(/[\p{Extended_Pictographic}️‍]/gu, '');
  const lines = t
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  // Only separate multiple lines; a single line is spoken as written.
  const sentences =
    lines.length > 1 ? lines.map((l) => (/[.!?:;]$/.test(l) ? l : `${l}.`)) : lines;
  return sentences.join(' ').replace(/\s{2,}/g, ' ').trim();
}
