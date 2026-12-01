const EMBEDDING_MODEL_PREFIXES = [
  'all-minilm',
  'bge-',
  'bge_',
  'e5-',
  'e5_',
  'gte-',
  'gte_',
  'jina-embeddings',
  'nomic-bert',
  'sentence-transformers',
];

export function isEmbedOnlyModel(modelId: string): boolean {
  const name = (modelId || '').trim().toLowerCase();
  const leaf = name.slice(name.lastIndexOf('/') + 1).split(':')[0];
  return (
    leaf.includes('embed') ||
    leaf.includes('minilm') ||
    EMBEDDING_MODEL_PREFIXES.some((prefix) => leaf.startsWith(prefix))
  );
}

export function isCloudModelId(id: string, owner?: string): boolean {
  return (
    owner === 'nim' ||
    owner === 'cloud' ||
    owner === 'litellm' ||
    id.startsWith('gpt-') ||
    id.startsWith('chatgpt-') ||
    id.startsWith('o1-') ||
    id.startsWith('o3-') ||
    id.startsWith('o4-') ||
    id.startsWith('claude-') ||
    id.startsWith('gemini-') ||
    id.startsWith('openrouter/') ||
    id.startsWith('atlascloud/') ||
    id.startsWith('MiniMax-') ||
    id.startsWith('deepseek-') ||
    id.startsWith('codex/') ||
    id.includes('/')
  );
}

export function inferModelProvider(
  id: string,
  owner?: string,
): 'llamacpp' | 'nim' | 'cloud' {
  if (owner === 'llamacpp' || id.endsWith('.gguf')) return 'llamacpp';
  if (owner === 'nim') return 'nim';
  if (owner === 'cloud' || owner === 'litellm') return 'cloud';
  if (isCloudModelId(id, owner)) {
    if (
      id.includes('/') &&
      !id.startsWith('openrouter/') &&
      !id.startsWith('atlascloud/') &&
      !id.startsWith('codex/')
    ) {
      return 'nim';
    }
    return 'cloud';
  }
  return 'llamacpp';
}
