import type {
  AppConfigResponse,
  AppConfigUpdate,
  ChunkingStrategy,
  ChunkSetDetailResponse,
  ChunkSetListResponse,
  CollectionListResponse,
  CollectionMetadata,
  DeleteCollectionDocumentResponse,
  DeleteDocumentResponse,
  DocumentChunksResponse,
  DocumentListResponse,
  EmbeddingModelsResponse,
  ExperimentCompareResponse,
  ExperimentListResponse,
  ExperimentRecord,
  GenerateEmbeddingsResponse,
  GenerateResponse,
  GenerateStreamEvent,
  HealthResponse,
  HistoryReplayResponse,
  OllamaStatusResponse,
  ProjectionAlgorithm,
  ProjectionResponse,
  SearchHistoryResponse,
  SearchMode,
  SearchResponse,
  VectorChunkDetailResponse,
  VectorStoreBackend,
  WikiEntry,
  WikiTermsResponse,
  WikiTermUpsert,
} from '../types/api';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? '';

async function parseError(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: string };
    if (body.detail) return body.detail;
  } catch {
    // Fall back to HTTP status text when response isn't JSON
  }
  return `Request failed (${response.status}): ${response.statusText}`;
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, init);
  if (!response.ok) {
    throw new Error(await parseError(response));
  }
  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return fetchJson<HealthResponse>('/api/health');
}

export function fetchOllamaStatus(): Promise<OllamaStatusResponse> {
  return fetchJson<OllamaStatusResponse>('/api/ollama/status');
}

export function listDocuments(): Promise<DocumentListResponse> {
  return fetchJson<DocumentListResponse>('/api/documents');
}

export function getDocumentChunks(documentId: string): Promise<DocumentChunksResponse> {
  return fetchJson<DocumentChunksResponse>(`/api/documents/${documentId}/chunks`);
}

export function uploadDocument(params: {
  file: File;
  strategy: ChunkingStrategy;
  minTokens?: number;
  maxTokens?: number;
  overlap?: number;
  embeddingModel?: string;
  chunkSetLabel?: string;
}): Promise<DocumentChunksResponse> {
  const formData = new FormData();
  formData.append('file', params.file);
  formData.append('strategy', params.strategy);
  if (params.minTokens !== undefined) {
    formData.append('min_tokens', String(params.minTokens));
  }
  if (params.maxTokens !== undefined) {
    formData.append('max_tokens', String(params.maxTokens));
  }
  if (params.overlap !== undefined) {
    formData.append('overlap', String(params.overlap));
  }
  if (params.embeddingModel) {
    formData.append('embedding_model', params.embeddingModel);
  }
  if (params.chunkSetLabel?.trim()) {
    formData.append('chunk_set_label', params.chunkSetLabel.trim());
  }
  return fetchJson<DocumentChunksResponse>('/api/documents/upload', {
    method: 'POST',
    body: formData,
  });
}

export function deleteDocument(documentId: string): Promise<DeleteDocumentResponse> {
  return fetchJson<DeleteDocumentResponse>(`/api/documents/${documentId}`, {
    method: 'DELETE',
  });
}

export function listAllChunkSets(): Promise<ChunkSetListResponse> {
  return fetchJson<ChunkSetListResponse>('/api/documents/chunk-sets');
}

export function listDocumentChunkSets(
  documentId: string,
): Promise<ChunkSetListResponse> {
  return fetchJson<ChunkSetListResponse>(
    `/api/documents/${encodeURIComponent(documentId)}/chunk-sets`,
  );
}

export function getChunkSetDetail(
  chunkSetId: string,
): Promise<ChunkSetDetailResponse> {
  return fetchJson<ChunkSetDetailResponse>(
    `/api/documents/chunk-sets/${encodeURIComponent(chunkSetId)}`,
  );
}

export function createChunkSet(params: {
  documentId: string;
  strategy: ChunkingStrategy;
  minTokens?: number;
  maxTokens?: number;
  overlap?: number;
  embeddingModel?: string;
  label?: string;
}): Promise<ChunkSetDetailResponse> {
  return fetchJson<ChunkSetDetailResponse>(
    `/api/documents/${encodeURIComponent(params.documentId)}/chunk-sets`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        strategy: params.strategy,
        min_tokens: params.minTokens,
        max_tokens: params.maxTokens,
        overlap: params.overlap,
        embedding_model: params.embeddingModel,
        label: params.label,
      }),
    },
  );
}

export function deleteChunkSet(
  documentId: string,
  chunkSetId: string,
): Promise<{ deleted: boolean; chunk_set_id: string }> {
  return fetchJson<{ deleted: boolean; chunk_set_id: string }>(
    `/api/documents/${encodeURIComponent(documentId)}/chunk-sets/${encodeURIComponent(chunkSetId)}`,
    { method: 'DELETE' },
  );
}

export function listEmbeddingModels(): Promise<EmbeddingModelsResponse> {
  return fetchJson<EmbeddingModelsResponse>('/api/embeddings/models');
}

export function listCollections(): Promise<CollectionListResponse> {
  return fetchJson<CollectionListResponse>('/api/embeddings/collections');
}

export function generateEmbeddings(params: {
  model: string;
  documentIds?: string[];
  chunkSetIds?: string[];
  collectionName?: string;
  createNewCollection?: boolean;
  vectorBackend?: VectorStoreBackend;
}): Promise<GenerateEmbeddingsResponse> {
  return fetchJson<GenerateEmbeddingsResponse>('/api/embeddings/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: params.model,
      document_ids: params.documentIds?.length ? params.documentIds : null,
      chunk_set_ids: params.chunkSetIds?.length ? params.chunkSetIds : null,
      collection_name: params.collectionName?.trim() || null,
      create_new_collection: Boolean(params.createNewCollection),
      vector_backend: params.vectorBackend ?? null,
    }),
  });
}

export function deleteCollection(
  collectionName: string,
): Promise<{ deleted: boolean; collection_name: string }> {
  return fetchJson<{ deleted: boolean; collection_name: string }>(
    `/api/embeddings/collections/${encodeURIComponent(collectionName)}`,
    { method: 'DELETE' },
  );
}

export function renameCollection(
  oldName: string,
  newName: string,
): Promise<{ old_name: string; collection: CollectionMetadata }> {
  return fetchJson<{ old_name: string; collection: CollectionMetadata }>(
    `/api/embeddings/collections/${encodeURIComponent(oldName)}/rename`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ new_name: newName }),
    },
  );
}

export function deleteDocumentFromCollection(
  collectionName: string,
  documentId: string,
): Promise<DeleteCollectionDocumentResponse> {
  return fetchJson<DeleteCollectionDocumentResponse>(
    `/api/embeddings/collections/${encodeURIComponent(collectionName)}/documents/${encodeURIComponent(documentId)}`,
    { method: 'DELETE' },
  );
}

export function fetchProjection(params: {
  collectionName: string;
  algorithm: ProjectionAlgorithm;
  dimensions: 2 | 3;
  forceRecompute?: boolean;
}): Promise<ProjectionResponse> {
  const qs = new URLSearchParams({
    collection_name: params.collectionName,
    algorithm: params.algorithm,
    dimensions: String(params.dimensions),
    force_recompute: String(Boolean(params.forceRecompute)),
  });
  return fetchJson<ProjectionResponse>(`/api/vectors/projection?${qs.toString()}`);
}

export function fetchVectorChunkDetail(
  chunkId: string,
  collectionName: string,
): Promise<VectorChunkDetailResponse> {
  const qs = new URLSearchParams({ collection_name: collectionName });
  return fetchJson<VectorChunkDetailResponse>(
    `/api/vectors/${encodeURIComponent(chunkId)}?${qs.toString()}`,
  );
}

export function searchVectors(params: {
  collectionName: string;
  query: string;
  topK: number;
  algorithm: ProjectionAlgorithm;
  dimensions: 2 | 3;
  documentIds?: string[];
  minSimilarity?: number | null;
  searchMode?: SearchMode;
  hybridAlpha?: number;
}): Promise<SearchResponse> {
  return fetchJson<SearchResponse>('/api/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      collection_name: params.collectionName,
      query: params.query,
      top_k: params.topK,
      algorithm: params.algorithm,
      dimensions: params.dimensions,
      document_ids: params.documentIds?.length ? params.documentIds : null,
      min_similarity:
        params.minSimilarity && params.minSimilarity > 0
          ? params.minSimilarity
          : null,
      search_mode: params.searchMode ?? 'vector',
      hybrid_alpha: params.hybridAlpha ?? 0.7,
    }),
  });
}

export function fetchSearchHistory(): Promise<SearchHistoryResponse> {
  return fetchJson<SearchHistoryResponse>('/api/search/history');
}

export function replaySearchHistoryEntry(
  entryId: string,
): Promise<HistoryReplayResponse> {
  return fetchJson<HistoryReplayResponse>(
    `/api/search/history/${encodeURIComponent(entryId)}/replay`,
  );
}

export function deleteSearchHistoryEntry(
  entryId: string,
): Promise<{ deleted: boolean; entry_id: string }> {
  return fetchJson<{ deleted: boolean; entry_id: string }>(
    `/api/search/history/${encodeURIComponent(entryId)}`,
    { method: 'DELETE' },
  );
}

export function clearSearchHistory(): Promise<{ cleared: boolean }> {
  return fetchJson<{ cleared: boolean }>('/api/search/history', {
    method: 'DELETE',
  });
}

export function generateRagAnswer(params: {
  collectionName: string;
  query: string;
  llmModel: string;
  topK?: number;
  chunkIds?: string[];
  minSimilarity?: number;
  recordHistory?: boolean;
  historyEntryId?: string | null;
  searchMode?: SearchMode;
  hybridAlpha?: number;
  algorithm?: ProjectionAlgorithm;
  dimensions?: 2 | 3;
  queryPoint?: { x: number; y: number; z: number | null };
  hits?: { chunk_id: string; rank: number; similarity_score: number }[];
}): Promise<GenerateResponse> {
  return fetchJson<GenerateResponse>('/api/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      collection_name: params.collectionName,
      query: params.query,
      llm_model: params.llmModel,
      top_k: params.topK ?? 5,
      chunk_ids: params.chunkIds?.length ? params.chunkIds : null,
      min_similarity:
        params.minSimilarity && params.minSimilarity > 0
          ? params.minSimilarity
          : null,
      record_history: params.recordHistory ?? false,
      history_entry_id: params.historyEntryId ?? null,
      search_mode: params.searchMode ?? 'vector',
      hybrid_alpha: params.hybridAlpha ?? 0.7,
      algorithm: params.algorithm ?? 'pca',
      dimensions: params.dimensions ?? 2,
      query_point: params.queryPoint ?? null,
      hits: params.hits ?? null,
    }),
  });
}

export async function streamRagAnswer(
  params: {
    collectionName: string;
    query: string;
    llmModel: string;
    topK?: number;
    chunkIds?: string[];
    minSimilarity?: number;
    recordHistory?: boolean;
    historyEntryId?: string | null;
    searchMode?: SearchMode;
    hybridAlpha?: number;
    algorithm?: ProjectionAlgorithm;
    dimensions?: 2 | 3;
    queryPoint?: { x: number; y: number; z: number | null };
    hits?: { chunk_id: string; rank: number; similarity_score: number }[];
  },
  onEvent: (event: GenerateStreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/api/generate/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    signal,
    body: JSON.stringify({
      collection_name: params.collectionName,
      query: params.query,
      llm_model: params.llmModel,
      top_k: params.topK ?? 5,
      chunk_ids: params.chunkIds?.length ? params.chunkIds : null,
      min_similarity:
        params.minSimilarity && params.minSimilarity > 0
          ? params.minSimilarity
          : null,
      record_history: params.recordHistory ?? false,
      history_entry_id: params.historyEntryId ?? null,
      search_mode: params.searchMode ?? 'vector',
      hybrid_alpha: params.hybridAlpha ?? 0.7,
      algorithm: params.algorithm ?? 'pca',
      dimensions: params.dimensions ?? 2,
      query_point: params.queryPoint ?? null,
      hits: params.hits ?? null,
    }),
  });

  if (!response.ok) {
    throw new Error(await parseError(response));
  }
  if (!response.body) {
    throw new Error('Streaming response body is unavailable.');
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const frames = buffer.split('\n\n');
    buffer = frames.pop() ?? '';

    for (const frame of frames) {
      const line = frame
        .split('\n')
        .find((l) => l.startsWith('data: '));
      if (!line) continue;
      const jsonStr = line.slice(6).trim();
      if (!jsonStr) continue;
      try {
        onEvent(JSON.parse(jsonStr) as GenerateStreamEvent);
      } catch {
        // Ignore malformed SSE chunk
      }
    }
  }
}

export function listExperiments(): Promise<ExperimentListResponse> {
  return fetchJson<ExperimentListResponse>('/api/experiments');
}

export function createExperiment(params: {
  name: string;
  description?: string;
  documentIds?: string[];
  chunkingStrategy: ChunkingStrategy;
  minTokens: number;
  maxTokens: number;
  overlap: number;
  embeddingModel: string;
  projectionAlgorithm: ProjectionAlgorithm;
  topK: number;
}): Promise<ExperimentRecord> {
  return fetchJson<ExperimentRecord>('/api/experiments', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      name: params.name,
      description: params.description ?? '',
      document_ids: params.documentIds?.length ? params.documentIds : null,
      chunking_strategy: params.chunkingStrategy,
      min_tokens: params.minTokens,
      max_tokens: params.maxTokens,
      overlap: params.overlap,
      embedding_model: params.embeddingModel,
      projection_algorithm: params.projectionAlgorithm,
      top_k: params.topK,
    }),
  });
}

export function deleteExperiment(
  experimentId: string,
): Promise<{ deleted: boolean; experiment_id: string }> {
  return fetchJson<{ deleted: boolean; experiment_id: string }>(
    `/api/experiments/${encodeURIComponent(experimentId)}`,
    { method: 'DELETE' },
  );
}

export function compareExperiments(params: {
  experimentIds: string[];
  collectionNames?: string[];
  targets?: Array<{
    collectionName: string;
    searchMode: SearchMode;
    hybridAlpha: number;
  }>;
  query: string;
  topK?: number;
  llmModel?: string;
}): Promise<ExperimentCompareResponse> {
  return fetchJson<ExperimentCompareResponse>('/api/experiments/compare', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      experiment_ids: params.experimentIds,
      collection_names: params.collectionNames ?? [],
      targets: (params.targets ?? []).map((t) => ({
        collection_name: t.collectionName,
        search_mode: t.searchMode,
        hybrid_alpha: t.hybridAlpha,
      })),
      query: params.query,
      top_k: params.topK ?? null,
      llm_model: params.llmModel?.trim() || null,
    }),
  });
}

export function fetchConfig(): Promise<AppConfigResponse> {
  return fetchJson<AppConfigResponse>('/api/config');
}

export function updateConfig(
  payload: AppConfigUpdate,
): Promise<AppConfigResponse> {
  return fetchJson<AppConfigResponse>('/api/config', {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function fetchWikiTerms(): Promise<WikiTermsResponse> {
  return fetchJson<WikiTermsResponse>('/api/wiki');
}

export function upsertWikiTerm(
  key: string,
  payload: WikiTermUpsert,
): Promise<WikiEntry> {
  return fetchJson<WikiEntry>(`/api/wiki/${encodeURIComponent(key)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function deleteWikiTerm(
  key: string,
): Promise<{ deleted: boolean; key: string }> {
  return fetchJson<{ deleted: boolean; key: string }>(
    `/api/wiki/${encodeURIComponent(key)}`,
    { method: 'DELETE' },
  );
}

export function resetWikiTerms(): Promise<WikiTermsResponse> {
  return fetchJson<WikiTermsResponse>('/api/wiki/reset', {
    method: 'POST',
  });
}
