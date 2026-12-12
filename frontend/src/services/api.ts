import type {
  AppConfigResponse,
  AppConfigUpdate,
  ChunkingStrategy,
  CollectionListResponse,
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
  HealthResponse,
  OllamaStatusResponse,
  ProjectionAlgorithm,
  ProjectionResponse,
  SearchResponse,
  VectorChunkDetailResponse,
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

export function listEmbeddingModels(): Promise<EmbeddingModelsResponse> {
  return fetchJson<EmbeddingModelsResponse>('/api/embeddings/models');
}

export function listCollections(): Promise<CollectionListResponse> {
  return fetchJson<CollectionListResponse>('/api/embeddings/collections');
}

export function generateEmbeddings(params: {
  model: string;
  documentIds?: string[];
  collectionName?: string;
  createNewCollection?: boolean;
}): Promise<GenerateEmbeddingsResponse> {
  return fetchJson<GenerateEmbeddingsResponse>('/api/embeddings/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: params.model,
      document_ids: params.documentIds?.length ? params.documentIds : null,
      collection_name: params.collectionName?.trim() || null,
      create_new_collection: Boolean(params.createNewCollection),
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
    }),
  });
}

export function generateRagAnswer(params: {
  collectionName: string;
  query: string;
  llmModel: string;
  topK?: number;
  chunkIds?: string[];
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
    }),
  });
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
  query: string;
  topK?: number;
  llmModel?: string;
}): Promise<ExperimentCompareResponse> {
  return fetchJson<ExperimentCompareResponse>('/api/experiments/compare', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      experiment_ids: params.experimentIds,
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
