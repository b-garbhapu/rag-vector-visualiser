export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
}

export interface OllamaStatusResponse {
  connected: boolean;
  base_url: string;
  model_count: number;
  models: string[];
  error: string | null;
}

export type ChunkingStrategy =
  | 'markdown_recursive'
  | 'markdown_aware'
  | 'fixed_size';

export interface ChunkItem {
  chunk_id: string;
  document_id: string;
  filename: string;
  chunk_index: number;
  heading: string;
  start_line: number;
  end_line: number;
  token_count: number;
  chunking_strategy: string;
  text: string;
}

export interface DocumentMetadata {
  document_id: string;
  filename: string;
  file_size_bytes: number;
  char_count: number;
  chunk_count: number;
  chunking_strategy: string;
  min_tokens: number;
  max_tokens: number;
  overlap: number;
  created_at: string;
}

export interface DocumentListResponse {
  documents: DocumentMetadata[];
  total: number;
}

export interface DocumentChunksResponse {
  document: DocumentMetadata;
  chunks: ChunkItem[];
}

export interface DeleteDocumentResponse {
  deleted: boolean;
  document_id: string;
}

export interface OllamaModelInfo {
  name: string;
  size_bytes: number | null;
  digest: string | null;
  family: string | null;
  parameter_size: string | null;
}

export interface EmbeddingModelsResponse {
  connected: boolean;
  base_url: string;
  models: OllamaModelInfo[];
  error: string | null;
}

export interface CollectionMetadata {
  collection_name: string;
  embedding_model: string;
  dimensions: number;
  vector_count: number;
  document_ids: string[];
  created_at: string;
}

export interface CollectionListResponse {
  collections: CollectionMetadata[];
  total: number;
}

export interface GenerateEmbeddingsResponse {
  collection: CollectionMetadata;
  embedded_chunks: number;
}

export interface DeleteCollectionDocumentResponse {
  deleted: boolean;
  collection_name: string;
  document_id: string;
  collection_deleted: boolean;
  collection: CollectionMetadata | null;
}

export type ProjectionAlgorithm = 'pca' | 'umap';
export type VectorColorBy = 'document' | 'cluster' | 'section';

export interface ProjectedPoint {
  chunk_id: string;
  document_id: string;
  filename: string;
  chunk_index: number;
  heading: string;
  start_line: number;
  end_line: number;
  embedding_model: string;
  chunking_strategy: string;
  text_preview: string;
  x: number;
  y: number;
  z: number | null;
  cluster_id: number;
}

export interface ProjectionResponse {
  collection_name: string;
  embedding_model: string;
  original_dimensions: number;
  algorithm: ProjectionAlgorithm;
  dimensions: number;
  point_count: number;
  points: ProjectedPoint[];
}

export interface NeighborChunkItem {
  chunk_id: string;
  document_id: string;
  filename: string;
  chunk_index: number;
  heading: string;
  start_line: number;
  end_line: number;
  similarity_score: number;
  text_preview: string;
}

export interface VectorChunkDetailResponse {
  chunk_id: string;
  document_id: string;
  filename: string;
  chunk_index: number;
  heading: string;
  start_line: number;
  end_line: number;
  embedding_model: string;
  original_dimensions: number;
  chunking_strategy: string;
  text: string;
  neighbors: NeighborChunkItem[];
}

export interface QueryPoint {
  x: number;
  y: number;
  z: number | null;
}

export interface SearchResultItem {
  rank: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  chunk_index: number;
  heading: string;
  start_line: number;
  end_line: number;
  similarity_score: number;
  text_preview: string;
  text: string;
}

export interface SearchResponse {
  collection_name: string;
  embedding_model: string;
  algorithm: ProjectionAlgorithm;
  dimensions: number;
  query: string;
  query_point: QueryPoint;
  results: SearchResultItem[];
}

export interface CitationItem {
  citation_index: number;
  rank: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  chunk_index: number;
  heading: string;
  start_line: number;
  end_line: number;
  similarity_score: number | null;
  text_preview: string;
  text: string;
}

export interface GenerateResponse {
  collection_name: string;
  embedding_model: string;
  llm_model: string;
  query: string;
  answer: string;
  context_used: string;
  citations: CitationItem[];
  cited_indices: number[];
}

export interface ExperimentRecord {
  experiment_id: string;
  name: string;
  description: string;
  created_at: string;
  document_ids: string[];
  filenames: string[];
  chunking_strategy: ChunkingStrategy;
  min_tokens: number;
  max_tokens: number;
  overlap: number;
  chunk_count: number;
  embedding_model: string;
  embedding_dimensions: number;
  collection_name: string;
  projection_algorithm: ProjectionAlgorithm;
  top_k: number;
}

export interface ExperimentListResponse {
  experiments: ExperimentRecord[];
  total: number;
}

export interface ExperimentComparisonEntry {
  experiment: ExperimentRecord;
  results: SearchResultItem[];
  top_score: number | null;
  avg_score: number | null;
  generated_answer: GenerateResponse | null;
}

export interface ExperimentCompareResponse {
  query: string;
  entries: ExperimentComparisonEntry[];
}

export interface AppConfigResponse {
  app_name: string;
  app_version: string;
  ollama_base_url: string;
  vector_backend: string;
  max_file_size_mb: number;
  max_document_chars: number;
  max_chunks_per_document: number;
  min_chunk_tokens: number;
  max_chunk_tokens: number;
  chunk_overlap: number;
  allowed_extensions: string[];
  storage_paths: Record<string, string>;
}

export interface AppConfigUpdate {
  ollama_base_url?: string;
  max_file_size_mb?: number;
  max_document_chars?: number;
  max_chunks_per_document?: number;
  min_chunk_tokens?: number;
  max_chunk_tokens?: number;
  chunk_overlap?: number;
}

export type NavSectionId =
  | 'overview'
  | 'documents'
  | 'vector-explorer'
  | 'semantic-search'
  | 'experiments'
  | 'models'
  | 'settings';
