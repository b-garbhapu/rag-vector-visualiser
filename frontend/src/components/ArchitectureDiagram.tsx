import { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  ArrowRight,
  Bot,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Database,
  FileText,
  Layers,
  MessageSquare,
  Scale,
  Scissors,
  Search,
  ShieldAlert,
  Sparkles,
  XCircle,
} from 'lucide-react';
import { WikiTerm } from './WikiTerm';
import { matchWikiTermsInText } from '../constants/wikiTerms';
import { fetchWikiTerms } from '../services/api';
import type { LucideIcon } from 'lucide-react';

type PipelineMode = 'ingestion' | 'retrieval';

interface Decision {
  topic: string;
  why: string;
  whyNot: string;
}

interface ArchNode {
  id: string;
  step: string;
  title: string;
  subtitle: string;
  tech: string;
  accent: string;
  icon: LucideIcon;
  whatItIs: string;
  howItWorks: string[];
  decisions: Decision[];
  wikiTerms: string[];
  whereToLook: string;
}

const INGESTION_NODES: ArchNode[] = [
  {
    id: 'ingest-upload',
    step: '01',
    title: 'Document Input',
    subtitle: 'Upload .md, .txt, .html, .docx, .pdf',
    tech: 'FastAPI · document_parsers.py',
    accent: 'sky',
    icon: FileText,
    whatItIs:
      'The entry point of the RAG pipeline. Uploaded documents are validated, parsed into clean Markdown, and saved locally so every format flows through the exact same downstream pipeline.',
    howItWorks: [
      'Uploaded via POST /api/documents/upload from the Documents page (.md, .txt, .html, .htm, .docx, .pdf).',
      'HTML strips boilerplate tags, DOCX preserves headings/lists/tables in order, and PDFs use PyMuPDF (pymupdf4llm with page fallback & scanned-PDF detection).',
      'Normalized Markdown is stored under storage/documents/<document_id>.md while preserving line numbers.',
    ],
    decisions: [
      {
        topic: 'Normalize all formats to Markdown first',
        why: 'Reuses all 7 chunking strategies, Experiments re-chunking, and inspectors across every file type with zero duplicated chunkers.',
        whyNot: 'Maintaining separate chunking code per file format multiplies bugs and makes cross-format comparisons inconsistent.',
      },
      {
        topic: 'Store normalized file + JSON metadata separately',
        why: 'Lets you inspect the extracted source text and re-chunk the same document with different strategies without re-uploading.',
        whyNot: 'Mutating or discarding extracted source text would break reproducible experiments.',
      },
    ],
    wikiTerms: ['utf8'],
    whereToLook: 'Documents tab · backend/app/services/document_parsers.py',
  },
  {
    id: 'ingest-chunk',
    step: '02',
    title: 'Chunk Sets',
    subtitle: '7 strategies · multiple sets per doc',
    tech: 'storage/metadata + chunk_sets',
    accent: 'violet',
    icon: Scissors,
    whatItIs:
      'Large documents cannot be embedded as one giant blob without losing precision. Each uploaded document can hold one or more named Chunk Sets (different strategies or token sizes) without re-uploading the file.',
    howItWorks: [
      'Supports 7 strategies: markdown_recursive (default), markdown_aware, fixed_size, sentence_window, contextual_headers, parent_child, and semantic (Ollama embedding topic-shift detection).',
      'Upload creates a default chunk set (optional custom label); add more via + New Chunk Set under Documents & Chunking.',
      'Every view shows the same inline identity: doc-id · strategy · min–maxt · ovl · chunk count.',
    ],
    decisions: [
      {
        topic: 'Markdown-aware recursive as default',
        why: 'Respects headings, paragraphs, and code fences first, then falls back to smaller splits only when a section exceeds max_tokens.',
        whyNot: 'Pure fixed-size slicing regularly cuts sentences, lists, and code blocks right in half.',
      },
      {
        topic: 'Lightweight token estimate heuristic',
        why: 'Uses max(words, chars // 4) with zero heavy tokenizer downloads, keeping startup instant and local-first.',
        whyNot: 'Model-specific tokenizers vary across embedding models and add extra dependencies for minimal gain in visual debugging.',
      },
    ],
    wikiTerms: [
      'markdown_recursive',
      'markdown_aware',
      'fixed_size',
      'sentence_window',
      'contextual_headers',
      'parent_child',
      'chunk_overlap',
    ],
    whereToLook: 'Documents & Experiments tabs · backend/app/services/chunking_strategies.py',
  },
  {
    id: 'ingest-embed',
    step: '03',
    title: 'Embedding Model',
    subtitle: 'Text → high-D numeric vector',
    tech: 'Ollama · /api/embed',
    accent: 'emerald',
    icon: Cpu,
    whatItIs:
      'A local neural network that converts each chunk of text into a list of numbers (e.g., 768 floats). Chunks with similar meaning end up pointing in similar directions in this vector space.',
    howItWorks: [
      'Discovers installed models dynamically via Ollama /api/tags and inspects capabilities via /api/show.',
      'Only embedding-capable models (e.g., embeddinggemma, nomic-embed-text) are shown in embedding selectors.',
      'Sends chunks in batches to /api/embed and validates that every returned vector has the same dimension.',
    ],
    decisions: [
      {
        topic: 'Local Ollama instead of cloud APIs',
        why: 'Zero API cost, complete privacy (documents never leave your machine), and easy swapping of local models.',
        whyNot: 'External APIs create recurring costs, require internet/keys, and violate the local-first design principle.',
      },
      {
        topic: 'Dynamic /api/show capability discovery',
        why: 'No hardcoded model names — pulling any new embedding model automatically works in the right dropdown, with an Unclassified fallback.',
        whyNot: 'Hardcoding names or checking if "embed" is in the string breaks when new models use different naming conventions.',
      },
    ],
    wikiTerms: ['embedding'],
    whereToLook: 'Models & Embeddings tab · backend/app/services/ollama_service.py',
  },
  {
    id: 'ingest-store',
    step: '04',
    title: 'Vector Store',
    subtitle: 'Persist vectors & chunk metadata',
    tech: 'NumPy (.npy) · ChromaDB (HNSW)',
    accent: 'amber',
    icon: Database,
    whatItIs:
      'Stores the numeric embedding vectors alongside each chunk’s text and metadata so they can be searched later. Both backends sit behind a single VectorStore interface.',
    howItWorks: [
      'In Models & Embeddings, select exact Chunk Sets to embed into either a Create new collection (mandatory name) or Add to existing compatible collection.',
      'Local NumPy (storage/vectors/): saves raw float32 matrices in .npy files and metadata/text in companion .json files.',
      'ChromaDB (storage/chroma/): embedded local vector DB with HNSW cosine graph (tunable search_ef, construction_ef, M).',
      'Collections can be renamed inline, expanded to inspect chunk set details, and compared directly in Experiments & Comparisons.',
    ],
    decisions: [
      {
        topic: 'Pluggable VectorStore abstraction',
        why: 'Switch between Local NumPy and ChromaDB live in Settings without changing ingestion, retrieval, or UI code.',
        whyNot: 'Coupling FastAPI routes directly to one database makes future upgrades (like Qdrant) painful and risky.',
      },
      {
        topic: 'Separate collections per embedding model',
        why: 'Vectors from different models live in completely incompatible spaces — comparing them produces meaningless scores.',
        whyNot: 'Mixing vectors of the same dimension from different models silently ruins retrieval accuracy.',
      },
    ],
    wikiTerms: ['hnsw', 'search_ef', 'construction_ef', 'hnsw_m'],
    whereToLook: 'Settings & Models tabs · backend/app/vector_store/',
  },
  {
    id: 'ingest-project',
    step: '05',
    title: 'Projection & Explorer',
    subtitle: 'High-D → 2D / 3D scatter plot',
    tech: 'PCA / UMAP · Plotly.js',
    accent: 'indigo',
    icon: Layers,
    whatItIs:
      'Humans cannot see 768 dimensions. Dimensionality reduction compresses vectors down to 2D or 3D coordinates solely so you can visually explore clusters, documents, and sections.',
    howItWorks: [
      'Fits PCA or UMAP on the original high-dimensional vectors and caches the fitted model as a .joblib file.',
      'K-means semantic clustering also runs on L2-normalized original high-D vectors, not on 2D/3D points.',
      'Plotly.js renders interactive zoom/pan/hover with per-document marker shapes so identity stays clear in every colour mode.',
    ],
    decisions: [
      {
        topic: 'Cache fitted projections (.joblib)',
        why: 'Keeps point positions stable across refreshes and lets new queries land on the existing map without jumping.',
        whyNot: 'Refitting UMAP/PCA on every search randomly rotates or shifts the whole graph, making comparisons impossible.',
      },
      {
        topic: 'Never use 2D/3D coords for search',
        why: 'Reducing 768 dims to 2 dims throws away most of the nuanced semantic information.',
        whyNot: 'Computing similarity on plotted points would give misleading, low-quality retrieval results.',
      },
    ],
    wikiTerms: ['pca', 'umap', 'kmeans'],
    whereToLook: 'Vector Explorer tab · backend/app/visualisation/projector.py',
  },
];

const RETRIEVAL_NODES: ArchNode[] = [
  {
    id: 'query-input',
    step: '01',
    title: 'User Question',
    subtitle: 'Natural language prompt',
    tech: 'React UI · Top-K config',
    accent: 'sky',
    icon: MessageSquare,
    whatItIs:
      'A natural language question or prompt entered by typing or voice (Web Speech API) on the Semantic Search or Experiments page. You also choose Top-K and a real-time minimum similarity threshold.',
    howItWorks: [
      'Submitted via POST /api/search with collection name, query text, top_k, projection algorithm, and 2D/3D mode.',
      'A real-time Min sim slider filters out low-scoring irrelevant matches instantly on the graph, rankings list, and RAG context.',
      'Questions are NOT stored inside the vector database — only your indexed document chunks live there.',
    ],
    decisions: [
      {
        topic: 'Do not persist queries in vector DB',
        why: 'Keeps collections clean with only source document chunks so past questions never pollute future search results.',
        whyNot: 'Storing query vectors alongside document vectors would cause the app to retrieve your own previous questions.',
      },
    ],
    wikiTerms: ['top_k'],
    whereToLook: 'Semantic Search tab · backend/app/api/search.py',
  },
  {
    id: 'query-embed',
    step: '02',
    title: 'Query Embedding',
    subtitle: 'Same model · in memory only',
    tech: 'Ollama · /api/embed',
    accent: 'emerald',
    icon: Cpu,
    whatItIs:
      'Turns your question into a temporary numeric vector using the EXACT same embedding model that created the selected collection. No cosine algorithm happens in this step.',
    howItWorks: [
      'The backend automatically looks up the collection’s recorded embedding_model and calls Ollama /api/embed (in memory only, never saved).',
      'In Comparisons, if collections use different models, the query is embedded once per distinct model and reused for collections sharing the same model.',
      'Pure BM25 mode skips Ollama embedding completely — it matches exact words directly against stored chunk text.',
    ],
    decisions: [
      {
        topic: 'Auto-match collection embedding model',
        why: 'Guarantees the question and stored document chunks always live in the exact same vector space.',
        whyNot: 'Letting the user freely pick a mismatched query model would produce garbage similarity scores.',
      },
    ],
    wikiTerms: ['embedding'],
    whereToLook: 'backend/app/api/search.py · backend/app/services/ollama_service.py',
  },
  {
    id: 'query-search',
    step: '03',
    title: 'Retrieval (Vector / BM25 / Hybrid)',
    subtitle: 'Cosine search + optional keyword blend',
    tech: 'NumPy · Chroma · Qdrant + BM25',
    accent: 'amber',
    icon: Search,
    whatItIs:
      'Ranks the best matching document chunks using pure semantic Vector search (cosine), pure BM25 keyword matching, or Hybrid search blending both signals on top of whichever storage backend holds the collection.',
    howItWorks: [
      'Vector layer uses the collection’s backend: numpy · exact full scan, chroma · HNSW graph traversal, or qdrant local · exact full scan.',
      'BM25 layer (pure Python, zero deps) scores exact words and rare identifiers like hnsw:search_ef or doc-2b24bb.',
      'Hybrid mode blends α × vector_score + (1 − α) × bm25_norm with a live α slider — always on original high-D vectors, never 2D/3D coordinates.',
      'In Comparisons, pairwise Jaccard Overlap (|A ∩ B| ÷ |A ∪ B|) shows what % of unique Top-K chunks two runs have in common.',
    ],
    decisions: [
      {
        topic: 'Layer Hybrid on top of any VectorStore backend',
        why: 'Decouples storage (NumPy / ChromaDB / Qdrant) from retrieval strategy (Vector / BM25 / Hybrid), so every collection gets all three modes automatically.',
        whyNot: 'Re-implementing keyword scoring separately inside each database adapter duplicates logic and produces inconsistent scores across backends.',
      },
    ],
    wikiTerms: ['cosine_similarity', 'exact_scan', 'hnsw', 'search_ef', 'top_k', 'jaccard_similarity'],
    whereToLook: 'Semantic Search toolbar · backend/app/services/bm25.py',
  },
  {
    id: 'query-project',
    step: '04',
    title: 'Query Projection',
    subtitle: 'Plot query diamond on graph',
    tech: 'Cached .transform() · Plotly.js',
    accent: 'indigo',
    icon: Sparkles,
    whatItIs:
      'Places your question as a diamond marker onto the existing 2D/3D vector map and draws dotted rays to its Top-K matching document chunks.',
    howItWorks: [
      'Loads the cached PCA or UMAP .joblib model for the collection and calls .transform(query_vector).',
      'Highlights Top 1–3 matches in emerald, Top 4+ in amber, and syncs clicks bidirectionally with the Retrieval Inspector.',
    ],
    decisions: [
      {
        topic: 'Transform only — never refit',
        why: 'Existing document points stay completely fixed while you test different questions.',
        whyNot: 'Refitting the projection on every query makes the graph visually jump around and hides spatial relationships.',
      },
    ],
    wikiTerms: ['pca', 'umap'],
    whereToLook: 'Semantic Search tab · frontend/src/components/VectorPlot.tsx',
  },
  {
    id: 'query-llm',
    step: '05',
    title: 'Local LLM Synthesis',
    subtitle: 'Grounded answer + [N] citations',
    tech: 'Ollama · /api/generate',
    accent: 'rose',
    icon: Bot,
    whatItIs:
      'Combines your question with the Top-K retrieved chunks into a prompt and asks your local Ollama LLM to write a grounded answer citing only those retrieved chunks.',
    howItWorks: [
      'LLM selector lists only completion-capable models reported by Ollama /api/show (e.g., qwen3.5-9b-coder, qwen3.5:9b).',
      'Streams tokens live over SSE (/api/generate/stream) with a stage checklist (Context → Model load / prompt → Streaming), elapsed timer, Stop button, and TTFT / tok/s metrics.',
      'Builds an explicit context block from retrieved chunks, validates [N] citations, and saves compact chunk/citation refs + metrics to Search History for instant replay without calling Ollama.',
    ],
    decisions: [
      {
        topic: 'Separate LLM role from embedding role',
        why: 'Embedding models map text to vectors; LLMs generate prose. Keeping roles explicit prevents confusion and lets you swap either independently.',
        whyNot: 'Mixing both into one unfiltered dropdown makes it easy to pick the wrong model type.',
      },
    ],
    wikiTerms: ['citation_grounding', 'top_k'],
    whereToLook: 'Semantic Search & Experiments tabs · backend/app/services/rag_service.py',
  },
];

const SYSTEM_DECISIONS: Decision[] = [
  {
    topic: 'React + FastAPI instead of Streamlit',
    why: 'Clean separation of UI and backend API, smooth Plotly 2D/3D interactions, strict TypeScript contracts, and a polished developer-tool layout.',
    whyNot: 'Streamlit couples UI and Python state together and makes responsive, bidirectional graph ↔ inspector sync harder.',
  },
  {
    topic: 'Local-first with Ollama',
    why: 'Private documents stay on your machine, zero per-token API bills, and offline experimentation.',
    whyNot: 'Cloud LLM/embedding APIs add external dependencies and latency while sending private files off-device.',
  },
  {
    topic: 'Original High-D vectors for math, 2D/3D for eyes',
    why: 'Preserves full semantic fidelity for cosine search, nearest neighbours, and K-means clustering.',
    whyNot: 'Dimensionality reduction discards information — using reduced coordinates for retrieval breaks accuracy.',
  },
  {
    topic: 'Pluggable Vector Store (NumPy + ChromaDB)',
    why: 'Learn from transparent .npy/.json exact search today, scale to HNSW graph search tomorrow with one toggle in Settings.',
    whyNot: 'Locking into a single storage format either hurts readability for learning or caps dataset scalability.',
  },
];

const ACCENT_STYLES: Record<
  string,
  { border: string; bg: string; badge: string; icon: string; ring: string }
> = {
  sky: {
    border: 'border-sky-500/60',
    bg: 'bg-sky-500/10',
    badge: 'bg-sky-500/15 text-sky-300',
    icon: 'text-sky-400',
    ring: 'ring-sky-500/30',
  },
  violet: {
    border: 'border-violet-500/60',
    bg: 'bg-violet-500/10',
    badge: 'bg-violet-500/15 text-violet-300',
    icon: 'text-violet-400',
    ring: 'ring-violet-500/30',
  },
  emerald: {
    border: 'border-emerald-500/60',
    bg: 'bg-emerald-500/10',
    badge: 'bg-emerald-500/15 text-emerald-300',
    icon: 'text-emerald-400',
    ring: 'ring-emerald-500/30',
  },
  amber: {
    border: 'border-amber-500/60',
    bg: 'bg-amber-500/10',
    badge: 'bg-amber-500/15 text-amber-300',
    icon: 'text-amber-400',
    ring: 'ring-amber-500/30',
  },
  indigo: {
    border: 'border-indigo-500/60',
    bg: 'bg-indigo-500/10',
    badge: 'bg-indigo-500/15 text-indigo-300',
    icon: 'text-indigo-400',
    ring: 'ring-indigo-500/30',
  },
  rose: {
    border: 'border-rose-500/60',
    bg: 'bg-rose-500/10',
    badge: 'bg-rose-500/15 text-rose-300',
    icon: 'text-rose-400',
    ring: 'ring-rose-500/30',
  },
};

interface ArchitectureDiagramProps {
  documentCount: number;
  totalChunkCount: number;
  totalVectorCount: number;
  collectionCount: number;
  modelCount?: number;
}

export function ArchitectureDiagram({
  documentCount,
  totalChunkCount,
  totalVectorCount,
  collectionCount,
  modelCount,
}: ArchitectureDiagramProps) {
  const [mode, setMode] = useState<PipelineMode>('ingestion');
  const [selectedId, setSelectedId] = useState<string>(INGESTION_NODES[0].id);

  const wikiQuery = useQuery({
    queryKey: ['wiki-terms'],
    queryFn: fetchWikiTerms,
  });

  const nodes = mode === 'ingestion' ? INGESTION_NODES : RETRIEVAL_NODES;
  const selectedIndex = Math.max(
    0,
    nodes.findIndex((n) => n.id === selectedId),
  );
  const selectedNode = nodes[selectedIndex];
  const activeStyle = ACCENT_STYLES[selectedNode.accent] ?? ACCENT_STYLES.indigo;

  const autoMatchedTerms = useMemo(() => {
    const allTerms = wikiQuery.data?.terms ?? [];
    const blockText = [
      selectedNode.title,
      selectedNode.subtitle,
      selectedNode.tech,
      selectedNode.whatItIs,
      ...selectedNode.howItWorks,
      ...selectedNode.decisions.flatMap((d) => [d.topic, d.why, d.whyNot]),
    ].join(' ');
    return matchWikiTermsInText(blockText, allTerms);
  }, [selectedNode, wikiQuery.data?.terms]);

  const liveBadgeFor = (nodeId: string): string | null => {
    if (nodeId === 'ingest-upload') return `${documentCount} docs`;
    if (nodeId === 'ingest-chunk') return `${totalChunkCount} chunks`;
    if (nodeId === 'ingest-embed' || nodeId === 'query-embed') {
      return typeof modelCount === 'number' ? `${modelCount} local` : null;
    }
    if (nodeId === 'ingest-store') {
      return `${totalVectorCount} vec · ${collectionCount} col`;
    }
    return null;
  };

  const handleModeSwitch = (nextMode: PipelineMode) => {
    setMode(nextMode);
    setSelectedId(
      nextMode === 'ingestion' ? INGESTION_NODES[0].id : RETRIEVAL_NODES[0].id,
    );
  };

  const goStep = (delta: number) => {
    const nextIdx = (selectedIndex + delta + nodes.length) % nodes.length;
    setSelectedId(nodes[nextIdx].id);
  };

  return (
    <section className="space-y-4 rounded-lg border border-zinc-800 bg-zinc-900/40 p-5">
      {/* Header & Pipeline Switcher */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-medium text-zinc-100">
            <Layers className="h-4 w-4 text-indigo-400" />
            Interactive RAG Architecture Explorer
          </h2>
          <p className="mt-1 text-xs text-zinc-400">
            Click any stage below to learn what it does, how it is wired in this app, and why each design choice was made.
          </p>
        </div>

        <div className="inline-flex rounded-md border border-zinc-800 bg-zinc-950 p-0.5 text-xs">
          <button
            type="button"
            onClick={() => handleModeSwitch('ingestion')}
            className={`rounded px-3 py-1.5 font-medium transition-colors ${
              mode === 'ingestion'
                ? 'bg-indigo-600 text-white'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            1. Ingestion Flow
          </button>
          <button
            type="button"
            onClick={() => handleModeSwitch('retrieval')}
            className={`rounded px-3 py-1.5 font-medium transition-colors ${
              mode === 'retrieval'
                ? 'bg-indigo-600 text-white'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            2. Query &amp; RAG Flow
          </button>
        </div>
      </div>

      {/* Interactive Node Flow */}
      <div className="overflow-x-auto pb-1">
        <div className="flex min-w-[780px] items-stretch gap-2">
          {nodes.map((node, idx) => {
            const Icon = node.icon;
            const style = ACCENT_STYLES[node.accent] ?? ACCENT_STYLES.indigo;
            const isSelected = node.id === selectedNode.id;
            const liveBadge = liveBadgeFor(node.id);

            return (
              <div key={node.id} className="flex flex-1 items-center gap-2">
                <button
                  type="button"
                  onClick={() => setSelectedId(node.id)}
                  className={`group flex h-full w-full flex-col rounded-lg border p-3.5 text-left transition-all ${
                    isSelected
                      ? `${style.border} ${style.bg} ring-2 ${style.ring}`
                      : 'border-zinc-800 bg-zinc-950/70 hover:border-zinc-700 hover:bg-zinc-900/90'
                  }`}
                >
                  <div className="flex w-full items-center justify-between gap-2">
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${style.badge}`}
                    >
                      {node.step}
                    </span>
                    <Icon className={`h-4 w-4 ${style.icon}`} />
                  </div>

                  <div className="mt-2.5 text-xs font-semibold text-zinc-100">
                    {node.title}
                  </div>
                  <div className="mt-0.5 text-[11px] leading-snug text-zinc-400">
                    {node.subtitle}
                  </div>

                  <div className="mt-auto pt-3 space-y-1">
                    <div className="font-mono text-[10px] text-zinc-500">
                      {node.tech}
                    </div>
                    {liveBadge && (
                      <div className="inline-block rounded border border-zinc-800 bg-zinc-900/90 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
                        {liveBadge}
                      </div>
                    )}
                  </div>
                </button>

                {idx < nodes.length - 1 && (
                  <ArrowRight className="h-4 w-4 shrink-0 text-zinc-600" />
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Golden Rule Callout */}
      <div className="flex items-start gap-2.5 rounded-md border border-amber-500/30 bg-amber-500/5 px-3.5 py-2.5 text-xs text-amber-200/90">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
        <span>
          <strong className="font-semibold text-amber-300">Core Invariant:</strong>{' '}
          2D / 3D coordinates (PCA &amp; UMAP) are strictly for visualisation. All cosine similarity search, nearest-neighbour lookup, and clustering run exclusively on the original high-dimensional embeddings.
        </span>
      </div>

      {/* Selected Node Detail Inspector (fixed min-height prevents layout jumping) */}
      <div className="min-h-[340px] rounded-lg border border-zinc-800 bg-zinc-950/70 p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800/80 pb-3">
          <div className="flex items-center gap-2.5">
            <span
              className={`rounded px-2 py-0.5 font-mono text-xs font-semibold ${activeStyle.badge}`}
            >
              STEP {selectedNode.step}
            </span>
            <h3 className="text-sm font-semibold text-zinc-100">
              {selectedNode.title}
            </h3>
            <span className="font-mono text-[11px] text-zinc-500">
              {selectedNode.tech}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => goStep(-1)}
              className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              Prev
            </button>
            <button
              type="button"
              onClick={() => goStep(1)}
              className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800"
            >
              Next
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="space-y-3 lg:col-span-5">
            <div>
              <div className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                What it is
              </div>
              <p className="mt-1 text-xs leading-relaxed text-zinc-300">
                {selectedNode.whatItIs}
              </p>
            </div>

            <div>
              <div className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                How it works here
              </div>
              <ul className="mt-1.5 space-y-1.5 text-xs text-zinc-300">
                {selectedNode.howItWorks.map((item) => (
                  <li key={item} className="flex items-start gap-2">
                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-indigo-400" />
                    <span className="leading-relaxed">{item}</span>
                  </li>
                ))}
              </ul>
            </div>

            {autoMatchedTerms.length > 0 && (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                    Mini-Wiki (auto-detected · click to read)
                  </span>
                  <span className="font-mono text-[10px] text-zinc-500">
                    {autoMatchedTerms.length} matched
                  </span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {autoMatchedTerms.map((entry) => (
                    <WikiTerm key={entry.key} entry={entry} />
                  ))}
                </div>
              </div>
            )}

            <div className="rounded border border-zinc-800/80 bg-zinc-900/50 px-3 py-2 font-mono text-[11px] text-zinc-400">
              <span className="text-zinc-500">Explore: </span>
              {selectedNode.whereToLook}
            </div>
          </div>

          <div className="space-y-2.5 lg:col-span-7">
            <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
              <Scale className="h-3.5 w-3.5 text-indigo-400" />
              Design Decisions — Why &amp; Why Not
            </div>
            <div className="space-y-2.5">
              {selectedNode.decisions.map((decision) => (
                <div
                  key={decision.topic}
                  className="rounded-md border border-zinc-800 bg-zinc-900/50 p-3 space-y-2"
                >
                  <div className="text-xs font-medium text-zinc-100">
                    {decision.topic}
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    <div className="rounded border border-emerald-500/20 bg-emerald-500/5 p-2 text-[11px] leading-relaxed text-zinc-300">
                      <div className="mb-0.5 flex items-center gap-1 font-medium text-emerald-400">
                        <CheckCircle2 className="h-3 w-3" />
                        Why
                      </div>
                      {decision.why}
                    </div>
                    <div className="rounded border border-rose-500/20 bg-rose-500/5 p-2 text-[11px] leading-relaxed text-zinc-300">
                      <div className="mb-0.5 flex items-center gap-1 font-medium text-rose-400">
                        <XCircle className="h-3 w-3" />
                        Why not the alternative
                      </div>
                      {decision.whyNot}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* System-wide Architecture Decisions (static across flows & steps) */}
      <div className="border-t border-zinc-800/80 pt-5">
        <div className="rounded-lg border border-zinc-800/80 bg-zinc-950/35 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-xs font-medium text-zinc-200">
              <Scale className="h-3.5 w-3.5 text-emerald-400" />
              System-Wide Architecture Decisions
            </div>
            <span className="rounded border border-zinc-800 bg-zinc-900/80 px-2 py-0.5 font-mono text-[10px] text-zinc-400">
              Applies to entire app
            </span>
          </div>
          <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
            {SYSTEM_DECISIONS.map((decision) => (
              <div
                key={decision.topic}
                className="rounded-md border border-zinc-800/80 bg-zinc-950/70 p-3 space-y-1.5"
              >
                <div className="text-xs font-medium text-zinc-200">
                  {decision.topic}
                </div>
                <p className="text-[11px] leading-relaxed text-emerald-300/90">
                  <strong className="font-medium text-emerald-400">Why:</strong>{' '}
                  {decision.why}
                </p>
                <p className="text-[11px] leading-relaxed text-zinc-400">
                  <strong className="font-medium text-rose-400/90">Why not:</strong>{' '}
                  {decision.whyNot}
                </p>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
