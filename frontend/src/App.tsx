import { useState } from 'react';
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query';
import { AppShell } from './layouts/AppShell';
import { DocumentsPage } from './pages/DocumentsPage';
import { ExperimentsPage } from './pages/ExperimentsPage';
import { ModelsPage } from './pages/ModelsPage';
import { OverviewPage } from './pages/OverviewPage';
import { SemanticSearchPage } from './pages/SemanticSearchPage';
import { SettingsPage } from './pages/SettingsPage';
import { VectorExplorerPage } from './pages/VectorExplorerPage';
import { fetchHealth, fetchOllamaStatus, listCollections, listDocuments } from './services/api';
import type { NavSectionId } from './types/api';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
});

function DashboardApp() {
  const [activeSection, setActiveSection] = useState<NavSectionId>('overview');

  const healthQuery = useQuery({
    queryKey: ['health'],
    queryFn: fetchHealth,
  });

  const ollamaQuery = useQuery({
    queryKey: ['ollama-status'],
    queryFn: fetchOllamaStatus,
  });

  const docsQuery = useQuery({
    queryKey: ['documents'],
    queryFn: listDocuments,
  });

  const collectionsQuery = useQuery({
    queryKey: ['collections'],
    queryFn: listCollections,
  });

  const documents = docsQuery.data?.documents ?? [];
  const totalChunkCount = documents.reduce((sum, doc) => sum + doc.chunk_count, 0);
  const collections = collectionsQuery.data?.collections ?? [];
  const totalVectorCount = collections.reduce((sum, col) => sum + col.vector_count, 0);

  const handleRefresh = () => {
    void healthQuery.refetch();
    void ollamaQuery.refetch();
    void docsQuery.refetch();
    void collectionsQuery.refetch();
  };

  return (
    <AppShell
      activeSection={activeSection}
      onSelectSection={setActiveSection}
      backendConnected={healthQuery.data?.status === 'ok'}
      ollamaConnected={Boolean(ollamaQuery.data?.connected)}
    >
      {activeSection === 'overview' && (
        <OverviewPage
          health={healthQuery.data}
          healthLoading={healthQuery.isLoading}
          healthError={healthQuery.error}
          ollama={ollamaQuery.data}
          ollamaLoading={ollamaQuery.isLoading}
          documentCount={documents.length}
          totalChunkCount={totalChunkCount}
          collectionCount={collections.length}
          totalVectorCount={totalVectorCount}
          onRefresh={handleRefresh}
        />
      )}
      {activeSection === 'documents' && <DocumentsPage />}
      {activeSection === 'vector-explorer' && <VectorExplorerPage />}
      {activeSection === 'semantic-search' && <SemanticSearchPage />}
      {activeSection === 'experiments' && <ExperimentsPage />}
      {activeSection === 'models' && <ModelsPage />}
      {activeSection === 'settings' && <SettingsPage />}
    </AppShell>
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <DashboardApp />
    </QueryClientProvider>
  );
}
