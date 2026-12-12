import type { ReactNode } from 'react';
import {
  Cpu,
  FileText,
  FlaskConical,
  LayoutDashboard,
  ScatterChart,
  Search,
  Settings,
} from 'lucide-react';
import type { NavSectionId } from '../types/api';

interface NavItem {
  id: NavSectionId;
  label: string;
  icon: typeof LayoutDashboard;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'documents', label: 'Documents', icon: FileText },
  { id: 'models', label: 'Model Config', icon: Cpu },
  { id: 'vector-explorer', label: 'Vector Explorer', icon: ScatterChart },
  { id: 'semantic-search', label: 'Semantic Search', icon: Search },
  { id: 'experiments', label: 'Experiments', icon: FlaskConical },
  { id: 'settings', label: 'Settings', icon: Settings },
];

interface AppShellProps {
  activeSection: NavSectionId;
  onSelectSection: (section: NavSectionId) => void;
  backendConnected: boolean;
  ollamaConnected: boolean;
  children: ReactNode;
}

function StatusDot({ active }: { active: boolean }) {
  return (
    <span
      className={`inline-block h-2 w-2 rounded-full ${
        active ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.6)]' : 'bg-rose-500'
      }`}
    />
  );
}

export function AppShell({
  activeSection,
  onSelectSection,
  backendConnected,
  ollamaConnected,
  children,
}: AppShellProps) {
  return (
    <div className="flex h-screen w-screen overflow-hidden bg-zinc-950 text-zinc-100">
      <aside className="flex w-64 shrink-0 flex-col border-r border-zinc-800/80 bg-zinc-900/50">
        <div className="flex h-14 items-center gap-2.5 border-b border-zinc-800/80 px-4">
          <img
            src="/logo.svg"
            alt="RAG Vector Visualiser"
            className="h-7 w-7 shrink-0"
          />
          <div className="leading-tight">
            <div className="text-sm font-semibold tracking-tight text-zinc-100">
              RAG Vector Visualiser
            </div>
            <div className="text-[11px] text-zinc-500">Local Vector Workbench</div>
          </div>
        </div>

        <nav className="flex-1 space-y-1 p-3">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = item.id === activeSection;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectSection(item.id)}
                className={`flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-left text-sm transition-colors ${
                  isActive
                    ? 'bg-zinc-800 text-zinc-100 font-medium'
                    : 'text-zinc-400 hover:bg-zinc-800/50 hover:text-zinc-200'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="space-y-2 border-t border-zinc-800/80 p-4 text-xs">
          <div className="flex items-center justify-between text-zinc-400">
            <span>FastAPI Backend</span>
            <span className="flex items-center gap-1.5 font-mono text-[11px] text-zinc-300">
              <StatusDot active={backendConnected} />
              {backendConnected ? 'online' : 'offline'}
            </span>
          </div>
          <div className="flex items-center justify-between text-zinc-400">
            <span>Ollama Local</span>
            <span className="flex items-center gap-1.5 font-mono text-[11px] text-zinc-300">
              <StatusDot active={ollamaConnected} />
              {ollamaConnected ? 'connected' : 'offline'}
            </span>
          </div>
        </div>
      </aside>

      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto w-full max-w-[1680px] p-6">{children}</div>
      </main>
    </div>
  );
}
