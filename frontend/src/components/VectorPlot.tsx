import { useEffect, useRef, useState } from 'react';
import Plotly from 'plotly.js-dist-min';
import {
  BoxSelect,
  Hand,
  Orbit,
  RotateCcw,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { hexToRgba, PLOT_PALETTE } from '../constants/palette';
import { getDocShape2D, getDocShape3D } from '../constants/shapes';
import type {
  ProjectedPoint,
  ProjectionAlgorithm,
  VectorColorBy,
} from '../types/api';

interface SearchMatchHighlight {
  chunk_id: string;
  rank: number;
  similarity_score: number;
}

interface QueryPlotPoint {
  x: number;
  y: number;
  z?: number | null;
  query?: string;
}

interface VectorPlotProps {
  points: ProjectedPoint[];
  dimensions: 2 | 3;
  algorithm?: ProjectionAlgorithm;
  selectedChunkId: string | null;
  onSelectChunk: (chunkId: string) => void;
  revisionKey?: string;
  showLabels?: boolean;
  docColorMap?: Record<string, string>;
  docShapeIndexMap?: Record<string, number>;
  colorBy?: VectorColorBy;
  queryPoint?: QueryPlotPoint | null;
  searchMatches?: SearchMatchHighlight[];
}

interface Camera3D {
  eye: { x: number; y: number; z: number };
  center: { x: number; y: number; z: number };
  up: { x: number; y: number; z: number };
}

interface PlotlyNode extends HTMLDivElement {
  _fullLayout?: {
    xaxis?: { range?: [number, number] };
    yaxis?: { range?: [number, number] };
    scene?: {
      camera?: Partial<Camera3D>;
      _scene?: {
        getCamera?: () => Partial<Camera3D> | undefined;
      };
    };
  };
  on?: (
    event: string,
    cb: (data: { points?: Array<{ customdata?: string }> }) => void,
  ) => void;
  removeAllListeners?: (event: string) => void;
}

function cloneCamera3D(cam?: Partial<Camera3D>): Camera3D {
  return {
    eye: {
      x: cam?.eye?.x ?? 1.55,
      y: cam?.eye?.y ?? 1.55,
      z: cam?.eye?.z ?? 1.15,
    },
    center: {
      x: cam?.center?.x ?? 0,
      y: cam?.center?.y ?? 0,
      z: cam?.center?.z ?? 0,
    },
    up: {
      x: cam?.up?.x ?? 0,
      y: cam?.up?.y ?? 0,
      z: cam?.up?.z ?? 1,
    },
  };
}

function escapeHtml(text: string): string {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function truncatePreview(text: string, maxLen = 84): string {
  const clean = text.trim().replaceAll(/\s+/g, ' ');
  if (clean.length <= maxLen) return clean;
  return `${clean.slice(0, maxLen - 1)}…`;
}

/**
 * Always return a fresh axis object because Plotly mutates layout axis
 * objects in place (e.g., attaching `range` and `autorange` during pan/zoom).
 */
function createAxis2D(title: string, uirevision: string): Partial<Plotly.LayoutAxis> {
  return {
    uirevision,
    title: {
      text: title,
      font: {
        size: 10,
        color: 'rgba(161, 161, 170, 0.5)',
        family: 'ui-monospace, SFMono-Regular, Menlo, monospace',
      },
      standoff: 6,
    },
    showgrid: true,
    gridcolor: 'rgba(255, 255, 255, 0.045)',
    gridwidth: 1,
    zeroline: true,
    zerolinecolor: 'rgba(255, 255, 255, 0.1)',
    zerolinewidth: 1,
    showline: false,
    ticks: '',
    nticks: 6,
    showticklabels: true,
    tickfont: {
      size: 10,
      color: 'rgba(161, 161, 170, 0.42)',
      family: 'ui-monospace, SFMono-Regular, Menlo, monospace',
    },
  };
}

function createAxis3D(title: string, uirevision: string) {
  return {
    uirevision,
    title: {
      text: title,
      font: {
        size: 10,
        color: 'rgba(161, 161, 170, 0.55)',
        family: 'ui-monospace, SFMono-Regular, Menlo, monospace',
      },
    },
    visible: true,
    showbackground: true,
    backgroundcolor: 'rgba(18, 18, 28, 0.5)',
    showgrid: true,
    gridcolor: 'rgba(255, 255, 255, 0.06)',
    gridwidth: 1,
    zeroline: true,
    zerolinecolor: 'rgba(255, 255, 255, 0.12)',
    showline: false,
    showticklabels: false,
    showspikes: true,
    spikecolor: 'rgba(129, 140, 248, 0.45)',
    spikethickness: 1,
    spikesides: false,
  };
}

function buildHoverText(
  pt: ProjectedPoint,
  match?: SearchMatchHighlight,
  colorBy: VectorColorBy = 'document',
): string {
  const filename = escapeHtml(pt.filename);
  const title = escapeHtml(pt.heading || pt.filename);
  const snippet = escapeHtml(truncatePreview(pt.text_preview));
  const matchLine = match
    ? `<span style="color:${match.rank <= 3 ? '#34d399' : '#fbbf24'};font-size:11px;font-weight:600">Rank #${match.rank} · Similarity ${match.similarity_score.toFixed(3)}</span>`
    : '';
  const clusterLine =
    colorBy === 'cluster'
      ? `<span style="color:#a78bfa;font-size:11px">Semantic Cluster #${pt.cluster_id + 1}</span>`
      : '';
  return [
    `<span style="color:#94a3b8;font-size:11px">${filename}</span>`,
    `<b style="color:#f4f4f5;font-size:13px">${title}</b>`,
    matchLine,
    clusterLine,
    `<span style="color:#818cf8;font-size:11px">Chunk #${pt.chunk_index} · Lines ${pt.start_line}–${pt.end_line}</span>`,
    snippet
      ? `<span style="color:#a1a1aa;font-size:11px">${snippet}</span>`
      : '',
  ]
    .filter(Boolean)
    .join('<br>');
}

export function VectorPlot({
  points,
  dimensions,
  algorithm = 'pca',
  selectedChunkId,
  onSelectChunk,
  revisionKey = 'default',
  showLabels = false,
  docColorMap,
  docShapeIndexMap,
  colorBy = 'document',
  queryPoint = null,
  searchMatches,
}: VectorPlotProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const onSelectRef = useRef(onSelectChunk);
  const camera3DRef = useRef<{ uirev: string; camera: Camera3D } | null>(null);
  useEffect(() => {
    onSelectRef.current = onSelectChunk;
  }, [onSelectChunk]);

  const [dragMode2D, setDragMode2D] = useState<'pan' | 'zoom'>('pan');
  const [dragMode3D, setDragMode3D] = useState<'orbit' | 'pan'>('orbit');

  useEffect(() => {
    const el = containerRef.current as PlotlyNode | null;
    if (!el) return;

    const uirev = `${revisionKey}-${dimensions}`;
    const hasSearch = Boolean(searchMatches && searchMatches.length > 0);
    const matchByChunk = new Map<string, SearchMatchHighlight>();
    for (const m of searchMatches ?? []) {
      matchByChunk.set(m.chunk_id, m);
    }

    const fallbackDocIndex = new Map<string, number>();
    for (const pt of points) {
      if (!fallbackDocIndex.has(pt.document_id)) {
        fallbackDocIndex.set(pt.document_id, fallbackDocIndex.size);
      }
    }
    const getDocIndex = (docId: string): number =>
      docShapeIndexMap?.[docId] ?? fallbackDocIndex.get(docId) ?? 0;

    const groupedPoints = new Map<string, ProjectedPoint[]>();
    const groupKeyForPoint = (pt: ProjectedPoint): string => {
      if (colorBy === 'cluster') return `Cluster #${pt.cluster_id + 1}`;
      if (colorBy === 'section') return pt.heading || pt.filename;
      return pt.document_id;
    };
    for (const pt of points) {
      const key = groupKeyForPoint(pt);
      const list = groupedPoints.get(key) ?? [];
      list.push(pt);
      groupedPoints.set(key, list);
    }

    const traces: Plotly.Data[] = [];
    const resolvedColorByChunk = new Map<string, string>();
    let fallbackIdx = 0;

    const getPointColor = (pt: ProjectedPoint, groupColor: string): string => {
      if (!hasSearch) return groupColor;
      const match = matchByChunk.get(pt.chunk_id);
      if (!match) return '#52525b';
      return match.rank <= 3 ? '#34d399' : '#fbbf24';
    };

    for (const [groupKey, group] of groupedPoints.entries()) {
      const baseColor =
        colorBy === 'document'
          ? (docColorMap?.[groupKey] ??
            PLOT_PALETTE[fallbackIdx % PLOT_PALETTE.length])
          : colorBy === 'cluster'
            ? PLOT_PALETTE[group[0].cluster_id % PLOT_PALETTE.length]
            : PLOT_PALETTE[fallbackIdx % PLOT_PALETTE.length];
      fallbackIdx += 1;
      for (const p of group) {
        resolvedColorByChunk.set(p.chunk_id, baseColor);
      }

      const traceName =
        colorBy === 'document' ? (group[0]?.filename ?? groupKey) : groupKey;
      const hoverText = group.map((p) =>
        buildHoverText(p, matchByChunk.get(p.chunk_id), colorBy),
      );
      const pointLabels = group.map((p) => {
        const match = matchByChunk.get(p.chunk_id);
        return match ? `#${match.rank}` : `#${p.chunk_index}`;
      });
      const isSelected = group.map((p) => p.chunk_id === selectedChunkId);
      const pointColors = group.map((p) => getPointColor(p, baseColor));
      const pointSymbols2D = group.map((p) =>
        getDocShape2D(getDocIndex(p.document_id)),
      );
      const pointSymbols3D = group.map((p) =>
        getDocShape3D(getDocIndex(p.document_id)),
      );
      const markerSizes2D = group.map((p) => {
        if (p.chunk_id === selectedChunkId) return 14;
        const match = matchByChunk.get(p.chunk_id);
        if (match) return match.rank <= 3 ? 13 : 11;
        return hasSearch ? 7.5 : 9;
      });
      const markerSizes3D = group.map((p) => {
        if (p.chunk_id === selectedChunkId) return 12.5;
        const match = matchByChunk.get(p.chunk_id);
        if (match) return match.rank <= 3 ? 11.5 : 10;
        return hasSearch ? 6.5 : 8.5;
      });
      const markerColors3D = group.map((p, idx) => {
        const c = pointColors[idx];
        const match = matchByChunk.get(p.chunk_id);
        const alpha =
          p.chunk_id === selectedChunkId
            ? 1
            : hasSearch
              ? match
                ? 0.98
                : 0.34
              : selectedChunkId
                ? 0.58
                : 0.94;
        return hexToRgba(c, alpha);
      });
      const markerOpacities = group.map((p) => {
        const match = matchByChunk.get(p.chunk_id);
        if (p.chunk_id === selectedChunkId) return 1;
        if (hasSearch) return match ? 0.98 : 0.36;
        return selectedChunkId ? 0.65 : 0.94;
      });

      if (dimensions === 3) {
        // Subtle outer aura for depth cohesion; share hover/click metadata so the shaded halo is clickable in 3D
        if (!hasSearch) {
          traces.push({
            type: 'scatter3d',
            mode: 'markers',
            name: `${traceName}-aura`,
            showlegend: false,
            x: group.map((p) => p.x),
            y: group.map((p) => p.y),
            z: group.map((p) => p.z ?? 0),
            hovertext: hoverText,
            customdata: group.map((p) => p.chunk_id),
            hovertemplate: '%{hovertext}<extra></extra>',
            marker: {
              color: baseColor,
              size: 14,
              opacity: 0.12,
              line: { width: 0 },
            },
          } as Plotly.Data);
        }

        traces.push({
          type: 'scatter3d',
          mode: showLabels ? 'markers+text' : 'markers',
          name: traceName,
          x: group.map((p) => p.x),
          y: group.map((p) => p.y),
          z: group.map((p) => p.z ?? 0),
          text: pointLabels,
          textposition: 'top center',
          textfont: {
            size: 10,
            color: 'rgba(244, 244, 245, 0.8)',
            family: 'ui-monospace, SFMono-Regular, Menlo, monospace',
          },
          hovertext: hoverText,
          customdata: group.map((p) => p.chunk_id),
          hovertemplate: '%{hovertext}<extra></extra>',
          marker: {
            symbol: pointSymbols3D,
            color: markerColors3D,
            size: markerSizes3D,
            opacity: 0.96,
            line: {
              color: isSelected.map((sel) =>
                sel ? '#ffffff' : 'rgba(9, 9, 13, 0.78)',
              ),
              width: 1.25,
            },
          },
        } as Plotly.Data);
      } else {
        // Soft luminous cluster aura behind 2D markers
        traces.push({
          type: 'scatter',
          mode: 'markers',
          name: `${traceName}-aura`,
          showlegend: false,
          hoverinfo: 'skip',
          x: group.map((p) => p.x),
          y: group.map((p) => p.y),
          marker: {
            color: pointColors.map((c, idx) =>
              hexToRgba(
                c,
                hasSearch && !matchByChunk.has(group[idx].chunk_id) ? 0.04 : 0.15,
              ),
            ),
            size: hasSearch
              ? group.map((p) => (matchByChunk.has(p.chunk_id) ? 26 : 14))
              : 24,
            line: { width: 0 },
          },
        } as Plotly.Data);

        traces.push({
          type: 'scatter',
          mode: showLabels ? 'markers+text' : 'markers',
          name: traceName,
          x: group.map((p) => p.x),
          y: group.map((p) => p.y),
          text: pointLabels,
          textposition: 'top center',
          textfont: {
            size: 10,
            color: 'rgba(244, 244, 245, 0.78)',
            family: 'ui-monospace, SFMono-Regular, Menlo, monospace',
          },
          hovertext: hoverText,
          customdata: group.map((p) => p.chunk_id),
          hovertemplate: '%{hovertext}<extra></extra>',
          marker: {
            symbol: pointSymbols2D,
            color: pointColors,
            size: markerSizes2D,
            opacity: markerOpacities,
            line: {
              // Open symbols render using stroke color; keep cross/x edges subtle so fill color pops.
              color: isSelected.map((sel, idx) =>
                sel
                  ? '#ffffff'
                  : pointSymbols2D[idx].endsWith('-open')
                    ? pointColors[idx]
                    : '#09090d',
              ),
              width: isSelected.map((sel, idx) => {
                if (sel) return 2;
                const sym = pointSymbols2D[idx];
                if (sym.endsWith('-open')) return 2;
                if (sym === 'cross' || sym === 'x') return 0.75;
                return 1.5;
              }),
            },
          },
        } as Plotly.Data);
      }
    }

    // Subtle connector rays from query point to Top 3 matches
    if (queryPoint && hasSearch) {
      const top3 = points.filter((p) => {
        const m = matchByChunk.get(p.chunk_id);
        return m && m.rank <= 3;
      });
      for (const hit of top3) {
        if (dimensions === 3) {
          traces.push({
            type: 'scatter3d',
            mode: 'lines',
            showlegend: false,
            hoverinfo: 'skip',
            x: [queryPoint.x, hit.x],
            y: [queryPoint.y, hit.y],
            z: [queryPoint.z ?? 0, hit.z ?? 0],
            line: { color: 'rgba(52, 211, 153, 0.45)', width: 2 },
          } as Plotly.Data);
        } else {
          traces.push({
            type: 'scatter',
            mode: 'lines',
            showlegend: false,
            hoverinfo: 'skip',
            x: [queryPoint.x, hit.x],
            y: [queryPoint.y, hit.y],
            line: { color: 'rgba(52, 211, 153, 0.4)', width: 1.5, dash: 'dot' },
          } as Plotly.Data);
        }
      }
    }

    // Query diamond marker
    if (queryPoint) {
      const queryLabel = queryPoint.query
        ? escapeHtml(truncatePreview(queryPoint.query, 70))
        : 'Current query';
      if (dimensions === 3) {
        traces.push({
          type: 'scatter3d',
          mode: 'markers+text',
          name: 'Query',
          showlegend: false,
          x: [queryPoint.x],
          y: [queryPoint.y],
          z: [queryPoint.z ?? 0],
          text: ['QUERY'],
          textposition: 'top center',
          textfont: {
            size: 11,
            color: '#22d3ee',
            family: 'ui-monospace, SFMono-Regular, Menlo, monospace',
          },
          hovertext: [`<b style="color:#22d3ee">Query Vector</b><br>${queryLabel}`],
          hovertemplate: '%{hovertext}<extra></extra>',
          marker: {
            symbol: 'diamond',
            color: '#22d3ee',
            size: 11,
            line: { color: '#ffffff', width: 2 },
          },
        } as Plotly.Data);
      } else {
        traces.push({
          type: 'scatter',
          mode: 'markers',
          name: 'query-aura',
          showlegend: false,
          hoverinfo: 'skip',
          x: [queryPoint.x],
          y: [queryPoint.y],
          marker: {
            symbol: 'diamond',
            color: 'rgba(34, 211, 238, 0.18)',
            size: 32,
            line: { color: 'rgba(34, 211, 238, 0.6)', width: 1.5 },
          },
        } as Plotly.Data);
        traces.push({
          type: 'scatter',
          mode: 'markers+text',
          name: 'Query',
          showlegend: false,
          x: [queryPoint.x],
          y: [queryPoint.y],
          text: ['QUERY'],
          textposition: 'top center',
          textfont: {
            size: 11,
            color: '#22d3ee',
            family: 'ui-monospace, SFMono-Regular, Menlo, monospace',
          },
          hovertext: [`<b style="color:#22d3ee">Query Vector</b><br>${queryLabel}`],
          hovertemplate: '%{hovertext}<extra></extra>',
          marker: {
            symbol: 'diamond',
            color: '#22d3ee',
            size: 16,
            line: { color: '#ffffff', width: 2 },
          },
        } as Plotly.Data);
      }
    }

    // Dedicated selection reticle in both 2D and 3D
    if (selectedChunkId) {
      const selectedPoint = points.find((p) => p.chunk_id === selectedChunkId);
      if (selectedPoint) {
        const selColor =
          resolvedColorByChunk.get(selectedPoint.chunk_id) ?? '#818cf8';
        if (dimensions === 3) {
          traces.push({
            type: 'scatter3d',
            mode: showLabels ? 'markers' : 'markers+text',
            name: 'selected-halo',
            showlegend: false,
            x: [selectedPoint.x],
            y: [selectedPoint.y],
            z: [selectedPoint.z ?? 0],
            text: [`#${selectedPoint.chunk_index}`],
            textposition: 'top center',
            textfont: {
              size: 11,
              color: '#f4f4f5',
              family: 'ui-monospace, SFMono-Regular, Menlo, monospace',
            },
            hovertext: [
              buildHoverText(
                selectedPoint,
                matchByChunk.get(selectedPoint.chunk_id),
                colorBy,
              ),
            ],
            customdata: [selectedPoint.chunk_id],
            hovertemplate: '%{hovertext}<extra></extra>',
            marker: {
              color: hexToRgba(selColor, 0.24),
              size: 20,
              line: { color: '#ffffff', width: 2 },
            },
          } as Plotly.Data);
        } else {
          traces.push({
            type: 'scatter',
            mode: 'markers',
            name: 'selected-aura',
            showlegend: false,
            hoverinfo: 'skip',
            x: [selectedPoint.x],
            y: [selectedPoint.y],
            marker: {
              color: hexToRgba(selColor, 0.16),
              size: 32,
              line: { color: hexToRgba(selColor, 0.65), width: 1.5 },
            },
          } as Plotly.Data);

          traces.push({
            type: 'scatter',
            mode: showLabels ? 'markers' : 'markers+text',
            name: 'selected-ring',
            showlegend: false,
            hoverinfo: 'skip',
            x: [selectedPoint.x],
            y: [selectedPoint.y],
            text: [`#${selectedPoint.chunk_index}`],
            textposition: 'top center',
            textfont: {
              size: 11,
              color: '#ffffff',
              family: 'ui-monospace, SFMono-Regular, Menlo, monospace',
            },
            marker: {
              color: 'rgba(0,0,0,0)',
              size: 19,
              line: { color: '#ffffff', width: 2 },
            },
          } as Plotly.Data);
        }
      }
    }

    // Preserve live 3D WebGL camera across selection/label updates for the same space
    let activeCamera3D: Camera3D | undefined;
    if (dimensions === 3) {
      if (camera3DRef.current?.uirev === uirev) {
        const liveCam =
          el._fullLayout?.scene?._scene?.getCamera?.() ??
          el._fullLayout?.scene?.camera;
        if (liveCam?.eye) {
          camera3DRef.current = { uirev, camera: cloneCamera3D(liveCam) };
        }
      } else {
        camera3DRef.current = { uirev, camera: cloneCamera3D() };
      }
      activeCamera3D = cloneCamera3D(camera3DRef.current.camera);
    }

    const axisPrefix = algorithm === 'umap' ? 'UMAP' : 'PC';
    const layout: Partial<Plotly.Layout> = {
      autosize: true,
      uirevision: uirev,
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(9, 9, 13, 0.55)',
      font: { color: '#e4e4e7', family: 'Inter, system-ui, sans-serif', size: 12 },
      margin: dimensions === 3 ? { l: 0, r: 0, t: 0, b: 0 } : { l: 38, r: 14, t: 14, b: 34 },
      showlegend: false,
      dragmode: dimensions === 3 ? dragMode3D : dragMode2D,
      hoverlabel: {
        bgcolor: '#111116',
        bordercolor: '#3f3f46',
        align: 'left',
        font: { color: '#f4f4f5', size: 12, family: 'Inter, system-ui, sans-serif' },
      },
      hovermode: 'closest',
      ...(dimensions === 3
        ? {
            scene: {
              uirevision: uirev,
              aspectmode: 'cube',
              camera: activeCamera3D,
              xaxis: createAxis3D(`${axisPrefix} 1`, uirev),
              yaxis: createAxis3D(`${axisPrefix} 2`, uirev),
              zaxis: createAxis3D(`${axisPrefix} 3`, uirev),
              bgcolor: 'rgba(0,0,0,0)',
            },
          }
        : {
            xaxis: createAxis2D(`${axisPrefix} 1`, uirev),
            yaxis: createAxis2D(`${axisPrefix} 2`, uirev),
          }),
    };

    const config: Partial<Plotly.Config> = {
      responsive: false,
      displayModeBar: false,
      displaylogo: false,
      scrollZoom: true,
      doubleClick: 'reset',
    };

    let cancelled = false;
    let isPointerDown = false;

    const onPointerDown = () => {
      isPointerDown = true;
    };
    const onPointerUp = () => {
      isPointerDown = false;
    };
    el.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('pointerup', onPointerUp);

    const setPlotCursor = (cursorValue: string) => {
      if (isPointerDown) return;
      const dragLayer = el.querySelector<HTMLElement>('.nsewdrag');
      if (dragLayer) {
        dragLayer.style.cursor = cursorValue;
      }
    };

    void Plotly.react(el, traces, layout, config).then(() => {
      if (cancelled) return;

      el.removeAllListeners?.('plotly_click');
      el.removeAllListeners?.('plotly_hover');
      el.removeAllListeners?.('plotly_unhover');

      el.on?.('plotly_click', (eventData) => {
        const clickedId = eventData.points?.[0]?.customdata;
        if (typeof clickedId === 'string') {
          onSelectRef.current(clickedId);
        }
      });

      el.on?.('plotly_hover', (eventData) => {
        if (eventData.points?.some((p) => typeof p.customdata === 'string')) {
          setPlotCursor('pointer');
        }
      });

      el.on?.('plotly_unhover', () => {
        setPlotCursor('');
      });
    });

    return () => {
      cancelled = true;
      el.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointerup', onPointerUp);
    };
  }, [
    points,
    dimensions,
    algorithm,
    selectedChunkId,
    revisionKey,
    showLabels,
    docColorMap,
    docShapeIndexMap,
    colorBy,
    dragMode2D,
    dragMode3D,
    queryPoint,
    searchMatches,
  ]);

  useEffect(() => {
    const el = containerRef.current as PlotlyNode | null;
    if (!el) return;

    let frameId = 0;
    let lastWidth = el.clientWidth;
    let lastHeight = el.clientHeight;

    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect) return;
      const width = Math.round(rect.width);
      const height = Math.round(rect.height);
      if (Math.abs(width - lastWidth) <= 1 && Math.abs(height - lastHeight) <= 1) {
        return;
      }
      lastWidth = width;
      lastHeight = height;

      cancelAnimationFrame(frameId);
      frameId = requestAnimationFrame(() => {
        if (el.isConnected && el._fullLayout) {
          Plotly.Plots.resize(el);
        }
      });
    });
    observer.observe(el);

    return () => {
      cancelAnimationFrame(frameId);
      observer.disconnect();
      Plotly.purge(el);
    };
  }, []);

  const handleZoom2D = (factor: number) => {
    const el = containerRef.current as PlotlyNode | null;
    const xr = el?._fullLayout?.xaxis?.range;
    const yr = el?._fullLayout?.yaxis?.range;
    if (!el || !xr || !yr) return;

    const xMid = (xr[0] + xr[1]) / 2;
    const yMid = (yr[0] + yr[1]) / 2;
    const xHalf = ((xr[1] - xr[0]) / 2) * factor;
    const yHalf = ((yr[1] - yr[0]) / 2) * factor;

    void Plotly.relayout(el, {
      'xaxis.range': [xMid - xHalf, xMid + xHalf],
      'yaxis.range': [yMid - yHalf, yMid + yHalf],
    } as Partial<Plotly.Layout>);
  };

  const handleResetView = () => {
    const el = containerRef.current as PlotlyNode | null;
    if (!el) return;
    if (dimensions === 3) {
      const resetCam = cloneCamera3D();
      camera3DRef.current = {
        uirev: `${revisionKey}-${dimensions}`,
        camera: cloneCamera3D(resetCam),
      };
      void Plotly.relayout(el, {
        'scene.camera': resetCam,
      } as Partial<Plotly.Layout>);
    } else {
      void Plotly.relayout(el, {
        'xaxis.autorange': true,
        'yaxis.autorange': true,
      } as Partial<Plotly.Layout>);
    }
  };

  return (
    <div className="relative h-full w-full overflow-hidden rounded-lg bg-[#09090d] bg-[radial-gradient(ellipse_at_top,rgba(99,102,241,0.08),transparent_60%),radial-gradient(ellipse_at_bottom_right,rgba(56,189,248,0.06),transparent_60%)]">
      <div
        ref={containerRef}
        className="vector-plot-canvas h-full w-full"
      />

      {points.length === 0 && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
          <div className="rounded-lg border border-zinc-800 bg-zinc-900/80 px-4 py-2.5 text-xs text-zinc-400 backdrop-blur-sm">
            No visible vectors match the active document filter.
          </div>
        </div>
      )}

      {/* Sleek floating canvas toolbar */}
      <div className="absolute right-3 top-3 z-10 flex items-center gap-1 rounded-lg border border-zinc-800/90 bg-zinc-900/85 p-1 shadow-lg backdrop-blur-md">
        {dimensions === 2 ? (
          <>
            <button
              type="button"
              title="Pan (drag canvas)"
              onClick={() => setDragMode2D('pan')}
              className={`rounded-md p-1.5 transition-colors ${
                dragMode2D === 'pan'
                  ? 'bg-indigo-600/25 text-indigo-300'
                  : 'text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200'
              }`}
            >
              <Hand className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              title="Box zoom (drag region)"
              onClick={() => setDragMode2D('zoom')}
              className={`rounded-md p-1.5 transition-colors ${
                dragMode2D === 'zoom'
                  ? 'bg-indigo-600/25 text-indigo-300'
                  : 'text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200'
              }`}
            >
              <BoxSelect className="h-3.5 w-3.5" />
            </button>
            <div className="mx-0.5 h-4 w-px bg-zinc-800" />
            <button
              type="button"
              title="Zoom in"
              onClick={() => handleZoom2D(0.72)}
              className="rounded-md p-1.5 text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-zinc-200"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              title="Zoom out"
              onClick={() => handleZoom2D(1.38)}
              className="rounded-md p-1.5 text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-zinc-200"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
          </>
        ) : (
          <>
            <button
              type="button"
              title="Orbit camera"
              onClick={() => setDragMode3D('orbit')}
              className={`rounded-md p-1.5 transition-colors ${
                dragMode3D === 'orbit'
                  ? 'bg-indigo-600/25 text-indigo-300'
                  : 'text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200'
              }`}
            >
              <Orbit className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              title="Pan camera"
              onClick={() => setDragMode3D('pan')}
              className={`rounded-md p-1.5 transition-colors ${
                dragMode3D === 'pan'
                  ? 'bg-indigo-600/25 text-indigo-300'
                  : 'text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200'
              }`}
            >
              <Hand className="h-3.5 w-3.5" />
            </button>
          </>
        )}

        <div className="mx-0.5 h-4 w-px bg-zinc-800" />
        <button
          type="button"
          title="Reset view"
          onClick={handleResetView}
          className="rounded-md p-1.5 text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-zinc-200"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Subtle telemetry & interaction hint pill */}
      <div className="pointer-events-none absolute bottom-3 left-3 z-10 flex items-center gap-2 rounded-md border border-zinc-800/80 bg-zinc-900/75 px-2.5 py-1 font-mono text-[10px] text-zinc-400 backdrop-blur-md">
        <span className="text-zinc-200">
          {algorithm.toUpperCase()} · {dimensions}D · {points.length} pts
        </span>
        <span className="text-zinc-600">|</span>
        <span>
          {dimensions === 3
            ? 'Drag to orbit · Right-drag to pan · Scroll to zoom'
            : dragMode2D === 'pan'
              ? 'Drag to pan · Scroll to zoom · Click point to inspect'
              : 'Drag box to zoom · Double-click to reset'}
        </span>
      </div>
    </div>
  );
}
