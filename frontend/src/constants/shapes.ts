/**
 * Ordered marker shapes per document so document identity stays visually distinct
 * even when colour encodes semantic clusters or search match ranks.
 * 'diamond' is intentionally reserved exclusively for the Query vector marker.
 *
 * The first 7 shapes match Plotly's native scatter3d WebGL symbol set in the
 * exact same order so documents keep the same shape when switching between 2D and 3D.
 */
export const DOC_SHAPES_SHARED = [
  'circle',
  'square',
  'cross',
  'x',
  'circle-open',
  'square-open',
  'diamond-open',
] as const;

export const DOC_SHAPES_2D = [
  ...DOC_SHAPES_SHARED,
  'triangle-up',
  'hexagon',
  'star',
  'pentagon',
  'triangle-down',
  'octagon',
  'hexagram',
  'hourglass',
  'bowtie',
  'triangle-left',
  'triangle-right',
  'star-square',
  'star-triangle-up',
  'star-triangle-down',
  'circle-cross',
  'square-cross',
  'circle-x',
  'square-x',
  'hexagon2',
  'triangle-ne',
  'triangle-se',
  'triangle-sw',
  'triangle-nw',
] as const;

/**
 * Plotly scatter3d (WebGL) supports only these 7 non-Query native symbols.
 * Filled 'diamond' remains reserved for the Query vector marker.
 */
export const DOC_SHAPES_3D = DOC_SHAPES_SHARED;

export type DocShape2D = (typeof DOC_SHAPES_2D)[number];
export type DocShape3D = (typeof DOC_SHAPES_3D)[number];

export function getDocShape2D(docIndex: number): DocShape2D {
  return DOC_SHAPES_2D[Math.abs(docIndex) % DOC_SHAPES_2D.length];
}

export function getDocShape3D(docIndex: number): DocShape3D {
  return DOC_SHAPES_3D[Math.abs(docIndex) % DOC_SHAPES_3D.length];
}
