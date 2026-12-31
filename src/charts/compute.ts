/**
 * Scientific chart inputs from a CanonicalDataset.
 * Quantiles and IQR use Wasm type-7; no decorative chart types here.
 */

import type { CanonicalDataset, ColumnData } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { quantileType7 } from "../engine/api";
import { alloc, readI32, writeF64 } from "../engine/memory";
import { histogramUniform } from "../engine/density-api";
import type {
  CategoricalBarsChart,
  CorrelationHeatmapChart,
  HexbinChart,
  HistogramChart,
  MissingBarsChart,
  ScatterChart,
} from "./types";
import { computeCorrelationMatrix } from "../profiling/correlation";
import type { CorrMethod } from "../profiling/types";

const TOP_CATEGORIES = 20;
const FD_MIN_BINS = 1;
const FD_MAX_BINS = 100;

function requireCol(ds: CanonicalDataset, ref: string): ColumnData {
  const col =
    ds.columns.find((c) => c.meta.name === ref) ??
    ds.columns.find((c) => c.meta.id === ref);
  if (!col) throw new Error(`Unknown column: ${ref}`);
  return col;
}

function finiteNumeric(col: ColumnData): number[] {
  const out: number[] = [];
  for (let i = 0; i < col.values.length; i++) {
    if (!col.valid[i]) continue;
    const v = col.values[i];
    let n: number;
    if (typeof v === "number") n = v;
    else if (typeof v === "bigint") n = Number(v);
    else if (typeof v === "boolean") n = v ? 1 : 0;
    else continue;
    if (Number.isFinite(n)) out.push(n);
  }
  return out;
}

function sortViaWasm(exports: EngineExports, values: number[]): number[] {
  if (values.length === 0) return [];
  const n = values.length;
  const ptr = alloc(exports, n * 8);
  const idxPtr = alloc(exports, n * 4);
  writeF64(exports, ptr, values);
  const rc = exports.argsort(ptr, n, idxPtr);
  if (rc !== 0) throw new Error(`argsort failed: ${rc}`);
  const order = readI32(exports, idxPtr, n);
  return Array.from(order, (i) => values[i]!);
}

function baseMeta(ds: CanonicalDataset, columnNames: string[]) {
  return { datasetId: ds.id, datasetVersion: ds.version, datasetFingerprint: ds.fingerprint, columnNames };
}

/** Freedman–Diaconis bin count, clamped to [1, 100]. */
export function freedmanDiaconisBinCount(
  exports: EngineExports,
  finite: number[],
): number {
  const n = finite.length;
  if (n < 2) return FD_MIN_BINS;
  const sorted = sortViaWasm(exports, finite);
  const q1 = quantileType7(exports, sorted, 0.25);
  const q3 = quantileType7(exports, sorted, 0.75);
  const iqr = q3 - q1;
  const min = sorted[0]!;
  const max = sorted[n - 1]!;
  const range = max - min;
  if (range === 0 || iqr === 0) return FD_MIN_BINS;
  const width = (2 * iqr) / Math.cbrt(n);
  if (!(width > 0) || !Number.isFinite(width)) return FD_MIN_BINS;
  const bins = Math.ceil(range / width);
  return Math.min(FD_MAX_BINS, Math.max(FD_MIN_BINS, bins));
}

export function computeHistogram(
  exports: EngineExports,
  ds: CanonicalDataset,
  column: string,
  options: { binCount?: number } = {},
): HistogramChart {
  const col = requireCol(ds, column);
  const finite = finiteNumeric(col);
  const rule = options.binCount != null ? "user" : "freedman_diaconis";
  const binCount =
    options.binCount != null
      ? Math.min(FD_MAX_BINS, Math.max(FD_MIN_BINS, Math.floor(options.binCount)))
      : freedmanDiaconisBinCount(exports, finite);

  if (finite.length === 0) {
    return {
      kind: "histogram",
      ...baseMeta(ds, [col.meta.name]),
      binEdges: [0, 1],
      counts: [0],
      binCount: 1,
      rule,
    };
  }

  // numpy.histogram semantics in Wasm (last bin closed; constant → [v−½, v+½]).
  const { edges, counts } = histogramUniform(exports, finite, binCount);

  return {
    kind: "histogram",
    ...baseMeta(ds, [col.meta.name]),
    binEdges: edges,
    counts,
    binCount: counts.length,
    rule,
  };
}

export function computeMissingBars(ds: CanonicalDataset): MissingBarsChart {
  const columns = ds.columns.map((c) => c.meta.name);
  const missingCounts = ds.columns.map(
    (c) => c.valid.reduce((a, ok) => a + (ok ? 0 : 1), 0),
  );
  return {
    kind: "missing_bars",
    ...baseMeta(ds, columns),
    columns,
    missingCounts,
    rowCount: ds.rowIds.length,
  };
}

export function computeScatter(
  ds: CanonicalDataset,
  xColumn: string,
  yColumn: string,
): ScatterChart {
  const xc = requireCol(ds, xColumn);
  const yc = requireCol(ds, yColumn);
  const x: number[] = [];
  const y: number[] = [];
  const rowIndices: number[] = [];
  for (let i = 0; i < ds.rowIds.length; i++) {
    if (!xc.valid[i] || !yc.valid[i]) continue;
    const xv = toNum(xc.values[i]);
    const yv = toNum(yc.values[i]);
    if (xv === null || yv === null) continue;
    if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
    x.push(xv);
    y.push(yv);
    rowIndices.push(i);
  }
  return {
    kind: "scatter",
    ...baseMeta(ds, [xc.meta.name, yc.meta.name]),
    x,
    y,
    rowIndices,
  };
}

function toNum(
  v: ColumnData["values"][number] | undefined,
): number | null {
  if (v === undefined) return null;
  if (typeof v === "number") return v;
  if (typeof v === "bigint") return Number(v);
  if (typeof v === "boolean") return v ? 1 : 0;
  return null;
}

export function computeCategoricalBars(
  ds: CanonicalDataset,
  column: string,
  options: { topN?: number } = {},
): CategoricalBarsChart {
  const col = requireCol(ds, column);
  const topN = options.topN ?? TOP_CATEGORIES;
  const counts = new Map<string, number>();
  for (let i = 0; i < col.values.length; i++) {
    if (!col.valid[i]) continue;
    const v = col.values[i];
    if (v === undefined) continue;
    const key =
      typeof v === "string"
        ? v
        : typeof v === "bigint"
          ? v.toString()
          : typeof v === "boolean"
            ? v
              ? "true"
              : "false"
            : typeof v === "number"
              ? String(v)
              : String((v as { epochMs: number }).epochMs);
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  const sorted = [...counts.entries()].sort((a, b) => {
    if (b[1] !== a[1]) return b[1] - a[1];
    return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0;
  });
  const top = sorted.slice(0, topN);
  const rest = sorted.slice(topN);
  const otherCount = rest.reduce((a, [, c]) => a + c, 0);
  const categories = top.map(([k]) => k);
  const catCounts = top.map(([, c]) => c);
  if (otherCount > 0) {
    categories.push("Other");
    catCounts.push(otherCount);
  }
  return {
    kind: "categorical_bars",
    ...baseMeta(ds, [col.meta.name]),
    categories,
    counts: catCounts,
    otherCount,
    topN,
  };
}

/** Cube-round axial hex coordinates (flat-top). */
function hexRound(q: number, r: number): { q: number; r: number } {
  const s = -q - r;
  let rq = Math.round(q);
  let rr = Math.round(r);
  const rs = Math.round(s);
  const qDiff = Math.abs(rq - q);
  const rDiff = Math.abs(rr - r);
  const sDiff = Math.abs(rs - s);
  if (qDiff > rDiff && qDiff > sDiff) rq = -rr - rs;
  else if (rDiff > sDiff) rr = -rq - rs;
  return { q: rq, r: rr };
}

const SQRT3 = Math.sqrt(3);

function axialToPixel(q: number, r: number, size: number): { x: number; y: number } {
  return {
    x: size * (SQRT3 * q + (SQRT3 / 2) * r),
    y: size * ((3 / 2) * r),
  };
}

/**
 * Hexbin density for two numeric columns.
 * Flat-top hexes; gridSize is the approximate number of hexes along the longer axis.
 */
export function computeHexbin(
  ds: CanonicalDataset,
  xColumn: string,
  yColumn: string,
  options: { gridSize?: number } = {},
): HexbinChart {
  const gridSize = options.gridSize ?? 20;
  if (!(gridSize >= 2 && gridSize <= 100)) {
    throw new Error("hexbin gridSize must be in [2, 100]");
  }
  const scatter = computeScatter(ds, xColumn, yColumn);
  const n = scatter.x.length;
  if (n === 0) {
    return {
      kind: "hexbin",
      ...baseMeta(ds, scatter.columnNames),
      centersX: [],
      centersY: [],
      counts: [],
      hexRadius: 1,
      nFinite: 0,
      gridSize,
    };
  }
  let xmin = Infinity;
  let xmax = -Infinity;
  let ymin = Infinity;
  let ymax = -Infinity;
  for (let i = 0; i < n; i++) {
    const xv = scatter.x[i]!;
    const yv = scatter.y[i]!;
    if (xv < xmin) xmin = xv;
    if (xv > xmax) xmax = xv;
    if (yv < ymin) ymin = yv;
    if (yv > ymax) ymax = yv;
  }
  // Normalize both axes to [0, 1] first, so hexagons cover the same share of
  // each axis whatever the units.
  const dx = xmax - xmin || 1;
  const dy = ymax - ymin || 1;
  const size = 1 / (gridSize * SQRT3);
  const counts = new Map<string, { q: number; r: number; c: number }>();
  for (let i = 0; i < n; i++) {
    const px = (scatter.x[i]! - xmin) / dx;
    const py = (scatter.y[i]! - ymin) / dy;
    const q = ((SQRT3 / 3) * px - (1 / 3) * py) / size;
    const r = ((2 / 3) * py) / size;
    const h = hexRound(q, r);
    const key = `${h.q},${h.r}`;
    const cur = counts.get(key);
    if (cur) cur.c += 1;
    else counts.set(key, { q: h.q, r: h.r, c: 1 });
  }
  const centersX: number[] = [];
  const centersY: number[] = [];
  const binCounts: number[] = [];
  for (const cell of counts.values()) {
    const p = axialToPixel(cell.q, cell.r, size);
    centersX.push(xmin + p.x * dx);
    centersY.push(ymin + p.y * dy);
    binCounts.push(cell.c);
  }
  return {
    kind: "hexbin",
    ...baseMeta(ds, scatter.columnNames),
    centersX,
    centersY,
    counts: binCounts,
    hexRadius: size,
    nFinite: n,
    gridSize,
    xRange: [xmin, xmin + dx],
    yRange: [ymin, ymin + dy],
  };
}

/** Correlation matrix. */
export function computeCorrelationHeatmap(
  exports: EngineExports,
  ds: CanonicalDataset,
  options: {
    method?: CorrMethod;
    columns?: string[];
  } = {},
): CorrelationHeatmapChart {
  const method = options.method ?? "pearson";
  const mat = computeCorrelationMatrix(exports, ds, {
    method,
    ...(options.columns ? { columns: options.columns } : {}),
  });
  const n = mat.columnNames.length;
  const matrix: Array<Array<number | null>> = Array.from(
    { length: n },
    () => Array.from({ length: n }, () => null),
  );
  const pairwiseCounts: number[][] = Array.from({ length: n }, () =>
    Array.from({ length: n }, () => 0),
  );
  const undefinedReasons: Array<Array<string | null>> = Array.from(
    { length: n },
    () => Array.from({ length: n }, () => null),
  );
  for (const c of mat.cells) {
    matrix[c.i]![c.j] = c.value;
    pairwiseCounts[c.i]![c.j] = c.pairwiseCount;
    undefinedReasons[c.i]![c.j] = c.undefinedReason;
  }
  return {
    kind: "correlation_heatmap",
    ...baseMeta(ds, mat.columnNames),
    method,
    matrix,
    pairwiseCounts,
    undefinedReasons,
  };
}
