/**
 * Scientific chart inputs from a CanonicalDataset (P-34 + ECDF).
 * Quantiles and IQR use Wasm type-7; no decorative chart types here.
 */

import type { CanonicalDataset, ColumnData } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { quantileType7 } from "../engine/api";
import { alloc, readI32, writeF64 } from "../engine/memory";
import { fitAgglomerative } from "../engine/agglomerative-api";
import { gaussianKde, histogramUniform, kdeBandwidth, type BandwidthRule } from "../engine/density-api";
import { fisherYatesIndices } from "../preprocessing/splits/prng-shuffle";
import type { SessionResult } from "../training/session";
import type {
  BoxPlotChart,
  CategoricalBarsChart,
  CorrelationHeatmapChart,
  DendrogramChart,
  EcdfChart,
  HexbinChart,
  HistogramChart,
  MetricBarsChart,
  MissingBarsChart,
  PairPlotChart,
  ProfileTableChart,
  QqNormalChart,
  ResidualVsFeatureChart,
  ScatterChart,
  ViolinChart,
} from "./types";
import { profileDataset } from "../profiling/profile";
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

function baseMeta(
  ds: CanonicalDataset,
  columnNames: string[],
  stageLabel: string,
) {
  return {
    datasetId: ds.id,
    datasetVersion: ds.version,
    datasetFingerprint: ds.fingerprint,
    columnNames,
    stageLabel,
  };
}

/** Freedman–Diaconis bin count, clamped to [1, 100] (P-34). */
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
  options: { binCount?: number; stageLabel?: string } = {},
): HistogramChart {
  const col = requireCol(ds, column);
  const finite = finiteNumeric(col);
  const rule = options.binCount != null ? "user" : "freedman_diaconis";
  const binCount =
    options.binCount != null
      ? Math.min(FD_MAX_BINS, Math.max(FD_MIN_BINS, Math.floor(options.binCount)))
      : freedmanDiaconisBinCount(exports, finite);
  const stage = options.stageLabel ?? "exploration";

  if (finite.length === 0) {
    return {
      kind: "histogram",
      ...baseMeta(ds, [col.meta.name], stage),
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
    ...baseMeta(ds, [col.meta.name], stage),
    binEdges: edges,
    counts,
    binCount: counts.length,
    rule,
  };
}

export function computeBoxPlot(
  exports: EngineExports,
  ds: CanonicalDataset,
  column: string,
  options: { stageLabel?: string } = {},
): BoxPlotChart {
  const col = requireCol(ds, column);
  const finite = finiteNumeric(col);
  if (finite.length === 0) {
    throw new Error("Box plot requires at least one finite value");
  }
  const sorted = sortViaWasm(exports, finite);
  const q1 = quantileType7(exports, sorted, 0.25);
  const q2 = quantileType7(exports, sorted, 0.5);
  const q3 = quantileType7(exports, sorted, 0.75);
  const iqr = q3 - q1;
  const lowFence = q1 - 1.5 * iqr;
  const highFence = q3 + 1.5 * iqr;
  let whiskerLow = sorted[0]!;
  let whiskerHigh = sorted[sorted.length - 1]!;
  for (const v of sorted) {
    if (v >= lowFence) {
      whiskerLow = v;
      break;
    }
  }
  for (let i = sorted.length - 1; i >= 0; i--) {
    if (sorted[i]! <= highFence) {
      whiskerHigh = sorted[i]!;
      break;
    }
  }
  const outliers = sorted.filter((v) => v < whiskerLow || v > whiskerHigh);
  return {
    kind: "boxplot",
    ...baseMeta(ds, [col.meta.name], options.stageLabel ?? "exploration"),
    q1,
    q2,
    q3,
    whiskerLow,
    whiskerHigh,
    outliers,
    nFinite: finite.length,
  };
}

export function computeMissingBars(
  ds: CanonicalDataset,
  options: { stageLabel?: string } = {},
): MissingBarsChart {
  const columns = ds.columns.map((c) => c.meta.name);
  const missingCounts = ds.columns.map(
    (c) => c.valid.reduce((a, ok) => a + (ok ? 0 : 1), 0),
  );
  return {
    kind: "missing_bars",
    ...baseMeta(ds, columns, options.stageLabel ?? "exploration"),
    columns,
    missingCounts,
    rowCount: ds.rowIds.length,
  };
}

export function computeScatter(
  ds: CanonicalDataset,
  xColumn: string,
  yColumn: string,
  options: { stageLabel?: string } = {},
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
    ...baseMeta(
      ds,
      [xc.meta.name, yc.meta.name],
      options.stageLabel ?? "exploration",
    ),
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
  options: { topN?: number; stageLabel?: string } = {},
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
    ...baseMeta(ds, [col.meta.name], options.stageLabel ?? "exploration"),
    categories,
    counts: catCounts,
    otherCount,
    topN,
  };
}

export function computeEcdf(
  exports: EngineExports,
  ds: CanonicalDataset,
  column: string,
  options: { stageLabel?: string } = {},
): EcdfChart {
  const col = requireCol(ds, column);
  const finite = finiteNumeric(col);
  const sorted = sortViaWasm(exports, finite);
  const n = sorted.length;
  return {
    kind: "ecdf",
    ...baseMeta(ds, [col.meta.name], options.stageLabel ?? "exploration"),
    x: sorted,
    f: n === 0 ? [] : sorted.map((_, i) => (i + 1) / n),
    nFinite: n,
  };
}

/**
 * Normal Q-Q. Theoretical quantiles Φ⁻¹(pᵢ) from the Wasm AS241 kernel with
 * Hazen (i − 0.5)/n (default) or Blom (i − 0.375)/(n + 0.25) positions, plus
 * the reference line through the quartiles.
 */
export function computeQqNormal(
  exports: EngineExports,
  ds: CanonicalDataset,
  column: string,
  options: { stageLabel?: string; plottingPosition?: "hazen" | "blom" } = {},
): QqNormalChart {
  const col = requireCol(ds, column);
  const finite = finiteNumeric(col);
  const sample = sortViaWasm(exports, finite);
  const n = sample.length;
  const pos = options.plottingPosition ?? "hazen";
  const theoretical = sample.map((_, i) =>
    exports.specialInvNorm(pos === "hazen" ? (i + 0.5) / n : (i + 1 - 0.375) / (n + 0.25)),
  );
  let referenceLine: QqNormalChart["referenceLine"] = null;
  if (n >= 2) {
    const q1 = quantileType7(exports, sample, 0.25);
    const q3 = quantileType7(exports, sample, 0.75);
    const t1 = exports.specialInvNorm(0.25);
    const t3 = exports.specialInvNorm(0.75);
    if (q3 > q1) {
      const slope = (q3 - q1) / (t3 - t1);
      referenceLine = { slope, intercept: q1 - slope * t1 };
    }
  }
  return {
    kind: "qq_normal",
    ...baseMeta(ds, [col.meta.name], options.stageLabel ?? "exploration"),
    theoretical,
    sample,
    nFinite: n,
    plottingPosition: pos,
    referenceLine,
  };
}

/**
 * Violin via Gaussian KDE (Wasm). Bandwidth rule Scott (default) or Silverman;
 * per-group bandwidth by default, or one common bandwidth over all values.
 * Optional category column → one density per group (max 12 groups).
 */
export function computeViolin(
  exports: EngineExports,
  ds: CanonicalDataset,
  column: string,
  options: {
    groupBy?: string | null;
    stageLabel?: string;
    gridSize?: number;
    bandwidthRule?: BandwidthRule;
    bandwidthMode?: "per_group" | "common";
  } = {},
): ViolinChart {
  const rule = options.bandwidthRule ?? "scott";
  const mode = options.bandwidthMode ?? "per_group";
  const col = requireCol(ds, column);
  const stage = options.stageLabel ?? "exploration";
  const gridSize = options.gridSize ?? 64;
  const groupRef = options.groupBy ?? null;

  const groups = new Map<string, number[]>();
  if (!groupRef) {
    groups.set(col.meta.name, finiteNumeric(col));
  } else {
    const gcol = requireCol(ds, groupRef);
    for (let i = 0; i < col.values.length; i++) {
      if (!col.valid[i] || !gcol.valid[i]) continue;
      const v = col.values[i];
      let n: number;
      if (typeof v === "number") n = v;
      else if (typeof v === "bigint") n = Number(v);
      else if (typeof v === "boolean") n = v ? 1 : 0;
      else continue;
      if (!Number.isFinite(n)) continue;
      const key = String(gcol.values[i]);
      const list = groups.get(key) ?? [];
      list.push(n);
      groups.set(key, list);
    }
  }

  const labels = Array.from(groups.keys()).slice(0, 12);
  const allVals: number[] = [];
  for (const lab of labels) allVals.push(...(groups.get(lab) ?? []));
  if (allVals.length === 0) {
    return {
      kind: "violin",
      ...baseMeta(
        ds,
        groupRef ? [col.meta.name, gcolName(ds, groupRef)] : [col.meta.name],
        stage,
      ),
      grid: [],
      densities: [],
      groupLabels: [],
      bandwidth: 1,
      bandwidths: [],
      bandwidthRule: rule,
      bandwidthMode: mode,
      nFinite: 0,
    };
  }

  const sortedAll = sortViaWasm(exports, allVals);
  const lo = sortedAll[0]!;
  const hi = sortedAll[sortedAll.length - 1]!;
  const common = kdeBandwidth(exports, allVals, rule);
  const hs = labels.map((lab) =>
    mode === "common" ? common : kdeBandwidth(exports, groups.get(lab) ?? [], rule),
  );
  const pad = 3 * Math.max(...hs);
  const grid: number[] = [];
  const a = lo - pad;
  const b = hi + pad;
  for (let i = 0; i < gridSize; i++) {
    grid.push(a + ((b - a) * i) / (gridSize - 1 || 1));
  }
  const densities = labels.map((lab, gi) =>
    gaussianKde(exports, groups.get(lab) ?? [], grid, hs[gi]!),
  );
  return {
    kind: "violin",
    ...baseMeta(
      ds,
      groupRef ? [col.meta.name, gcolName(ds, groupRef)] : [col.meta.name],
      stage,
    ),
    grid,
    densities,
    groupLabels: labels,
    bandwidth: hs[0]!,
    bandwidths: hs,
    bandwidthRule: rule,
    bandwidthMode: mode,
    nFinite: allVals.length,
    quartiles: labels.map((lab) => {
      const v = groups.get(lab) ?? [];
      if (!v.length) return [NaN, NaN, NaN] as [number, number, number];
      const sorted = sortViaWasm(exports, v);
      return [quantileType7(exports, sorted, 0.25), quantileType7(exports, sorted, 0.5), quantileType7(exports, sorted, 0.75)] as [number, number, number];
    }),
  };
}

function gcolName(ds: CanonicalDataset, ref: string): string {
  return requireCol(ds, ref).meta.name;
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
  options: { gridSize?: number; stageLabel?: string } = {},
): HexbinChart {
  const gridSize = options.gridSize ?? 20;
  if (!(gridSize >= 2 && gridSize <= 100)) {
    throw new Error("hexbin gridSize must be in [2, 100]");
  }
  const scatter = computeScatter(ds, xColumn, yColumn, options);
  const n = scatter.x.length;
  if (n === 0) {
    return {
      kind: "hexbin",
      ...baseMeta(ds, scatter.columnNames, options.stageLabel ?? "exploration"),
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
  // each axis whatever the units (the former shared span squashed one axis).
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
    ...baseMeta(ds, scatter.columnNames, options.stageLabel ?? "exploration"),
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

const PAIR_MAX_COLS = 5;

/**
 * Pair plot: pairwise scatters for 2…5 numeric columns (complete rows only).
 */
export function computePairPlot(
  ds: CanonicalDataset,
  columns: string[],
  options: { stageLabel?: string } = {},
): PairPlotChart {
  if (columns.length < 2 || columns.length > PAIR_MAX_COLS) {
    throw new Error(
      `Pair plot requires 2…${PAIR_MAX_COLS} numeric columns (got ${columns.length})`,
    );
  }
  const cols = columns.map((c) => requireCol(ds, c));
  const names = cols.map((c) => c.meta.name);
  const rowOk: number[] = [];
  for (let i = 0; i < ds.rowIds.length; i++) {
    let ok = true;
    for (const c of cols) {
      if (!c.valid[i]) {
        ok = false;
        break;
      }
      const n = toNum(c.values[i]);
      if (n === null || !Number.isFinite(n)) {
        ok = false;
        break;
      }
    }
    if (ok) rowOk.push(i);
  }
  const pairs: PairPlotChart["pairs"] = [];
  for (let i = 0; i < cols.length; i++) {
    for (let j = i + 1; j < cols.length; j++) {
      const x: number[] = [];
      const y: number[] = [];
      for (const r of rowOk) {
        x.push(toNum(cols[i]!.values[r])!);
        y.push(toNum(cols[j]!.values[r])!);
      }
      pairs.push({
        xCol: names[i]!,
        yCol: names[j]!,
        x,
        y,
      });
    }
  }
  return {
    kind: "pair_plot",
    ...baseMeta(ds, names, options.stageLabel ?? "exploration"),
    columns: names,
    pairs,
    nRows: rowOk.length,
  };
}

const DENDRO_MAX_SAMPLES = 128;

/**
 * Dendrogram from agglomerative clustering with return_tree (A-AG / scipy linkage).
 * Caps at 128 complete rows so O(n²) stays interactive: above the cap, a seeded
 * random sample (split stream) is drawn instead of the first rows.
 */
export function computeDendrogram(
  exports: EngineExports,
  ds: CanonicalDataset,
  featureRefs: string[],
  options: {
    linkage?: "ward" | "complete" | "average" | "single";
    stageLabel?: string;
    maxSamples?: number;
    seed?: bigint;
  } = {},
): DendrogramChart {
  const seed = options.seed ?? 0n;
  if (featureRefs.length < 1) {
    throw new Error("Dendrogram requires at least one numeric feature");
  }
  const maxSamples = options.maxSamples ?? DENDRO_MAX_SAMPLES;
  const linkage = options.linkage ?? "ward";
  const cols = featureRefs.map((r) => requireCol(ds, r));
  const nFeatures = cols.length;
  const complete: number[] = [];
  for (let i = 0; i < ds.rowIds.length; i++) {
    let ok = true;
    for (const c of cols) {
      if (!c.valid[i]) {
        ok = false;
        break;
      }
      const n = toNum(c.values[i]);
      if (n === null || !Number.isFinite(n)) {
        ok = false;
        break;
      }
    }
    if (ok) complete.push(i);
  }
  const rows =
    complete.length > maxSamples
      ? fisherYatesIndices(exports, complete.length, seed, "split")
          .slice(0, maxSamples)
          .sort((a, b) => a - b)
          .map((k) => complete[k]!)
      : complete;
  const n = rows.length;
  if (n < 2) throw new Error("Dendrogram needs at least 2 complete rows");
  const X: number[] = [];
  for (const r of rows) {
    for (const c of cols) X.push(toNum(c.values[r])!);
  }
  // Full hierarchy requires n_clusters=1 so merges run to a single root.
  const fit = fitAgglomerative(exports, X, nFeatures, {
    nClusters: 1,
    linkage,
    returnTree: true,
  });
  if (fit.children.length !== (n - 1) * 2 || fit.distances.length !== n - 1) {
    throw new Error(
      `Agglomerative return_tree incomplete (children=${fit.children.length}, distances=${fit.distances.length}, n=${n})`,
    );
  }
  const { leafOrder, segments } = absorbMergesToDendrogram(
    fit.children,
    fit.distances,
    n,
  );
  return {
    kind: "dendrogram",
    ...baseMeta(
      ds,
      cols.map((c) => c.meta.name),
      options.stageLabel ?? "exploration",
    ),
    leafOrder,
    segments,
    linkage,
    nSamples: n,
    nFeatures,
    nCompleteRows: complete.length,
    sampleSeed: seed.toString(),
  };
}

/**
 * SpinoML agglomerative children store absorb-merges: ( survivor, absorbed )
 * as original sample indices (bestI, bestJ), not scipy Z-node ids.
 * Convert to leaf order + U-shaped segments.
 */
export function absorbMergesToDendrogram(
  children: number[],
  distances: number[],
  nLeaves: number,
): { leafOrder: number[]; segments: number[][] } {
  // A tree stopped early (connectivity constraints) has fewer than n − 1 merges: its clusters are drawn side by side.
  const nMerges = Math.min(nLeaves - 1, distances.length, Math.floor(children.length / 2));
  // members[id] = leaf indices still represented by surviving cluster id
  const members: number[][] = Array.from({ length: nLeaves }, (_, i) => [i]);
  const heightOf = new Map<number, number>();
  for (let i = 0; i < nLeaves; i++) heightOf.set(i, 0);

  type MergeRec = {
    left: number[];
    right: number[];
    hLeft: number;
    hRight: number;
    h: number;
  };
  const merges: MergeRec[] = [];

  for (let m = 0; m < nMerges; m++) {
    const survivor = children[2 * m]!;
    const absorbed = children[2 * m + 1]!;
    const left = members[survivor]!;
    const right = members[absorbed]!;
    const h = distances[m]!;
    merges.push({
      left: [...left],
      right: [...right],
      hLeft: heightOf.get(survivor) ?? 0,
      hRight: heightOf.get(absorbed) ?? 0,
      h,
    });
    members[survivor] = left.concat(right);
    members[absorbed] = [];
    heightOf.set(survivor, h);
  }

  // Final surviving cluster holds all leaves in merge order (DFS left-then-right)
  let leafOrder: number[] = [];
  for (const mem of members) {
    if (mem.length === nLeaves) {
      leafOrder = mem;
      break;
    }
  }
  if (leafOrder.length !== nLeaves) leafOrder = members.flat();

  const pos = new Map<number, number>();
  leafOrder.forEach((leaf, i) => pos.set(leaf, i));

  const mid = (leaves: number[]): number => {
    let s = 0;
    for (const L of leaves) s += pos.get(L)!;
    return s / leaves.length;
  };

  const segments: number[][] = [];
  for (const mr of merges) {
    const xl = mid(mr.left);
    const xr = mid(mr.right);
    segments.push([xl, mr.hLeft, xl, mr.h]);
    segments.push([xl, mr.h, xr, mr.h]);
    segments.push([xr, mr.hRight, xr, mr.h]);
  }
  return { leafOrder, segments };
}

/** @deprecated alias — absorb-merge format (not scipy Z). */
export function linkageToDendrogram(
  children: number[],
  distances: number[],
  nLeaves: number,
): { leafOrder: number[]; segments: number[][] } {
  return absorbMergesToDendrogram(children, distances, nLeaves);
}

function sessionPartitionIndices(
  session: SessionResult,
  name: "train" | "test",
): number[] {
  const p = session.split.partitions.find((x) => x.name === name);
  if (!p) throw new Error(`Missing ${name} partition on Train session`);
  return p.rowIndices;
}

function metricDirection(
  name: string,
): "higher_better" | "lower_better" {
  if (name === "r2" || name === "accuracy") return "higher_better";
  return "lower_better";
}

function cellNumberAt(col: ColumnData, row: number): number {
  if (!col.valid[row]) {
    throw new Error(`Missing value in ${col.meta.name} at row ${row}`);
  }
  const v = col.values[row];
  if (typeof v === "number") {
    if (!Number.isFinite(v)) throw new Error(`Non-finite ${col.meta.name}`);
    return v;
  }
  if (typeof v === "bigint") return Number(v);
  if (typeof v === "boolean") return v ? 1 : 0;
  throw new Error(`Column ${col.meta.name} is not numeric`);
}

/**
 * Residual-versus-feature from an actual Train-session fitted model (SPI-35).
 * Uses the session’s leakage-safe split and test predictions; residual = y − ŷ
 * (MET-15). Does not re-fit.
 */
export function computeResidualVsFeatureFromSession(
  ds: CanonicalDataset,
  session: SessionResult,
  plotFeature: string,
  options: { stageLabel?: string } = {},
): ResidualVsFeatureChart {
  if (session.metricKind !== "regression") {
    throw new Error("Residual chart needs a regression model (residuals of class labels are not meaningful).");
  }
  if (!session.featureNames.includes(plotFeature)) {
    throw new Error("plotFeature must be one of the Train session features");
  }
  if (
    session.predictionsTest.length === 0 ||
    session.predictionsTest.length !== session.yTest.length
  ) {
    throw new Error("Train session has no usable test predictions");
  }
  const testIdx = sessionPartitionIndices(session, "test");
  if (testIdx.length !== session.yTest.length) {
    throw new Error("Train session test partition length mismatch");
  }
  const plotCol = requireCol(ds, plotFeature);
  const feature: number[] = [];
  const residual: number[] = [];
  for (let i = 0; i < testIdx.length; i++) {
    feature.push(cellNumberAt(plotCol, testIdx[i]!));
    residual.push(session.yTest[i]! - session.predictionsTest[i]!);
  }
  return {
    kind: "residual_vs_feature",
    ...baseMeta(
      ds,
      [...session.featureNames, session.targetName],
      options.stageLabel ?? "evaluation",
    ),
    feature,
    residual,
    rowIndices: testIdx,
    featureName: plotCol.meta.name,
    targetName: session.targetName,
    modelLabel: `${session.algorithmId} (Train session)`,
    nTrain: session.nTrain,
    nEval: session.nTest,
  };
}

/**
 * Metric comparison bars from Train-session metrics (SPI-35). Leakage-safe:
 * uses metrics already computed on the session’s train/test partitions.
 */
export function computeMetricBarsFromSession(
  ds: CanonicalDataset,
  session: SessionResult,
  options: { stageLabel?: string } = {},
): MetricBarsChart {
  if (session.metricKind === "unsupervised") {
    throw new Error("Metric bars need a supervised Train session");
  }
  const metrics: MetricBarsChart["metrics"] = [];
  for (const row of session.trainMetrics) {
    if (row.name === "note" || !Number.isFinite(row.value)) continue;
    metrics.push({
      name: row.name,
      value: row.value,
      direction: metricDirection(row.name),
      series: "train",
    });
  }
  for (const row of session.testMetrics) {
    if (row.name === "note" || !Number.isFinite(row.value)) continue;
    metrics.push({
      name: row.name,
      value: row.value,
      direction: metricDirection(row.name),
      series: "test",
    });
  }
  if (metrics.length === 0) {
    throw new Error("Train session has no finite train/test metrics");
  }
  return {
    kind: "metric_bars",
    ...baseMeta(
      ds,
      [...session.featureNames, session.targetName],
      options.stageLabel ?? "evaluation",
    ),
    metrics,
    modelLabel: `${session.algorithmId} (Train session)`,
  };
}

/** F-36 profiling summary table. */
export function computeProfileTable(
  exports: EngineExports,
  ds: CanonicalDataset,
  options: { stageLabel?: string } = {},
): ProfileTableChart {
  const stage = options.stageLabel ?? "exploration";
  const { numeric, categorical } = profileDataset(exports, ds);
  return {
    kind: "profile_table",
    ...baseMeta(
      ds,
      ds.columns.map((c) => c.meta.name),
      stage,
    ),
    numericRows: numeric.map((p) => ({
      column: p.columnName,
      count: p.count,
      missing: p.missingCount,
      mean: p.mean,
      sampleStd: p.sampleStd,
      min: p.min,
      q1: p.q1,
      q2: p.q2,
      q3: p.q3,
      max: p.max,
      skewness: p.skewness,
    })),
    categoricalRows: categorical.map((p) => ({
      column: p.columnName,
      count: p.count,
      missing: p.missingCount,
      topLevels: topLevelsText(p.levels),
    })),
  };
}

/** The profile's "top levels" text: the first 8 levels, `category:count(pp.p%)`, joined by "; ". */
export function topLevelsText(
  levels: ReadonlyArray<{ category: string; count: number; proportion: number }>,
): string {
  return levels
    .slice(0, 8)
    .map(
      (l) =>
        `${l.category}:${l.count}(${(l.proportion * 100).toFixed(1)}%)`,
    )
    .join("; ");
}

/** F-36 correlation heatmap. */
export function computeCorrelationHeatmap(
  exports: EngineExports,
  ds: CanonicalDataset,
  options: {
    method?: CorrMethod;
    stageLabel?: string;
    columns?: string[];
  } = {},
): CorrelationHeatmapChart {
  const method = options.method ?? "pearson";
  const stage = options.stageLabel ?? "exploration";
  const mat = computeCorrelationMatrix(exports, ds, {
    method,
    stageLabel: stage,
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
    ...baseMeta(ds, mat.columnNames, stage),
    method,
    matrix,
    pairwiseCounts,
    undefinedReasons,
  };
}
