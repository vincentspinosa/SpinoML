/** The 24 data charts: the data behind each chart against NumPy / pandas / SciPy / matplotlib / statsmodels / scikit-learn (Proving scientific accuracy §3.7). */
import { nextF64, seedPrng, selectStream } from "../../../../src/engine/api";
import type { EngineExports } from "../../../../src/engine/types";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { chartCase, column, keys, type ChartReq, type Src } from "./charts.shared";

type AnyD = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
const I: Src = { corpus: "iris" }, W: Src = { corpus: "wine" }, D: Src = { corpus: "diabetes" }, BC: Src = { corpus: "breast_cancer" };
const RM: Src = { corpus: "reg_medium", rows: 400 }, CL: Src = { corpus: "clusters" }, MS: Src = { corpus: "edge_missing" };
const MAG: Src = { corpus: "edge_magnitudes" }, TIE: Src = { corpus: "edge_ties" }, CON: Src = { corpus: "edge_constant" };
/**
 * Values just below a bin edge whose floor estimate lands on the edge's bin (found by the mutation run: the
 * edge corrections of the 1-D and 2-D histograms had no case that needed them). x on [0, 1] in 10 bins;
 * u, v on [−3, 7] in 7 bins.
 */
const EDGES: Src = { corpus: "below-edge values", text: "x,u,v\n0,-3,7\n0.3,7,-3\n0.6,-0.14285714285714282,1.2857142857142854\n0.7,1.2857142857142854,-0.14285714285714282\n0.8999999999999999,0,2\n1,2,0\n" };
const IM: Src = { corpus: "iris", miss: 7 }, WM: Src = { corpus: "wine", miss: 5 }, DM: Src = { corpus: "diabetes", miss: 9 };
type Spec = [Src, ChartReq];
const one = (s: Src, c: string, options: Record<string, unknown> = {}): Spec => [s, { columns: [c], options }];
const two = (s: Src, a: string, b: string, options: Record<string, unknown> = {}): Spec => [s, { columns: [a, b], options }];
const grp = (s: Src, c: string, g: string | null, options: Record<string, unknown> = {}): Spec => [s, { columns: [c], groupBy: g, options }];
const label = ([s, r]: Spec) => `${(r.columns ?? []).join(" × ") || "all columns"}${r.groupBy ? ` by ${r.groupBy}` : ""}${r.options && Object.keys(r.options).length ? ` ${JSON.stringify(r.options)}` : ""}`;
function item<T extends AnyD>(kind: string, cases: Spec[], edge: Spec[], pick: (d: T) => number[], extra?: (d: T, ds: any, ex: EngineExports, req: ChartReq) => Record<string, unknown>, tol?: number, all = false) { // eslint-disable-line @typescript-eslint/no-explicit-any
  const mk = (s: Spec) => chartCase<T>(kind, label(s), s[0], s[1], pick, extra, tol, all);
  return { cases: (): AnnexCase[] => cases.map(mk), edge: (): AnnexCase[] => [...edge, ...(EXTRA[kind] ?? [])].map(mk) };
}
// Step 0 (Tests Completeness Scan): a single row, and the bounds of the options.
const ONE: Src = { corpus: "one row", text: "x,y,g\n1.5,2,a\n" };
const EXTRA: Record<string, Spec[]> = {
  histogram: [[ONE, { columns: ["x"], options: {} }], [I, { columns: ["sepal_length_cm"], options: { binCount: 1 } }]],
  boxplot: [[ONE, { columns: ["x"], options: {} }]],
  ecdf: [[ONE, { columns: ["x"], options: {} }]],
  scatter: [[ONE, { columns: ["x", "y"], options: {} }]],
  categorical_bars: [[ONE, { columns: ["g"], options: {} }]],
  missing_bars: [[ONE, { columns: [], options: {} }]],
  violin: [[I, { columns: ["sepal_length_cm"], options: { gridSize: 512 } }]],
  kde: [[I, { columns: ["sepal_length_cm"], options: { gridSize: 1024 } }]],
  hexbin: [[I, { columns: ["sepal_length_cm", "sepal_width_cm"], options: { gridSize: 100 } }]],
  hist2d: [[I, { columns: ["sepal_length_cm", "sepal_width_cm"], options: { bins: 200 } }]],
  k_distance: [[I, { columns: ["sepal_length_cm", "sepal_width_cm"], options: { k: 100 } }]],
};
const flat = (m: number[][]) => m.flat();
const boxv = (b: AnyD) => [b.q1, b.q2, b.q3, b.low ?? b.whiskerLow, b.high ?? b.whiskerHigh, b.n ?? b.nFinite, ...[...b.outliers].sort((x: number, y: number) => x - y)];

annexSuite({
  url: import.meta.url,
  component: "data",
  area: "chart",
  script: "visualization/charts_data.py",
  tol: 1e-12,
  timeout: 900_000,
  items: {
    histogram: item("histogram",
      [one(I, "sepal_length_cm"), one(I, "petal_width_cm"), one(W, "proline"), one(W, "magnesium"), one(D, "bmi"), one(D, "s5"), one(BC, "mean_area"), one(RM, "x3"), one(IM, "sepal_width_cm"), one(WM, "alcohol", { binCount: 13 }), one(D, "age", { binCount: 7 }), one(MAG, "huge"), one(TIE, "score")],
      [one(CON, "const"), one(MAG, "tiny"), one(I, "sepal_length_cm", { binCount: 500 }), one(EDGES, "x", { binCount: 10 })],
      (d) => [...d.binEdges, ...d.counts]),
    boxplot: item("boxplot",
      [one(I, "sepal_length_cm"), one(I, "sepal_width_cm"), one(W, "proline"), one(W, "malic_acid"), one(D, "s6"), one(BC, "mean_area"), one(RM, "x1"), one(IM, "petal_length_cm"), one(DM, "bmi"), one(TIE, "score"), one(CL, "x2")],
      [one(CON, "const"), one(MAG, "mixed")],
      (d) => boxv(d)),
    missing_bars: item("missing_bars",
      [[MS, {}], [IM, {}], [WM, {}], [DM, {}], [{ corpus: "breast_cancer", miss: 11 }, {}], [{ corpus: "reg_medium", rows: 300, miss: 4 }, {}], [{ corpus: "clusters", miss: 13 }, {}], [{ corpus: "edge_ties", miss: 3 }, {}], [{ corpus: "anomaly", rows: 500, miss: 17 }, {}], [{ corpus: "multi_small", miss: 2 }, {}]],
      [[I, {}], [{ corpus: "edge_constant", miss: 1 }, {}]],
      (d) => d.missingCounts, undefined, 0, true),
    scatter: item("scatter",
      [two(I, "sepal_length_cm", "sepal_width_cm"), two(I, "petal_length_cm", "petal_width_cm"), two(W, "alcohol", "proline"), two(D, "bmi", "s5"), two(BC, "mean_radius", "mean_texture"), two(RM, "x1", "x2"), two(IM, "sepal_length_cm", "petal_width_cm"), two(WM, "ash", "hue"), two(DM, "age", "bp"), two(CL, "x1", "x3")],
      [two(MAG, "huge", "tiny"), two(MS, "a", "b")],
      (d) => [...d.x, ...d.y, ...d.rowIndices]),
    categorical_bars: item("categorical_bars",
      [one({ corpus: "edge_categories" }, "cat"), one({ corpus: "edge_categories" }, "cat", { topN: 2 }), one(I, "target"), one(W, "target"), one({ corpus: "multi_medium" }, "y"), one({ corpus: "edge_imbalance" }, "y"), one({ corpus: "edge_text" }, "text"), one({ corpus: "edge_text" }, "text", { topN: 3 }), one({ corpus: "clusters" }, "cluster", { topN: 1 }), one({ corpus: "edge_categories_unseen" }, "cat"), one(TIE, "y")],
      [one({ corpus: "edge_single_class" }, "y")],
      (d) => [...d.counts, d.otherCount, 1], (d, ds) => ({ categories: d.categories, catKeys: keys(column(ds, d.columnNames[0])) })),
    ecdf: item("ecdf",
      [one(I, "sepal_length_cm"), one(I, "petal_width_cm"), one(W, "proline"), one(D, "bmi"), one(BC, "mean_smoothness"), one(RM, "x4"), one(IM, "sepal_width_cm"), one(DM, "s1"), one(TIE, "score"), one(CL, "x2")],
      [one(CON, "const"), one(MAG, "subnormal")],
      (d) => [...d.x, ...d.f]),
    qq_normal: item("qq_normal",
      [one(I, "sepal_length_cm"), one(I, "petal_length_cm", { plottingPosition: "blom" }), one(W, "proline"), one(W, "alcohol", { plottingPosition: "blom" }), one(D, "bmi"), one(BC, "mean_area"), one(RM, "x2"), one(IM, "sepal_width_cm"), one(DM, "s3", { plottingPosition: "blom" }), one(TIE, "score")],
      [one(CON, "near_const"), one(MAG, "mixed")],
      (d) => [...d.theoretical, ...d.sample, d.referenceLine?.slope ?? NaN, d.referenceLine?.intercept ?? NaN], undefined, 1e-11),
    violin: item("violin",
      [grp(I, "sepal_length_cm", "target"), grp(I, "petal_width_cm", "target", { bandwidthRule: "silverman" }), grp(W, "alcohol", "target"), grp(W, "proline", "target", { bandwidthMode: "common" }), grp(D, "bmi", "sex"), grp(D, "s5", null), grp(CL, "x1", "cluster", { gridSize: 40 }), grp(IM, "sepal_width_cm", "target"), grp(WM, "hue", "target", { bandwidthRule: "silverman", bandwidthMode: "common" }), grp({ corpus: "edge_categories" }, "x", "cat")],
      [grp(TIE, "score", "y", { gridSize: 8 })],
      (d) => [...d.grid, ...flat(d.densities), ...d.bandwidths, ...flat(d.quartiles), 1], (d) => ({ groupLabels: d.groupLabels }), 1e-11),
    kde: item("kde",
      [grp(I, "sepal_length_cm", "target"), grp(I, "petal_length_cm", null, { bandwidthRule: "silverman" }), grp(W, "magnesium", "target"), grp(D, "bp", "sex", { gridSize: 50 }), grp(BC, "mean_texture", "target"), grp(RM, "x5", null), grp(CL, "x3", "cluster"), grp(IM, "petal_width_cm", "target", { bandwidthRule: "silverman" }), grp(DM, "s2", null), grp({ corpus: "multi_medium", rows: 500 }, "x1", "y")],
      [grp({ corpus: "edge_categories" }, "y", "cat", { gridSize: 16 })],
      (d) => [...d.grid, ...flat(d.densities), ...d.bandwidths, ...flat(d.quartiles), 1], (d) => ({ groupLabels: d.groupLabels }), 1e-11),
    hexbin: item("hexbin",
      [two(I, "sepal_length_cm", "sepal_width_cm"), two(I, "petal_length_cm", "petal_width_cm", { gridSize: 8 }), two(W, "alcohol", "proline"), two(D, "bmi", "s5", { gridSize: 30 }), two(BC, "mean_radius", "mean_texture"), two(RM, "x1", "x2", { gridSize: 50 }), two(IM, "sepal_length_cm", "petal_width_cm"), two(CL, "x1", "x2", { gridSize: 12 }), two(WM, "ash", "hue"), two({ corpus: "anomaly" }, "x1", "x2")],
      [two(CON, "const", "x"), two(TIE, "x", "score", { gridSize: 2 })],
      (d) => { const t = d.centersX.map((x: number, i: number) => [x, d.centersY[i], d.counts[i]]); t.sort((a: number[], b: number[]) => a[0]! - b[0]! || a[1]! - b[1]!); return [...t.flat(), 1]; }, undefined, 1e-12),
    dendrogram: item("dendrogram",
      [[{ corpus: "anomaly", rows: 150 }, { columns: ["x1", "x2"], options: { linkage: "average" } }], [W, { columns: ["alcohol", "malic_acid", "hue"] }], [W, { columns: ["alcohol", "proline"], options: { linkage: "complete" } }], [{ corpus: "diabetes", rows: 150 }, { columns: ["bmi", "bp", "s5"] }], [{ corpus: "multi_medium", rows: 120 }, { columns: ["x1", "x2", "x3"], options: { linkage: "single" } }], [{ corpus: "breast_cancer", rows: 180 }, { columns: ["mean_radius", "mean_texture"], options: { linkage: "average" } }], [{ corpus: "reg_medium", rows: 160 }, { columns: ["x1", "x2", "x3"] }], [{ corpus: "clusters", rows: 200 }, { columns: ["x1", "x2"], options: { linkage: "complete" } }], [{ corpus: "reg_small" }, { columns: ["x1", "x2", "x3", "x4"], options: { linkage: "single" } }], [{ corpus: "wine", miss: 6 }, { columns: ["ash", "hue"] }]],
      [[{ corpus: "reg_small", rows: 2 }, { columns: ["x1"] }]],
      (d) => {
        const m: number[][] = [];
        for (let k = 0; k < d.segments.length; k += 3) { const l = d.segments[k] as number[], r = d.segments[k + 2] as number[]; const a: [number, number] = [l[0]!, l[1]!], b: [number, number] = [r[0]!, r[1]!]; const [p, q] = a[0] <= b[0] ? [a, b] : [b, a]; m.push([l[3]!, p[0], q[0], p[1], q[1]]); }
        m.sort((a, b) => Math.round(a[0]! * 1e9) / 1e9 - Math.round(b[0]! * 1e9) / 1e9 || a[1]! - b[1]! || a[2]! - b[2]!);
        return [...m.flat(), 1];
      },
      (d, ds) => { const names = (d.columnNames as string[]); const cols = names.map((n) => column(ds, n)); const rows = ds.rowIds.map((_: unknown, i: number) => i).filter((i: number) => cols.every((c) => c.valid[i])); return { leafOrder: d.leafOrder, X: rows.map((i: number) => cols.map((c) => Number(c.values[i]))) }; }, 1e-10),
    correlation_heatmap: item("correlation_heatmap",
      [[I, { columns: ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"] }], [I, { columns: ["sepal_length_cm", "petal_width_cm"], options: { method: "spearman" } }], [I, { columns: ["sepal_length_cm", "sepal_width_cm", "petal_width_cm"], options: { method: "kendall" } }], [W, { columns: ["alcohol", "malic_acid", "ash", "proline", "hue"] }], [W, { columns: ["alcohol", "magnesium"], options: { method: "kendall" } }], [D, { columns: ["age", "bmi", "bp", "s1", "s2", "s3"], options: { method: "spearman" } }], [IM, { columns: ["sepal_length_cm", "sepal_width_cm", "petal_length_cm"] }], [WM, { columns: ["ash", "hue", "proline"], options: { method: "spearman" } }], [DM, { columns: ["bmi", "s5", "s6"], options: { method: "kendall" } }], [TIE, { columns: ["x", "score"], options: { method: "kendall" } }], [BC, { columns: ["mean_radius", "mean_perimeter", "mean_area"] }]],
      [[CON, { columns: ["const", "near_const", "x"] }], [MS, { columns: ["a", "b", "c", "all_missing"] }]],
      (d) => [...flat(d.matrix).map((v: number | null) => (v === null ? NaN : v)), ...flat(d.pairwiseCounts)], (d) => ({ columnNames: d.columnNames }), 1e-12),
    strip: item("strip",
      [grp(I, "sepal_length_cm", "target"), grp(I, "petal_width_cm", "target", { width: 0.2, seed: "7" }), grp(W, "proline", "target"), grp(D, "bmi", "sex", { seed: "3" }), grp(BC, "mean_area", "target"), grp(IM, "sepal_width_cm", "target", { width: 0.45 }), grp(CL, "x1", "cluster", { seed: "11" }), grp(TIE, "score", "y"), grp(I, "sepal_length_cm", "target", { layout: "swarm" }), grp(W, "alcohol", "target", { layout: "swarm", width: 0.4 }), grp(DM, "s5", null, { layout: "swarm" })],
      [grp(CON, "const", null, { layout: "swarm" }), grp(CON, "const", null)],
      (d) => (d.layout === "swarm" ? [1] : d.points.flat()),
      // Jitter: SpinoML's draws from its sample stream (the PRNG is verified separately), injected.
      (d, _ds, ex, req) => { if (d.layout === "swarm") return { points: d.points }; seedPrng(ex, BigInt(String(req.options?.seed ?? "0"))); selectStream(ex, "sample"); return { draws: d.points.map(() => nextF64(ex)) }; }, 1e-12),
    line: item("line",
      [one(I, "sepal_length_cm"), [I, { columns: ["sepal_length_cm", "petal_length_cm"], options: { xColumn: "sepal_width_cm" } }], one(W, "proline", { xColumn: "alcohol" }), [D, { columns: ["bmi", "bp", "s5"] }], one(IM, "petal_width_cm"), [WM, { columns: ["ash", "hue"], options: { xColumn: "magnesium" } }], one(DM, "s1", { xColumn: "age" }), one(TIE, "score", { xColumn: "x" }), one(CL, "x2", { xColumn: "x1" }), [{ corpus: "reg_medium", rows: 300 }, { columns: ["x1", "x2", "x3", "x4", "x5", "x6"] }]],
      [one(MS, "all_missing"), one(CON, "x", { xColumn: "const" })],
      (d) => [...d.x, ...d.series.flatMap((s: AnyD) => s.y), ...d.rowIndices]),
    box_grouped: item("box_grouped",
      [grp(I, "sepal_length_cm", "target"), grp(I, "petal_width_cm", "target"), grp(W, "proline", "target"), grp(D, "bmi", "sex"), grp(BC, "mean_area", "target"), grp(CL, "x1", "cluster"), grp(IM, "sepal_width_cm", "target"), grp(WM, "hue", "target"), grp({ corpus: "edge_categories" }, "x", "cat"), grp(TIE, "score", "y"), grp(D, "s5", null)],
      [grp({ corpus: "edge_single_class" }, "x1", "y"), grp(MS, "all_missing", null)],
      (d) => [...d.boxes.flatMap((b: AnyD) => (b.n ? boxv(b) : [NaN, NaN, NaN, NaN, NaN, NaN])), 1], (d) => ({ groups: d.groups })),
    mean_ci: item("mean_ci",
      [grp(I, "sepal_length_cm", "target"), grp(I, "petal_width_cm", "target", { level: 0.99 }), grp(W, "proline", "target", { level: 0.9 }), grp(D, "bmi", "sex"), grp(BC, "mean_area", "target", { level: 0.5 }), grp(CL, "x1", "cluster"), grp(IM, "sepal_width_cm", "target"), grp(WM, "hue", "target", { level: 0.999 }), grp({ corpus: "edge_categories" }, "x", "cat"), grp(TIE, "score", "y"), grp(DM, "s5", null)],
      [grp(CON, "const", null), grp({ corpus: "edge_categories_unseen" }, "x", "cat")],
      (d) => [...d.stats.flatMap((s: AnyD | null) => (s ? [s.mean, s.low, s.high, s.n] : [NaN, NaN, NaN, NaN])), 1], (d) => ({ groups: d.groups }), 1e-11),
    scatter_trend: item("scatter_trend",
      [two(I, "sepal_length_cm", "sepal_width_cm", { trend: "ols" }), two(I, "petal_length_cm", "petal_width_cm", { trend: "lowess" }), two(W, "alcohol", "proline", { trend: "ols", colorBy: "target" }), two(W, "hue", "color_intensity", { trend: "lowess", lowessFrac: 0.3, sizeBy: "magnesium" }), two(D, "bmi", "target", { trend: "ols", colorBy: "bp" }), two(D, "s5", "target", { trend: "lowess", lowessFrac: 0.5 }), two(IM, "sepal_length_cm", "petal_width_cm", { trend: "ols", colorBy: "target", sizeBy: "sepal_width_cm" }), two(CL, "x1", "x2", { colorBy: "cluster" }), two(BC, "mean_radius", "mean_smoothness", { trend: "lowess", lowessFrac: 0.25 }), two({ corpus: "edge_categories" }, "x", "y", { trend: "ols", colorBy: "cat" })],
      [two(CON, "x", "y", { trend: "lowess", lowessFrac: 1 }), two(MS, "a", "b", { trend: "ols" })],
      (d) => [...d.x, ...d.y, ...d.rowIndices, ...(d.color ? (d.color.codes ?? d.color.values) : []), ...(d.size ? d.size.values : []), ...(d.trend ? (d.trend.kind === "ols" ? [...d.trend.x, ...d.trend.y, d.trend.slope, d.trend.intercept] : [...d.trend.x, ...d.trend.y]) : [])],
      (d, ds) => (d.color && d.color.labels ? { colorNumeric: false, colorKeys: keys(column(ds, d.color.name)) } : { colorNumeric: true }), 1e-10),
    hist2d: item("hist2d",
      [two(I, "sepal_length_cm", "sepal_width_cm"), two(I, "petal_length_cm", "petal_width_cm", { bins: 7 }), two(W, "alcohol", "proline", { mode: "kde", bins: 20 }), two(D, "bmi", "s5"), two(D, "age", "bp", { mode: "kde", bins: 15 }), two(BC, "mean_radius", "mean_texture", { bins: 12 }), two(RM, "x1", "x2", { mode: "kde", bins: 25 }), two(IM, "sepal_length_cm", "petal_width_cm"), two(CL, "x1", "x2", { bins: 40 }), two(WM, "ash", "hue", { mode: "kde", bins: 10 })],
      [two(CON, "const", "x", { bins: 3 }), two(MAG, "huge", "tiny", { bins: 2 }), two(EDGES, "u", "v", { bins: 7 })],
      (d) => [...d.xCenters, ...d.yCenters, ...d.z], undefined, 1e-11),
    grouped_bars: item("grouped_bars",
      [grp({ corpus: "edge_categories" }, "cat", "cat"), grp(I, "target", "target"), grp(D, "sex", "sex"), grp({ corpus: "edge_ties" }, "y", "x"), grp({ corpus: "multi_medium" }, "y", "y", { mode: "stacked" }), grp({ corpus: "clusters" }, "cluster", "cluster", { mode: "percent" }), grp({ corpus: "edge_imbalance" }, "y", "y"), grp({ corpus: "bin_small" }, "y", "x1"), grp({ corpus: "edge_duplicates" }, "y", "a"), grp(W, "target", "magnesium")],
      [grp({ corpus: "edge_single_class" }, "y", "y")],
      (d) => [...flat(d.counts), 1], (d, ds) => ({ rows: d.rows, cols: d.cols, keysA: keys(column(ds, d.rowName)), keysB: keys(column(ds, d.colName)) }), 0),
    contingency_heatmap: item("contingency_heatmap",
      [grp({ corpus: "edge_categories" }, "cat", "cat"), grp(I, "target", "sepal_width_cm"), grp(D, "sex", "age"), grp({ corpus: "edge_ties" }, "x", "y"), grp({ corpus: "multi_medium" }, "y", "y"), grp({ corpus: "clusters" }, "cluster", "cluster"), grp(IM, "target", "petal_width_cm"), grp({ corpus: "bin_small" }, "x2", "y"), grp({ corpus: "edge_duplicates" }, "a", "b"), grp(W, "magnesium", "target")],
      [grp({ corpus: "edge_text" }, "text", "n")],
      (d) => [...flat(d.counts), 1], (d, ds) => ({ rows: d.rows, cols: d.cols, keysA: keys(column(ds, d.rowName)), keysB: keys(column(ds, d.colName)) }), 0),
    parallel: item("parallel",
      [[I, { columns: ["sepal_length_cm", "sepal_width_cm", "petal_length_cm"], groupBy: "target" }], [W, { columns: ["alcohol", "malic_acid", "ash", "proline"] }], [D, { columns: ["age", "bmi", "bp"], groupBy: "sex" }], [IM, { columns: ["sepal_length_cm", "petal_width_cm"], groupBy: "target" }], [WM, { columns: ["ash", "hue", "proline"] }], [DM, { columns: ["s1", "s2", "s3", "s4", "s5", "s6"] }], [CL, { columns: ["x1", "x2", "x3"], groupBy: "cluster" }], [BC, { columns: ["mean_radius", "mean_texture"] }], [TIE, { columns: ["x", "score"], groupBy: "y" }], [{ corpus: "edge_categories" }, { columns: ["x", "y"], groupBy: "cat" }]],
      [[MS, { columns: ["a", "all_missing"] }]],
      (d) => [...flat(d.rows), ...d.rowIndices, ...(d.groups ? d.groups.codes : [])]),
    pair_plot: item("pair_plot",
      [[I, { columns: ["sepal_length_cm", "sepal_width_cm"], groupBy: "target" }], [I, { columns: ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"] }], [W, { columns: ["alcohol", "proline", "hue"], groupBy: "target" }], [D, { columns: ["bmi", "bp"], groupBy: "sex" }], [IM, { columns: ["sepal_length_cm", "petal_width_cm"], groupBy: "target" }], [WM, { columns: ["ash", "hue"] }], [CL, { columns: ["x1", "x2", "x3"], groupBy: "cluster" }], [BC, { columns: ["mean_radius", "mean_texture"] }], [DM, { columns: ["s1", "s2", "s3", "s4", "s5"] }], [{ corpus: "edge_categories" }, { columns: ["x", "y"], groupBy: "cat" }]],
      [[TIE, { columns: ["x", "score"], groupBy: "y" }]],
      (d) => [...flat(d.values), ...d.rowIndices, ...(d.hue ? d.hue.codes : []), ...d.diagonal.flatMap((g: AnyD) => [...g.grid, ...flat(g.densities)])], undefined, 1e-11),
    missing_matrix: item("missing_matrix",
      [[MS, {}], [IM, {}], [WM, { columns: ["alcohol", "ash", "hue"] }], [DM, { options: { maxRows: 50 } }], [{ corpus: "breast_cancer", miss: 11 }, { options: { maxRows: 100 } }], [{ corpus: "reg_medium", miss: 4 }, {}], [{ corpus: "clusters", miss: 13 }, { columns: ["x1", "x3"], options: { maxRows: 17 } }], [{ corpus: "edge_ties", miss: 3 }, {}], [{ corpus: "anomaly", miss: 17 }, { options: { maxRows: 1000 } }], [{ corpus: "multi_small", miss: 2 }, { options: { maxRows: 10 } }]],
      [[{ corpus: "edge_constant", miss: 1 }, { options: { maxRows: 10 } }]],
      (d) => [...d.rowIndices, ...flat(d.missing.map((r: boolean[]) => r.map((m) => (m ? 1 : 0))))], undefined, 0, true),
    k_distance: item("k_distance",
      [[I, { columns: ["sepal_length_cm", "sepal_width_cm"] }], [I, { columns: ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"], options: { k: 1 } }], [W, { columns: ["alcohol", "proline"], options: { k: 6 } }], [D, { columns: ["bmi", "bp", "s5"], options: { k: 10 } }], [BC, { columns: ["mean_radius", "mean_texture"] }], [RM, { columns: ["x1", "x2", "x3", "x4"], options: { k: 3 } }], [IM, { columns: ["petal_length_cm", "petal_width_cm"] }], [CL, { columns: ["x1", "x2", "x3"], options: { k: 8 } }], [WM, { columns: ["ash", "hue", "magnesium"], options: { k: 2 } }], [{ corpus: "anomaly" }, { columns: ["x1", "x2", "x3", "x4", "x5"], options: { k: 5 } }]],
      [[TIE, { columns: ["x"], options: { k: 4 } }]],
      (d) => d.sorted, undefined, 1e-12),
  },
});
