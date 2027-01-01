/**
 * Charts that refit or re-predict the model: learning curve, partial dependence with ICE lines, and the
 * elbow chart against k. They are asynchronous (computeChartAsync): refits go through runExperiment,
 * predictions through the run's fitted preprocessing.
 */
import type { WebShape } from "../web-option";
import type { EChartsOption } from "echarts";
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import { createDataset } from "../../dataset/canonical";
import { cellText } from "../../dataset/datetime-text";
import { applyFitted } from "../../pipeline/fitted";
import { buildX } from "../../training/matrix";
import { getAlgorithm, type PredictOutput } from "../../models/registry";
import { planExperimentSplits, runExperiment, type ExperimentConfig, type ExperimentResult } from "../../evaluation/protocol";
import { apiMean, apiSampleStd } from "../../preprocessing/ops/agg-wasm";
import { linspace, mquantiles, sortWasm } from "../../engine/chart-stats-api";
import { fisherYatesIndices } from "../../preprocessing/splits/prng-shuffle";
import { chartPalette } from "../../styles/palette";
import { registerChart, type ChartSpec } from "../registry";

const pal = () => chartPalette();
function base(title: string): EChartsOption {
  const c = pal();
  return { title: { text: title, left: "center", textStyle: { color: c.black, fontSize: 14, fontWeight: 600 } }, backgroundColor: c.white, textStyle: { color: c.black }, color: c.series, grid: { left: 64, right: 24, top: 48, bottom: 72 }, tooltip: { trigger: "axis" }, legend: { bottom: 0 }, animation: false };
}
const vAxis = (name?: string, extra: Record<string, unknown> = {}) => ({ type: "value" as const, scale: true, ...(name ? { name, nameLocation: "middle" as const, nameGap: 34 } : {}), ...extra });
const meanStd = (ex: EngineExports, v: number[]) => ({ mean: v.length ? apiMean(ex, v) : NaN, std: v.length >= 2 ? apiSampleStd(ex, v) : 0, n: v.length });
const finite = (v: Array<number | null | undefined>) => v.filter((x): x is number => typeof x === "number" && Number.isFinite(x));

// ── shared helpers ───────────────────────────────────────────────────────
/** A copy of rows of `ds` (optionally stacked `times` with one column overwritten per copy). */
async function rowsDataset(ds: CanonicalDataset, rows: number[], overwrite?: { column: string; values: unknown[] }): Promise<CanonicalDataset> {
  const copies = overwrite ? overwrite.values.length : 1;
  const rowIds: string[] = [];
  for (let g = 0; g < copies; g++) for (const i of rows) rowIds.push(overwrite ? `${ds.rowIds[i]}#${g}` : ds.rowIds[i]!);
  const columns: ColumnData[] = ds.columns.map((c) => {
    const target = overwrite && c.meta.id === overwrite.column;
    const values: unknown[] = [];
    const valid: boolean[] = [];
    for (let g = 0; g < copies; g++)
      for (const i of rows) {
        values.push(target ? overwrite!.values[g] : c.values[i]);
        valid.push(target ? true : c.valid[i]!);
      }
    return { ...c, values, valid } as ColumnData;
  });
  return createDataset({ id: `${ds.id}-chart`, columns, rowCount: rowIds.length, rowIds });
}
/** The final model's input matrix for a dataset (fitted preprocessing, then the run's features). */
async function modelMatrix(ex: EngineExports, run: ExperimentResult, ds: CanonicalDataset): Promise<{ X: number[]; nFeatures: number; rowIds: string[] }> {
  let d = ds;
  if (run.final.fittedPipeline) d = (await applyFitted(ex, run.final.fittedPipeline, ds)).dataset;
  const { X, nFeatures } = buildX(d, run.featureNames, d.rowIds.map((_, i) => i), "name");
  return { X, nFeatures, rowIds: d.rowIds };
}
function predict(ex: EngineExports, run: ExperimentResult, X: number[]): PredictOutput {
  const spec = getAlgorithm(run.algorithmId);
  return spec.predict(ex, run.final.state as never, X);
}
/** Global class id of each probability column of a prediction. */
function probaColumns(run: ExperimentResult, o: PredictOutput): number[] {
  const local = (run.final.state.classIds as number[] | undefined) ?? (run.labels ?? []).map((_, i) => i);
  const w = o.width ?? (run.labels ?? []).length;
  return Array.from({ length: w }, (_, j) => local[j] ?? j);
}
function primaryMetric(run: ExperimentResult): string {
  if (run.task === "regression") return "r2";
  if (run.task === "binary" || run.task === "multiclass") return "accuracy";
  throw new Error("This chart is for supervised models (it scores held-out rows).");
}
interface ScoreLine {
  x: number;
  train: { mean: number; std: number; n: number } | null;
  test: { mean: number; std: number; n: number } | null;
  error?: string;
}
function scoreLines(ex: EngineExports, r: ExperimentResult, metric: string): Pick<ScoreLine, "train" | "test"> {
  const test = finite(r.splits.map((s) => s.evals.find((e) => e.name !== "train")?.metrics[metric]));
  const train = finite(r.splits.map((s) => s.trainMetrics[metric] ?? s.evals.find((e) => e.name === "train")?.metrics[metric]));
  return { test: test.length ? meanStd(ex, test) : null, train: train.length ? meanStd(ex, train) : null };
}
function scoreOption(title: string, xName: string, metric: string, lines: ScoreLine[], logX: boolean, categories?: string[]): EChartsOption {
  const c = pal();
  const xv = (l: ScoreLine, i: number) => (categories ? i : l.x);
  const band = (key: "train" | "test", color: string) => {
    const pts = lines.map((l, i) => [l, i] as const).filter(([l]) => l[key]);
    return [
      { name: `${key === "test" ? "validation" : "train"} score`, type: "line", symbolSize: 6, data: pts.map(([l, i]) => [xv(l, i), l[key]!.mean]), lineStyle: { color }, itemStyle: { color } },
      { name: `${key === "test" ? "validation" : "train"} score`, type: "custom", silent: true, shape: { kind: "intervals", color, width: 2, opacity: 0.5 } satisfies WebShape, renderItem: (p: { dataIndex: number }, api: { coord: (v: number[]) => number[]; value: (k: number) => number }) => {
        const a = api.coord([api.value(0), api.value(1)]);
        const b = api.coord([api.value(0), api.value(2)]);
        return { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: { stroke: color, lineWidth: 2, opacity: 0.5 } };
      }, encode: { x: 0, y: [1, 2] }, data: pts.map(([l, i]) => [xv(l, i), l[key]!.mean - l[key]!.std, l[key]!.mean + l[key]!.std]) },
    ];
  };
  return {
    ...base(title),
    xAxis: categories ? { type: "category", data: categories, name: xName, nameLocation: "middle", nameGap: 30 } : { type: logX ? "log" : "value", scale: true, name: xName, nameLocation: "middle", nameGap: 30 },
    yAxis: vAxis(`${metric} (mean ± std over splits)`),
    series: [...band("train", c.blue), ...band("test", c.red)],
  } as EChartsOption;
}
function noPermutation(config: ExperimentConfig, protocol?: ExperimentConfig["protocol"]): ExperimentConfig {
  return { ...config, baselines: false, permutationImportance: null, ...(protocol ? { protocol } : {}) };
}

// ── learning curve ───────────────────────────────────────────────────────
interface CurveData {
  metric: string;
  lines: ScoreLine[];
  xName: string;
  logX: boolean;
  categories?: string[];
  title: string;
}
const learningCurve: ChartSpec<CurveData> = {
  kind: "learning_curve",
  label: "Learning curve",
  purpose: "model",
  doc: "Train and validation score against the number of training rows (sklearn learning_curve: the first m rows of each training part of the run's splits). Converging lines mean more data will help little; a gap means variance.",
  inputs: { needs: ["run", "experiment"] },
  options: [{ name: "sizes", type: "string", default: "0.1, 0.325, 0.55, 0.775, 1", doc: "Fractions of the largest training part." }, { name: "metric", type: "string", default: "" }],
  refits: true,
  async compute(ctx, r) {
    const ex = ctx.exports;
    const run = ctx.run!;
    const { input, config } = ctx.experiment!;
    const metric = (r.options.metric as string) || primaryMetric(run);
    const splits = planExperimentSplits(ex, input, config);
    if (!splits.length) throw new Error("The run's protocol has no training / validation split.");
    const nMax = splits[0]!.train.length;
    const fr = String(r.options.sizes).split(",").map((s) => Number(s.trim())).filter((f) => f > 0 && f <= 1);
    const sizes = [...new Set(fr.map((f) => Math.min(nMax, Math.max(1, Math.floor(f * nMax)))))].sort((a, b) => a - b);
    const ids = input.dataset.rowIds;
    const lines: ScoreLine[] = [];
    for (const m of sizes) {
      const protocol = { kind: "predefined" as const, refit: false, seed: config.protocol.seed ?? 0, splits: splits.map((s) => ({ train: s.train.slice(0, m).map((i) => ids[i]!), test: s.test.map((i) => ids[i]!) })) };
      try {
        const res = await runExperiment(ex, input, noPermutation(config, protocol as ExperimentConfig["protocol"]));
        lines.push({ x: m, ...scoreLines(ex, res, metric) });
      } catch (e) {
        lines.push({ x: m, train: null, test: null, error: e instanceof Error ? e.message : String(e) });
      }
    }
    return { metric, lines, xName: "training rows", logX: false, title: `Learning curve (${splits.length} split${splits.length > 1 ? "s" : ""})` };
  },
  toEcharts: (d) => scoreOption(d.title, d.xName, d.metric, d.lines, d.logX, d.categories),
};

// ── partial dependence / ICE ─────────────────────────────────────────────
interface PdpData {
  feature: string;
  categorical: boolean;
  grid: Array<number | string>;
  average: number[];
  ice: number[][];
  yName: string;
  centered: boolean;
  nRows: number;
}
const pdp: ChartSpec<PdpData> = {
  kind: "pdp_ice",
  label: "Partial dependence and ICE",
  purpose: "model",
  doc: "Average prediction as one input column is set to each grid value for every row (sklearn partial_dependence, method brute; grid from the 5–95% mquantiles, or the distinct values), with individual (ICE) lines for a sample of rows. Goes through the run's preprocessing.",
  inputs: { columns: { min: 1, max: 1, numeric: false }, needs: ["run", "dataset"] },
  options: [
    { name: "class", type: "string", default: "", doc: "Classification: the class whose probability is drawn. An empty text: the positive class, or the first one." },
    { name: "gridResolution", type: "int", default: 100, min: 2, max: 500 },
    { name: "lowerPercentile", type: "number", default: 0.05, min: 0, max: 1 },
    { name: "upperPercentile", type: "number", default: 0.95, min: 0, max: 1 },
    { name: "iceLines", type: "int", default: 30, min: 0, max: 300 },
    { name: "centered", type: "bool", default: false },
    { name: "maxRows", type: "int", default: 1000, min: 10 },
    { name: "seed", type: "seed", default: "0" },
  ],
  refits: true,
  async compute(ctx, r) {
    const ex = ctx.exports;
    const run = ctx.run!;
    const ds = ctx.dataset!;
    if (!["regression", "binary", "multiclass"].includes(run.task)) throw new Error("Partial dependence is for supervised models.");
    const col = ds.columns.find((c) => c.meta.name === r.columns[0]) ?? ds.columns.find((c) => c.meta.id === r.columns[0]);
    if (!col) throw new Error(`Column "${r.columns[0]}" not found.`);
    let rows = ds.rowIds.map((_, i) => i);
    const seed = BigInt(String(r.options.seed));
    if (rows.length > (r.options.maxRows as number)) rows = fisherYatesIndices(ex, rows.length, seed, "sample").slice(0, r.options.maxRows as number).sort((a, b) => a - b);
    const present = rows.filter((i) => col.valid[i]);
    const numeric = ["Integer", "Float"].includes(col.meta.storedType);
    const asNum = (v: unknown) => (typeof v === "bigint" ? Number(v) : Number(v));
    let grid: Array<number | string>;
    let raw: unknown[];
    if (!numeric) {
      grid = [...new Set(present.map((i) => cellText(col.values[i]!)))].sort();
      if (grid.length > 50) throw new Error("Too many categories (at most 50).");
      raw = grid.map((g) => present.map((i) => col.values[i]).find((v) => cellText(v!) === g));
    } else {
      const vals = present.map((i) => asNum(col.values[i]));
      const uniq = sortWasm(ex, vals).filter((v, i, a) => i === 0 || v !== a[i - 1]);
      const res = r.options.gridResolution as number;
      if (uniq.length < res) grid = uniq;
      else {
        const [lo, hi] = mquantiles(ex, vals, [r.options.lowerPercentile as number, r.options.upperPercentile as number]);
        if (!(hi! > lo!)) throw new Error("The percentiles are too close: widen them.");
        grid = linspace(lo!, hi!, res);
      }
      const big = typeof present.map((i) => col.values[i]).find((v) => v !== null) === "bigint";
      if (col.meta.storedType === "Integer") grid = [...new Set((grid as number[]).map(Math.round))];
      raw = (grid as number[]).map((g) => (big ? BigInt(Math.round(g)) : g));
    }
    if (rows.length * grid.length > 300000) throw new Error("Too many rows × grid values (at most 300 000): lower maxRows or gridResolution.");
    const stacked = await rowsDataset(ds, rows, { column: col.meta.id, values: raw });
    const m = await modelMatrix(ex, run, stacked);
    const o = predict(ex, run, m.X);
    const labels = run.labels ?? [];
    let yName = run.targetName ?? "prediction";
    let pick: (i: number) => number = (i) => o.predictions[i]!;
    if (run.task !== "regression") {
      const want = (r.options.class as string) || (run.task === "binary" ? labels[1] : labels[0]) || "";
      const gid = labels.indexOf(want);
      const cols = probaColumns(run, o);
      const j = cols.indexOf(gid);
      if (!o.proba || j < 0) throw new Error("Partial dependence of a classifier needs predicted probabilities.");
      const w = o.width ?? cols.length;
      pick = (i) => o.proba![i * w + j]!;
      yName = `P(${want})`;
    }
    // rows of the stacked matrix: id#g
    const byRow = new Map<string, number[]>();
    m.rowIds.forEach((id, i) => {
      const cut = id.lastIndexOf("#");
      const base0 = id.slice(0, cut);
      const g = Number(id.slice(cut + 1));
      const arr = byRow.get(base0) ?? new Array<number>(grid.length).fill(NaN);
      arr[g] = pick(i);
      byRow.set(base0, arr);
    });
    const curves = [...byRow.values()].filter((a) => a.every(Number.isFinite));
    if (!curves.length) throw new Error("No row could be predicted at every grid value.");
    const average = grid.map((_, g) => apiMean(ex, curves.map((c) => c[g]!)));
    const iceN = Math.min(r.options.iceLines as number, curves.length);
    const ice = curves.slice(0, iceN);
    const centered = r.options.centered as boolean;
    const shift = (c: number[]) => (centered ? c.map((v) => v - c[0]!) : c);
    return { feature: col.meta.name, categorical: !numeric, grid, average: shift(average), ice: ice.map(shift), yName: centered ? `${yName} − value at the first grid point` : yName, centered, nRows: curves.length };
  },
  toEcharts: (d) => {
    const c = pal();
    const xs = (i: number) => (d.categorical ? i : (d.grid[i] as number));
    return {
      ...base(`Partial dependence on ${d.feature} (${d.nRows} rows)`),
      xAxis: d.categorical ? { type: "category", data: d.grid.map(String), name: d.feature, nameLocation: "middle", nameGap: 30 } : vAxis(d.feature),
      yAxis: vAxis(d.yName),
      series: [
        ...d.ice.map((line, k) => ({ name: "ICE (one row each)", type: "line", showSymbol: false, silent: true, data: line.map((v, i) => [xs(i), v]), lineStyle: { color: c.blue, opacity: 0.2, width: 1 }, itemStyle: { color: c.blue }, z: 1, ...(k ? { legendHoverLink: false } : {}) })),
        { name: "average (partial dependence)", type: "line", showSymbol: d.categorical, data: d.average.map((v, i) => [xs(i), v]), lineStyle: { color: c.red, width: 3 }, itemStyle: { color: c.red }, z: 3 },
      ],
    } as EChartsOption;
  },
};

// ── elbow ───────────────────────────────────────────────────────────────
interface ElbowData {
  algorithm: string;
  ks: number[];
  series: Array<{ name: string; values: Array<number | null>; axis: 0 | 1 }>;
  current: number | null;
}
const elbow: ChartSpec<ElbowData> = {
  kind: "elbow",
  label: "Elbow",
  purpose: "model",
  doc: "Refits for k = 1…kMax on all rows: k-means inertia and mean silhouette. Look for the bend of the inertia or the highest silhouette.",
  inputs: { needs: ["run", "experiment"] },
  options: [{ name: "kMax", type: "int", default: 10, min: 2, max: 40 }],
  refits: true,
  async compute(ctx, r) {
    const ex = ctx.exports;
    const run = ctx.run!;
    const { input, config } = ctx.experiment!;
    const id = config.algorithmId;
    if (id !== "kmeans") throw new Error("The elbow chart is for k-means.");
    const ks = Array.from({ length: r.options.kMax as number }, (_, i) => i + 1);
    const a: Array<number | null> = [];
    const b: Array<number | null> = [];
    for (const k of ks) {
      try {
        const res = await runExperiment(ex, input, noPermutation({ ...config, params: { ...(config.params ?? {}), nClusters: k } as NonNullable<ExperimentConfig["params"]> }, { kind: "none" } as ExperimentConfig["protocol"]));
        const intro = (res.final.introspection ?? {}) as Record<string, unknown>;
        a.push(typeof intro.inertia === "number" ? intro.inertia : null);
        const s = res.final.diagnostics?.silhouette?.values.filter(Number.isFinite);
        b.push(s && s.length ? apiMean(ex, s) : null);
      } catch {
        a.push(null);
        b.push(null);
      }
    }
    const series: ElbowData["series"] = [{ name: "inertia", values: a, axis: 0 }, { name: "mean silhouette", values: b, axis: 1 }];
    const cur = Number(run.params.nClusters);
    return { algorithm: id, ks, series, current: Number.isFinite(cur) ? cur : null };
  },
  toEcharts: (d) => ({
    ...base("Inertia and silhouette against k"),
    xAxis: { type: "value", name: "k", nameLocation: "middle", nameGap: 28, min: 1, minInterval: 1 },
    yAxis: [vAxis(d.series[0]!.name), vAxis(d.series.find((s) => s.axis === 1)?.name ?? "", { show: d.series.some((s) => s.axis === 1) })],
    series: d.series.map((s, j) => ({ name: s.name, type: "line", yAxisIndex: s.axis, data: d.ks.map((k, i) => [k, s.values[i]]), ...(j === 0 && d.current ? { markLine: { symbol: "none", data: [{ xAxis: d.current }], label: { formatter: "this model", position: "insideEndTop" }, lineStyle: { color: pal().black, type: "dashed" } } } : {}) })),
  }) as EChartsOption,
};

for (const s of [learningCurve, pdp, elbow] as ChartSpec<unknown>[]) registerChart(s);
