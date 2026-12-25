/**
 * Charts that refit or re-predict the model (engines plan 8.3, part 2c): boosting staged curves,
 * learning curve, validation curve, regularization path, partial dependence with ICE lines,
 * elbow / information criteria against k, and the trained agglomerative model's dendrogram.
 * They are asynchronous (computeChartAsync): refits go through runExperiment, predictions through
 * the run's fitted preprocessing.
 */
import type { EChartsOption } from "echarts";
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import { createDataset } from "../../dataset/canonical";
import { applyFitted } from "../../pipeline/fitted";
import { buildX } from "../../training/matrix";
import { getAlgorithm, type PredictOutput } from "../../models/registry";
import { planExperimentSplits, runExperiment, type ExperimentConfig, type ExperimentResult } from "../../evaluation/protocol";
import { apiMean, apiSampleStd } from "../../preprocessing/ops/agg-wasm";
import { accuracy, mse } from "../../engine/metrics-api";
import { stagedPredictGbmClassifier, stagedPredictGbmRegressor, type GbmClfFitResult, type GbmRegFitResult } from "../../engine/gbm-api";
import { linspace, mquantiles, sortWasm } from "../../engine/chart-stats-api";
import { fisherYatesIndices } from "../../preprocessing/splits/prng-shuffle";
import { chartPalette } from "../../styles/palette";
import { absorbMergesToDendrogram } from "../compute";
import { registerChart, type ChartContext, type ChartSpec } from "../registry";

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
    const target = overwrite && (c.meta.id === overwrite.column || c.meta.name === overwrite.column);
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
  const { X, nFeatures } = buildX(d, run.featureNames, d.rowIds.map((_, i) => i));
  return { X, nFeatures, rowIds: d.rowIds };
}
function predict(ex: EngineExports, run: ExperimentResult, X: number[]): PredictOutput {
  const spec = getAlgorithm(run.algorithmId);
  if (!spec.supports.predictsNewData) throw new Error(`${spec.label} has no prediction for new rows.`);
  return spec.predict(ex, run.final.state as never, X);
}
/** Global class id of each probability column of a prediction. */
function probaColumns(run: ExperimentResult, o: PredictOutput): number[] {
  const local = (run.final.state.classIds as number[] | undefined) ?? (run.labels ?? []).map((_, i) => i);
  const w = o.width ?? (run.labels ?? []).length;
  return (o.classes ?? Array.from({ length: w }, (_, j) => j)).map((c) => local[c] ?? c);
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
      { name: `${key === "test" ? "validation" : "train"} score`, type: "custom", silent: true, renderItem: (p: { dataIndex: number }, api: { coord: (v: number[]) => number[]; value: (k: number) => number }) => {
        const a = api.coord([api.value(0), api.value(1)]);
        const b = api.coord([api.value(0), api.value(2)]);
        return { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: { stroke: color, lineWidth: 2, opacity: 0.5 } };
      }, data: pts.map(([l, i]) => [xv(l, i), l[key]!.mean - l[key]!.std, l[key]!.mean + l[key]!.std]) },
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

// ── staged curves (gradient boosting) ────────────────────────────────────
interface StagedData {
  metric: string;
  sets: Array<{ name: string; values: number[] }>;
  best: { set: string; stage: number; value: number } | null;
}
const staged: ChartSpec<StagedData> = {
  kind: "staged_curve",
  label: "Boosting curve (score per stage)",
  purpose: "model",
  doc: "Gradient boosting: mean squared error (regression) or accuracy (classification) after each boosting stage, on the training and held-out rows of a holdout run; the best held-out stage is marked.",
  inputs: { needs: ["run", "dataset"] },
  options: [],
  refits: true,
  async compute(ctx) {
    const run = ctx.run!;
    const ex = ctx.exports;
    if (!/^gradient_boosting_/.test(run.algorithmId)) throw new Error("The boosting curve is for gradient boosting models.");
    if (run.splits.length !== 1) throw new Error("The boosting curve needs a holdout run: with cross-validation the final model has seen every row.");
    const st = run.final.state as unknown as (GbmRegFitResult | GbmClfFitResult) & { kind: string };
    const reg = st.kind === "gbm_reg";
    const at = new Map(ctx.dataset!.rowIds.map((id, i) => [id, i]));
    const local = (run.final.state.classIds as number[] | undefined) ?? null;
    const setsIn = run.splits[0]!.evals.filter((e) => e.yTrue.length);
    const sets: StagedData["sets"] = [];
    for (const e of setsIn) {
      const rows = e.rowIds.map((id) => at.get(id)).filter((i): i is number => i !== undefined);
      const m = await modelMatrix(ex, run, await rowsDataset(ctx.dataset!, rows));
      const y = new Map(e.rowIds.map((id, i) => [id, e.yTrue[i]!]));
      const yt = m.rowIds.map((id) => y.get(id)!);
      const stages = reg ? stagedPredictGbmRegressor(ex, m.X, st as GbmRegFitResult) : stagedPredictGbmClassifier(ex, m.X, st as GbmClfFitResult);
      const kept = (st as { nEstimatorsFitted?: number }).nEstimatorsFitted ?? stages.length;
      sets.push({ name: e.name, values: stages.slice(0, kept).map((p) => (reg ? mse(ex, yt, p).value : accuracy(ex, yt, local ? p.map((c) => local[c] ?? c) : p))) });
    }
    const held = sets.find((s) => s.name !== "train");
    let best: StagedData["best"] = null;
    if (held) {
      let bi = 0;
      held.values.forEach((v, i) => {
        if (reg ? v < held.values[bi]! : v > held.values[bi]!) bi = i;
      });
      best = { set: held.name, stage: bi + 1, value: held.values[bi]! };
    }
    return { metric: reg ? "mean squared error" : "accuracy", sets, best };
  },
  toEcharts: (d) => ({
    ...base(`Boosting curve${d.best ? ` (best ${d.best.set} stage ${d.best.stage})` : ""}`),
    xAxis: { type: "value", name: "boosting stage", nameLocation: "middle", nameGap: 30, min: 1 },
    yAxis: vAxis(d.metric),
    series: d.sets.map((s) => ({ name: s.name, type: "line", showSymbol: false, data: s.values.map((v, i) => [i + 1, v]), ...(d.best && s.name === d.best.set ? { markLine: { symbol: "none", data: [{ xAxis: d.best.stage }], lineStyle: { color: pal().black, type: "dashed" } } } : {}) })),
  }) as EChartsOption,
};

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

// ── validation curve ─────────────────────────────────────────────────────
const validationCurve: ChartSpec<CurveData> = {
  kind: "validation_curve",
  label: "Validation curve",
  purpose: "model",
  doc: "Train and validation score as one parameter varies, other settings as in the run (sklearn validation_curve on the run's splits). Train far above validation means overfitting.",
  inputs: { needs: ["run", "experiment"] },
  options: [{ name: "param", type: "string", default: "" }, { name: "values", type: "string", default: "", doc: "Comma-separated; empty: a range around the current value." }, { name: "metric", type: "string", default: "" }],
  refits: true,
  async compute(ctx, r) {
    const ex = ctx.exports;
    const run = ctx.run!;
    const { input, config } = ctx.experiment!;
    const spec = getAlgorithm(config.algorithmId);
    const name = r.options.param as string;
    const p = spec.params.find((x) => x.name === name);
    if (!p) throw new Error(`Choose a parameter of ${spec.label}: ${spec.params.filter((x) => ["int", "number", "enum", "bool"].includes(x.type)).map((x) => x.name).join(", ")}.`);
    let values: unknown[];
    const txt = (r.options.values as string).trim();
    if (txt) values = txt.split(",").map((s) => s.trim()).map((s) => (p.type === "int" || p.type === "number" ? Number(s) : p.type === "bool" ? s === "true" : s));
    else if (p.type === "enum") values = [...(p.choices ?? [])];
    else if (p.type === "bool") values = [false, true];
    else {
      const cur = Number(run.params[name] ?? p.default);
      if (!(cur > 0)) throw new Error(`Give the values of ${name} to try.`);
      values = p.type === "int" ? [...new Set([1, 2, 4, 8].map((f) => Math.max(p.min ?? 1, Math.round((cur * f) / 4))).concat([cur * 2, cur * 4]))].sort((a, b) => a - b) : [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2].map((e) => cur * 10 ** e);
    }
    const metric = (r.options.metric as string) || primaryMetric(run);
    const cat = p.type === "enum" || p.type === "bool";
    const lines: ScoreLine[] = [];
    for (const v of values) {
      try {
        const res = await runExperiment(ex, input, noPermutation({ ...config, params: { ...(config.params ?? {}), [name]: v } as NonNullable<ExperimentConfig["params"]> }, { ...config.protocol, refit: false }));
        lines.push({ x: cat ? 0 : Number(v), ...scoreLines(ex, res, metric) });
      } catch (e) {
        lines.push({ x: cat ? 0 : Number(v), train: null, test: null, error: e instanceof Error ? e.message : String(e) });
      }
    }
    const logX = !cat && values.every((v) => Number(v) > 0) && Math.max(...values.map(Number)) / Math.min(...values.map(Number)) >= 50;
    return { metric, lines, xName: name, logX, ...(cat ? { categories: values.map(String) } : {}), title: `Validation curve for ${name}` };
  },
  toEcharts: (d) => scoreOption(d.title, d.xName, d.metric, d.lines, d.logX, d.categories),
};

// ── regularization path ──────────────────────────────────────────────────
interface PathData {
  param: string;
  grid: number[];
  features: string[];
  /** features × grid */
  coef: Array<Array<number | null>>;
  current: number | null;
}
const PATH_PARAM: Record<string, string> = { lasso: "alpha", elastic_net: "alpha", ridge: "alpha", logistic_regression: "C" };
const regPath: ChartSpec<PathData> = {
  kind: "regularization_path",
  label: "Regularization path",
  purpose: "model",
  doc: "Each coefficient of the model refitted on all rows over a log grid of the penalty (α for ridge / lasso / elastic net, C for logistic regression), the run's value marked.",
  inputs: { needs: ["run", "experiment"] },
  options: [{ name: "points", type: "int", default: 25, min: 3, max: 100 }, { name: "decades", type: "number", default: 5, min: 1, max: 12 }, { name: "class", type: "string", default: "", doc: "Multiclass logistic: class (default first)." }],
  refits: true,
  async compute(ctx, r) {
    const ex = ctx.exports;
    const run = ctx.run!;
    const { input, config } = ctx.experiment!;
    const param = PATH_PARAM[config.algorithmId];
    if (!param) throw new Error("The regularization path is for ridge, lasso, elastic net and logistic regression.");
    const spec = getAlgorithm(config.algorithmId);
    const cur = Number(run.params[param] ?? spec.params.find((p) => p.name === param)?.default ?? 1);
    if (!(cur > 0)) throw new Error(`The run's ${param} must be positive to centre the grid.`);
    const half = (r.options.decades as number) / 2;
    const e = linspace(Math.log10(cur) - half, Math.log10(cur) + half, r.options.points as number);
    const grid = e.map((v) => 10 ** v);
    const extra: Record<string, unknown> = {};
    if (spec.params.some((p) => p.name === "alphaSelection")) extra.alphaSelection = "fixed";
    if (param === "C" && run.params.penalty === "none") extra.penalty = "l2";
    const rows: Array<Record<string, number> | null> = [];
    for (const g of grid) {
      try {
        const res = await runExperiment(ex, input, noPermutation({ ...config, params: { ...(config.params ?? {}), ...extra, [param]: g } as NonNullable<ExperimentConfig["params"]> }, { kind: "none" } as ExperimentConfig["protocol"]));
        let co = (res.final.introspection ?? {}).coefficients as Record<string, number> | Array<Record<string, number>> | undefined;
        if (Array.isArray(co)) {
          const labels = res.labels ?? [];
          co = co[Math.max(0, labels.indexOf(r.options.class as string))]!;
        }
        rows.push(co ?? null);
      } catch {
        rows.push(null);
      }
    }
    const features = Object.keys(rows.find((x) => x) ?? {});
    if (!features.length) throw new Error("No refit succeeded on this grid.");
    return { param, grid, features, coef: features.map((f) => rows.map((x) => (x ? (x[f] ?? null) : null))), current: cur };
  },
  toEcharts: (d) => ({
    ...base(`Regularization path over ${d.param}`),
    xAxis: { type: "log", name: d.param === "C" ? "C (larger = weaker penalty)" : "α (larger = stronger penalty)", nameLocation: "middle", nameGap: 30 },
    yAxis: vAxis("coefficient"),
    series: d.features.map((f, j) => ({ name: f, type: "line", showSymbol: false, data: d.grid.map((g, i) => [g, d.coef[j]![i]]), ...(j === 0 && d.current ? { markLine: { symbol: "none", data: [{ xAxis: d.current }], label: { formatter: "run" }, lineStyle: { color: pal().black, type: "dashed" } } } : {}) })),
  }) as EChartsOption,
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
    { name: "class", type: "string", default: "", doc: "Classification: class whose probability is shown (default: positive / first)." },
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
    const col = ds.columns.find((c) => c.meta.id === r.columns[0] || c.meta.name === r.columns[0]);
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
      grid = [...new Set(present.map((i) => String(col.values[i])))].sort();
      if (grid.length > 50) throw new Error("Too many categories (at most 50).");
      raw = grid.map((g) => present.map((i) => col.values[i]).find((v) => String(v) === g));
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

// ── elbow / information criteria against k ───────────────────────────────
interface ElbowData {
  algorithm: string;
  ks: number[];
  series: Array<{ name: string; values: Array<number | null>; axis: 0 | 1 }>;
  current: number | null;
}
const elbow: ChartSpec<ElbowData> = {
  kind: "elbow",
  label: "Elbow / BIC against k",
  purpose: "model",
  doc: "Refits for k = 1…kMax on all rows: k-means inertia and mean silhouette, or Gaussian-mixture BIC and AIC (lower is better). Look for the bend or the minimum.",
  inputs: { needs: ["run", "experiment"] },
  options: [{ name: "kMax", type: "int", default: 10, min: 2, max: 40 }],
  refits: true,
  async compute(ctx, r) {
    const ex = ctx.exports;
    const run = ctx.run!;
    const { input, config } = ctx.experiment!;
    const id = config.algorithmId;
    const key = id === "kmeans" ? "nClusters" : id === "gaussian_mixture" ? "nComponents" : null;
    if (!key) throw new Error("The elbow chart is for k-means and Gaussian mixtures.");
    const ks = Array.from({ length: r.options.kMax as number }, (_, i) => i + 1);
    const a: Array<number | null> = [];
    const b: Array<number | null> = [];
    for (const k of ks) {
      try {
        const res = await runExperiment(ex, input, noPermutation({ ...config, params: { ...(config.params ?? {}), [key]: k } as NonNullable<ExperimentConfig["params"]> }, { kind: "none" } as ExperimentConfig["protocol"]));
        const intro = (res.final.introspection ?? {}) as Record<string, unknown>;
        if (id === "kmeans") {
          a.push(typeof intro.inertia === "number" ? intro.inertia : null);
          const s = res.final.diagnostics?.silhouette?.values.filter(Number.isFinite);
          b.push(s && s.length ? apiMean(ex, s) : null);
        } else {
          a.push(typeof intro.bic === "number" ? intro.bic : null);
          b.push(typeof intro.aic === "number" ? intro.aic : null);
        }
      } catch {
        a.push(null);
        b.push(null);
      }
    }
    const series: ElbowData["series"] = id === "kmeans" ? [{ name: "inertia", values: a, axis: 0 }, { name: "mean silhouette", values: b, axis: 1 }] : [{ name: "BIC", values: a, axis: 0 }, { name: "AIC", values: b, axis: 0 }];
    const cur = Number(run.params[key]);
    return { algorithm: id, ks, series, current: Number.isFinite(cur) ? cur : null };
  },
  toEcharts: (d) => ({
    ...base(d.algorithm === "kmeans" ? "Inertia and silhouette against k" : "BIC and AIC against the number of components"),
    grid: { left: 70, right: 70, top: 48, bottom: 72 },
    xAxis: { type: "value", name: "k", nameLocation: "middle", nameGap: 28, min: 1, minInterval: 1 },
    yAxis: [vAxis(d.series[0]!.name), vAxis(d.series.find((s) => s.axis === 1)?.name ?? "", { show: d.series.some((s) => s.axis === 1) })],
    series: d.series.map((s, j) => ({ name: s.name, type: "line", yAxisIndex: s.axis, data: d.ks.map((k, i) => [k, s.values[i]]), ...(j === 0 && d.current ? { markLine: { symbol: "none", data: [{ xAxis: d.current }], label: { formatter: "run" }, lineStyle: { color: pal().black, type: "dashed" } } } : {}) })),
  }) as EChartsOption,
};

// ── dendrogram of the trained agglomerative model ────────────────────────
interface ModelDendrogram {
  segments: number[][];
  /** Training rows in drawing order (left to right). */
  leafOrder: number[];
  nLeaves: number;
  cut: number | null;
  linkage: string;
}
const modelDendrogram: ChartSpec<ModelDendrogram> = {
  kind: "model_dendrogram",
  label: "Dendrogram of the trained model",
  purpose: "model",
  doc: "The merge tree of the run's agglomerative clustering on its training rows, with the height where it was cut into clusters.",
  inputs: { needs: ["run"] },
  options: [],
  compute(ctx: ChartContext) {
    const run = ctx.run!;
    const st = run.final.state as Record<string, unknown>;
    const children = st.children as number[] | undefined;
    const distances = st.distances as number[] | undefined;
    if (run.algorithmId !== "agglomerative" || !children || !distances) throw new Error("This chart is for agglomerative clustering runs (fitted with this version).");
    const n = Number(st.nTrain);
    const { segments, leafOrder } = absorbMergesToDendrogram(children, distances, n);
    let cut: number | null = null;
    const thr = run.params.distanceThreshold;
    const k = Number(run.params.nClusters);
    if (typeof thr === "number") cut = thr;
    else if (k >= 2 && k <= n - 1 && distances.length >= k) {
      const d = sortWasm(ctx.exports, distances).reverse();
      cut = (d[k - 2]! + d[k - 1]!) / 2;
    }
    return { segments, leafOrder, nLeaves: n, cut, linkage: String(run.params.linkage ?? "") };
  },
  toEcharts: (d) => {
    const c = pal();
    return {
      ...base(`Dendrogram (${d.linkage} linkage, ${d.nLeaves} rows)`),
      tooltip: { show: false },
      xAxis: { type: "value", min: -0.5, max: d.nLeaves - 0.5, axisLabel: { show: false }, splitLine: { show: false }, name: "training rows", nameLocation: "middle", nameGap: 10 },
      yAxis: vAxis("merge distance", { min: 0 }),
      series: [
        { name: "merges", type: "custom", renderItem: (_p: unknown, api: { value: (k: number) => number; coord: (v: number[]) => number[] }) => {
          const a = api.coord([api.value(0), api.value(1)]);
          const b = api.coord([api.value(2), api.value(3)]);
          return { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: { stroke: c.blue, lineWidth: 1 } };
        }, data: d.segments },
        ...(d.cut !== null ? [{ name: `cut at ${d.cut.toPrecision(4)}`, type: "line", showSymbol: false, data: [[-0.5, d.cut], [d.nLeaves - 0.5, d.cut]], lineStyle: { color: c.red, type: "dashed" } }] : []),
      ],
    } as EChartsOption;
  },
};

for (const s of [staged, learningCurve, validationCurve, regPath, pdp, elbow, modelDendrogram] as ChartSpec<unknown>[]) registerChart(s);
