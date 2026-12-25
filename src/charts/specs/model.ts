/**
 * Model charts from an evaluation run (engines plan 8.3, part 2b): predicted vs actual, residual
 * plots (vs fitted with LOWESS, normal Q–Q, histogram), scale–location and residuals vs leverage
 * with Cook's distance, coefficients with confidence intervals, importances, confusion matrix,
 * ROC, precision–recall, reliability, probability histogram, threshold plot, CV-fold
 * distribution, loss curve, scree, biplot, cluster scatter, silhouette, anomaly scores, k-distance.
 * Curves and statistics come from Wasm; layout and display arithmetic are done here.
 */
import type { EChartsOption } from "echarts";
import type { EngineExports } from "../../engine/types";
import type { ExperimentResult } from "../../evaluation/protocol";
import { quantileType7 } from "../../engine/api";
import { histogramUniform } from "../../engine/density-api";
import { argsortWasm, boxStats, calibrationCurve, hist2d, kDistances, lowess, prCurve, rocCurve, sortWasm, type PrCurve, type RocCurve } from "../../engine/chart-stats-api";
import { contingency, thresholdScan } from "../../engine/metrics-ext-api";
import { chartPalette } from "../../styles/palette";
import { registerChart, type ChartContext, type ChartSpec } from "../registry";

// ── run helpers ──────────────────────────────────────────────────────────
interface EvalView {
  name: string;
  rowIds: string[];
  yTrue: number[];
  predictions: number[];
  proba?: number[];
  decision?: number[];
  scores?: number[];
  components?: number[];
}
const EVAL_OPTION = { name: "evalSet", type: "string" as const, default: "auto", doc: "auto: out-of-fold predictions of a cross-validation, else the first held-out set (test / validation), else train." };
/** The predictions a chart is drawn from. */
export function evalView(run: ExperimentResult, which = "auto"): EvalView {
  const sets = run.splits[0]?.evals ?? [];
  if (which === "oof" || (which === "auto" && run.oof && run.splits.length > 1)) {
    if (!run.oof) throw new Error("This run has no out-of-fold predictions.");
    return { name: "out-of-fold", ...run.oof };
  }
  // auto: the first held-out set with true values (predictions on new rows: the rows whose target is known), else the first held-out set.
  const pick = which === "auto" ? (sets.find((e) => e.name !== "train" && e.yTrue.length > 0) ?? sets.find((e) => e.name !== "train") ?? sets[0]) : sets.find((e) => e.name === which);
  if (!pick) throw new Error(`No evaluation set "${which}" in this run (sets: ${sets.map((e) => e.name).join(", ") || "none"}).`);
  return pick;
}
const isClassif = (run: ExperimentResult) => run.task === "binary" || run.task === "multiclass";
function needTask(run: ExperimentResult, tasks: string[], label: string): void {
  if (!tasks.includes(run.task)) throw new Error(`${label} is for ${tasks.join(" / ")} models (this run: ${run.task}).`);
}
function classNames(run: ExperimentResult): string[] {
  return run.labels ?? [];
}
/** Probability columns n × k, or null. */
function probaOf(e: EvalView, k: number): number[] | null {
  return e.proba && e.proba.length === e.yTrue.length * k ? e.proba : null;
}
/** Score of class c per row: probability, else (binary, class 1) the decision function. */
function scoreFor(run: ExperimentResult, e: EvalView, c: number): { score: number[]; kind: "probability" | "decision" } {
  const k = classNames(run).length;
  const P = probaOf(e, k);
  if (P) return { score: e.yTrue.map((_, i) => P[i * k + c]!), kind: "probability" };
  if (run.task === "binary" && e.decision && e.decision.length === e.yTrue.length) return { score: c === 1 ? e.decision : e.decision.map((v) => -v), kind: "decision" };
  if (run.task === "multiclass" && e.decision && e.decision.length === e.yTrue.length * k) return { score: e.yTrue.map((_, i) => e.decision![i * k + c]!), kind: "decision" };
  throw new Error("This model gives no probabilities or decision scores for these rows.");
}
const pal = () => chartPalette();
function base(title: string): EChartsOption {
  const c = pal();
  return { title: { text: title, left: "center", textStyle: { color: c.black, fontSize: 14, fontWeight: 600 } }, backgroundColor: c.white, textStyle: { color: c.black }, color: c.series, grid: { left: 64, right: 24, top: 48, bottom: 52 }, tooltip: { trigger: "item" }, animation: false };
}
const vAxis = (name?: string, extra: Record<string, unknown> = {}) => ({ type: "value" as const, scale: true, ...(name ? { name, nameLocation: "middle" as const, nameGap: 32 } : {}), ...extra });
const unitAxis = (name: string) => ({ type: "value" as const, min: 0, max: 1, name, nameLocation: "middle" as const, nameGap: 32 });
const fmt = (v: number | null | undefined, d = 3) => (v === null || v === undefined || !Number.isFinite(v) ? "–" : v.toFixed(d));
function range(v: number[]): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const x of v) {
    if (!Number.isFinite(x)) continue;
    lo = Math.min(lo, x);
    hi = Math.max(hi, x);
  }
  return [lo, hi];
}
type Spec<T> = ChartSpec<T>;
const runOf = (ctx: ChartContext) => ctx.run!;
const ex = (ctx: ChartContext): EngineExports => ctx.exports;

// ── regression: predicted vs actual, residuals ───────────────────────────
interface RegPoints {
  set: string;
  target: string;
  yTrue: number[];
  predictions: number[];
  residuals: number[];
  rowIds: string[];
  trend: { x: number[]; y: number[] } | null;
}
function regPoints(ctx: ChartContext, which: string, trend: boolean, label: string): RegPoints {
  const run = runOf(ctx);
  needTask(run, ["regression"], label);
  const e = evalView(run, which);
  const residuals = e.yTrue.map((y, i) => y - e.predictions[i]!);
  const t = trend && e.yTrue.length >= 3 ? lowess(ex(ctx), e.predictions, residuals) : null;
  return { set: e.name, target: run.targetName ?? "y", yTrue: e.yTrue, predictions: e.predictions, residuals, rowIds: e.rowIds, trend: t ? { x: t.x, y: t.fit } : null };
}
const predVsActual: Spec<RegPoints> = {
  kind: "pred_vs_actual",
  label: "Predicted vs actual",
  purpose: "model",
  doc: "Each row's prediction against its true value; points on the diagonal are exact.",
  inputs: { needs: ["run"] },
  options: [EVAL_OPTION],
  compute: (ctx, r) => regPoints(ctx, r.options.evalSet as string, false, "Predicted vs actual"),
  toEcharts: (d) => {
    const c = pal();
    const [lo, hi] = range([...d.yTrue, ...d.predictions]);
    return {
      ...base(`Predicted vs actual (${d.set}, n=${d.yTrue.length})`),
      xAxis: vAxis(`actual ${d.target}`, { min: lo, max: hi }),
      yAxis: vAxis(`predicted ${d.target}`, { min: lo, max: hi }),
      series: [
        { type: "scatter", symbolSize: 5, data: d.yTrue.map((y, i) => [y, d.predictions[i]!]), itemStyle: { opacity: 0.7 } },
        { type: "line", showSymbol: false, data: [[lo, lo], [hi, hi]], lineStyle: { color: c.red, type: "dashed" }, tooltip: { show: false } },
      ],
    } as EChartsOption;
  },
};
const residVsFitted: Spec<RegPoints> = {
  kind: "residuals_vs_fitted",
  label: "Residuals vs fitted",
  purpose: "model",
  doc: "Residual (y − ŷ) against the prediction, with a LOWESS curve: a curve away from zero means a missed pattern, a funnel unequal spread.",
  inputs: { needs: ["run"] },
  options: [EVAL_OPTION, { name: "trend", type: "bool", default: true }],
  compute: (ctx, r) => regPoints(ctx, r.options.evalSet as string, r.options.trend as boolean, "Residuals vs fitted"),
  toEcharts: (d) => {
    const c = pal();
    const [lo, hi] = range(d.predictions);
    return {
      ...base(`Residuals vs fitted (${d.set})`),
      xAxis: vAxis(`predicted ${d.target}`),
      yAxis: vAxis("residual (y − ŷ)"),
      series: [
        { type: "scatter", symbolSize: 5, data: d.predictions.map((p, i) => [p, d.residuals[i]!]), itemStyle: { opacity: 0.7 } },
        { type: "line", showSymbol: false, data: [[lo, 0], [hi, 0]], lineStyle: { color: c.black, type: "dashed" }, tooltip: { show: false } },
        ...(d.trend ? [{ name: "LOWESS", type: "line", showSymbol: false, data: d.trend.x.map((x, i) => [x, d.trend!.y[i]!]), lineStyle: { color: c.red, width: 2 } }] : []),
      ],
    } as EChartsOption;
  },
};
interface QqData {
  set: string;
  theoretical: number[];
  sample: number[];
  line: { slope: number; intercept: number } | null;
}
const residualQq: Spec<QqData> = {
  kind: "residual_qq",
  label: "Residual normal Q–Q",
  purpose: "model",
  doc: "Sorted residuals against normal quantiles (Hazen positions), line through the quartiles.",
  inputs: { needs: ["run"] },
  options: [EVAL_OPTION],
  compute(ctx, r) {
    const d = regPoints(ctx, r.options.evalSet as string, false, "Residual Q–Q");
    const sample = sortWasm(ex(ctx), d.residuals.filter(Number.isFinite));
    const n = sample.length;
    const inv = (p: number) => ex(ctx).specialInvNorm(p);
    const theoretical = sample.map((_, i) => inv((i + 0.5) / n));
    let line: QqData["line"] = null;
    if (n >= 2) {
      const q1 = quantileType7(ex(ctx), sample, 0.25);
      const q3 = quantileType7(ex(ctx), sample, 0.75);
      if (q3 > q1) {
        const slope = (q3 - q1) / (inv(0.75) - inv(0.25));
        line = { slope, intercept: q1 - slope * inv(0.25) };
      }
    }
    return { set: d.set, theoretical, sample, line };
  },
  toEcharts: (d) => {
    const c = pal();
    const [lo, hi] = range(d.theoretical);
    return {
      ...base(`Normal Q–Q of residuals (${d.set})`),
      xAxis: vAxis("normal quantile"),
      yAxis: vAxis("residual"),
      series: [
        { type: "scatter", symbolSize: 5, data: d.theoretical.map((t, i) => [t, d.sample[i]!]) },
        ...(d.line ? [{ type: "line", showSymbol: false, data: [[lo, d.line.intercept + d.line.slope * lo], [hi, d.line.intercept + d.line.slope * hi]], lineStyle: { color: c.red } }] : []),
      ],
    } as EChartsOption;
  },
};
interface HistData {
  title: string;
  xName: string;
  edges: number[];
  /** One count array per series. */
  counts: number[][];
  names: string[];
  marks: Array<{ x: number; label: string }>;
}
function histOption(d: HistData): EChartsOption {
  const c = pal();
  const series: Array<Record<string, unknown>> = d.counts.map((cnt, s) => ({
    name: d.names[s],
    type: "custom",
    renderItem: (_p: unknown, api: { value: (k: number) => number; coord: (v: number[]) => number[]; visual: (k: string) => unknown }) => {
      const a = api.coord([api.value(0), api.value(2)]);
      const b = api.coord([api.value(1), 0]);
      return { type: "rect", shape: { x: a[0], y: a[1], width: b[0]! - a[0]!, height: b[1]! - a[1]! }, style: { fill: api.visual("color"), opacity: d.counts.length > 1 ? 0.55 : 0.85, stroke: c.white } };
    },
    encode: { x: [0, 1], y: 2 },
    data: cnt.map((v, i) => [d.edges[i]!, d.edges[i + 1]!, v]),
  }));
  if (d.marks.length) {
    let top = 0;
    for (const cnt of d.counts) for (const v of cnt) top = Math.max(top, v);
    for (const m of d.marks) series.push({ name: m.label, type: "line", showSymbol: false, data: [[m.x, 0], [m.x, top]], lineStyle: { color: c.red, type: "dashed", width: 2 } });
  }
  return { ...base(d.title), ...(d.names.length > 1 || d.marks.length ? { legend: { bottom: 0 } } : {}), xAxis: vAxis(d.xName, { min: d.edges[0], max: d.edges[d.edges.length - 1] }), yAxis: { type: "value", name: "count", minInterval: 1 }, series } as EChartsOption;
}
const residualHist: Spec<HistData> = {
  kind: "residual_hist",
  label: "Residual histogram",
  purpose: "model",
  doc: "Distribution of the residuals y − ŷ.",
  inputs: { needs: ["run"] },
  options: [EVAL_OPTION, { name: "bins", type: "int", default: 30, min: 2, max: 200 }],
  compute(ctx, r) {
    const d = regPoints(ctx, r.options.evalSet as string, false, "Residual histogram");
    const h = histogramUniform(ex(ctx), d.residuals.filter(Number.isFinite), r.options.bins as number);
    return { title: `Residuals (${d.set}, n=${d.residuals.length})`, xName: "residual (y − ŷ)", edges: h.edges, counts: [h.counts], names: ["residuals"], marks: [{ x: 0, label: "zero" }] };
  },
  toEcharts: histOption,
};

// ── OLS influence (final linear model on its training rows) ──────────────
interface InfluenceData {
  fitted: number[];
  studentized: number[];
  leverage: number[];
  cooks: number[];
  rowIds: string[];
  nParams: number;
  n: number;
}
function influenceOf(ctx: ChartContext, label: string): InfluenceData {
  const run = runOf(ctx);
  const inf = run.final.diagnostics?.influence;
  if (!inf) throw new Error(`${label} is drawn for an unweighted linear regression (OLS), on the final model's training rows.`);
  return { fitted: inf.fitted, studentized: inf.studentized, leverage: inf.leverage, cooks: inf.cooks, rowIds: run.final.diagnostics!.rowIds, nParams: inf.nParams, n: inf.fitted.length };
}
const scaleLocation: Spec<InfluenceData & { root: number[]; trend: { x: number[]; y: number[] } | null }> = {
  kind: "scale_location",
  label: "Scale–location",
  purpose: "model",
  doc: "√|studentized residual| against the fitted value (OLS, training rows), with a LOWESS curve: a rising curve means the spread grows with the prediction.",
  inputs: { needs: ["run"] },
  options: [],
  compute(ctx) {
    const d = influenceOf(ctx, "Scale–location");
    const root = d.studentized.map((t) => Math.sqrt(Math.abs(t)));
    const ok = root.map((v, i) => i).filter((i) => Number.isFinite(root[i]!));
    const t = ok.length >= 3 ? lowess(ex(ctx), ok.map((i) => d.fitted[i]!), ok.map((i) => root[i]!)) : null;
    return { ...d, root, trend: t ? { x: t.x, y: t.fit } : null };
  },
  toEcharts: (d) => ({
    ...base(`Scale–location (training rows, n=${d.n})`),
    xAxis: vAxis("fitted value"),
    yAxis: vAxis("√|studentized residual|", { min: 0 }),
    series: [
      { type: "scatter", symbolSize: 5, data: d.fitted.map((f, i) => [f, d.root[i]!]) },
      ...(d.trend ? [{ name: "LOWESS", type: "line", showSymbol: false, data: d.trend.x.map((x, i) => [x, d.trend!.y[i]!]), lineStyle: { color: pal().red, width: 2 } }] : []),
    ],
  }) as EChartsOption,
};
const residLeverage: Spec<InfluenceData & { contours: Array<{ level: number; upper: number[][]; lower: number[][] }> }> = {
  kind: "residuals_vs_leverage",
  label: "Residuals vs leverage (Cook's distance)",
  purpose: "model",
  doc: "Studentized residual against leverage (OLS, training rows), point size by Cook's distance, with Cook's distance 0.5 and 1 contours; the 5 largest are labelled.",
  inputs: { needs: ["run"] },
  options: [],
  compute(ctx) {
    const d = influenceOf(ctx, "Residuals vs leverage");
    const [, hmax] = range(d.leverage);
    const hs = Array.from({ length: 40 }, (_, i) => (Math.min(hmax * 1.05, 0.999) * (i + 1)) / 40);
    // Cook's D = t² h / (p (1 − h))  ⇒  t = ±√(D p (1 − h) / h)
    const contours = [0.5, 1].map((level) => ({ level, upper: hs.map((h) => [h, Math.sqrt((level * d.nParams * (1 - h)) / h)]), lower: hs.map((h) => [h, -Math.sqrt((level * d.nParams * (1 - h)) / h)]) }));
    return { ...d, contours };
  },
  toEcharts: (d) => {
    const c = pal();
    const order = d.cooks.map((v, i) => [Number.isFinite(v) ? v : -1, i] as const).sort((a, b) => b[0] - a[0]).slice(0, 5).map((x) => x[1]);
    const top = new Set(order);
    const [, cmax] = range(d.cooks);
    const [tlo, thi] = range(d.studentized);
    return {
      ...base(`Residuals vs leverage (training rows, n=${d.n})`),
      legend: { bottom: 0 },
      xAxis: vAxis("leverage (hat value)", { min: 0 }),
      yAxis: vAxis("studentized residual", { min: Math.min(tlo, -3), max: Math.max(thi, 3) }),
      series: [
        { name: "rows", type: "scatter", data: d.leverage.map((h, i) => ({ value: [h, d.studentized[i]!, d.cooks[i]!], symbolSize: 4 + 14 * (cmax > 0 ? d.cooks[i]! / cmax : 0), ...(top.has(i) ? { label: { show: true, formatter: `row ${d.rowIds[i]}`, position: "right", fontSize: 10 } } : {}) })), itemStyle: { opacity: 0.7 } },
        ...d.contours.flatMap((k) => [
          { name: `Cook's D = ${k.level}`, type: "line", showSymbol: false, data: k.upper, lineStyle: { color: k.level === 1 ? c.red : c.black, type: "dashed" } },
          { name: `Cook's D = ${k.level}`, type: "line", showSymbol: false, data: k.lower, lineStyle: { color: k.level === 1 ? c.red : c.black, type: "dashed" } },
        ]),
      ],
    } as EChartsOption;
  },
};

// ── coefficients and importances ─────────────────────────────────────────
interface BarsCi {
  title: string;
  names: string[];
  values: number[];
  low: number[] | null;
  high: number[] | null;
  xName: string;
  note: string;
}
function barsCiOption(d: BarsCi): EChartsOption {
  const c = pal();
  const series: Array<Record<string, unknown>> = [{ type: "bar", data: d.values, itemStyle: { color: c.blue }, barMaxWidth: 18 }];
  if (d.low && d.high) {
    series.push({
      type: "custom",
      renderItem: (_p: unknown, api: { value: (k: number) => number; coord: (v: number[]) => number[] }) => {
        const a = api.coord([api.value(1), api.value(0)]);
        const b = api.coord([api.value(2), api.value(0)]);
        return { type: "group", children: [{ type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: { stroke: c.black, lineWidth: 1.5 } }, { type: "line", shape: { x1: a[0], y1: a[1]! - 5, x2: a[0], y2: a[1]! + 5 }, style: { stroke: c.black } }, { type: "line", shape: { x1: b[0], y1: b[1]! - 5, x2: b[0], y2: b[1]! + 5 }, style: { stroke: c.black } }] };
      },
      encode: { y: 0, x: [1, 2] },
      data: d.names.map((_, i) => [i, d.low![i]!, d.high![i]!]),
    });
  }
  return { ...base(d.title), grid: { left: 140, right: 30, top: 48, bottom: d.note ? 64 : 48 }, ...(d.note ? { graphic: [{ type: "text", left: "center", bottom: 6, style: { text: d.note, fill: c.black, fontSize: 11 } }] } : {}), xAxis: vAxis(d.xName), yAxis: { type: "category", data: d.names, inverse: true }, series } as EChartsOption;
}
type Inference = { terms: string[]; coef: number[]; ciLow: number[]; ciHigh: number[]; confidenceLevel: number };
const coefficients: Spec<BarsCi> = {
  kind: "coefficients",
  label: "Coefficients (with confidence intervals)",
  purpose: "model",
  doc: "Final model coefficients; confidence intervals when the model reports inference (OLS, unpenalized logistic). Coefficients compare only when features share a scale.",
  inputs: { needs: ["run"] },
  options: [{ name: "includeIntercept", type: "bool", default: false }, { name: "class", type: "string", default: "", doc: "Multiclass: class label (default: first)." }],
  compute(ctx, r) {
    const run = runOf(ctx);
    const intro = (run.final.introspection ?? {}) as Record<string, unknown>;
    const inf = intro.inference as Inference | undefined;
    const keep = (t: string) => r.options.includeIntercept || t !== "const";
    if (inf && Array.isArray(inf.terms)) {
      const idx = inf.terms.map((t, i) => i).filter((i) => keep(inf.terms[i]!));
      return { title: `Coefficients with ${Math.round(inf.confidenceLevel * 100)}% CI`, names: idx.map((i) => inf.terms[i]!), values: idx.map((i) => inf.coef[i]!), low: idx.map((i) => inf.ciLow[i]!), high: idx.map((i) => inf.ciHigh[i]!), xName: "coefficient", note: "" };
    }
    let co = intro.coefficients as Record<string, number> | Array<Record<string, number>> | number[] | undefined;
    if (!co) throw new Error("This model reports no coefficients.");
    let note = "No confidence intervals: the model reports no inference (penalized or not OLS / logistic).";
    if (Array.isArray(co) && typeof co[0] === "object") {
      const labels = classNames(run);
      const want = (r.options.class as string) || labels[0] || "0";
      const at = Math.max(0, labels.indexOf(want));
      co = (co as Array<Record<string, number>>)[at]!;
      note += ` Class ${labels[at] ?? at} vs the rest.`;
    }
    const rec = Array.isArray(co) ? Object.fromEntries((co as number[]).map((v, j) => [run.featureNames[j] ?? `x${j}`, v])) : (co as Record<string, number>);
    const names = Object.keys(rec);
    return { title: "Coefficients", names, values: names.map((n) => rec[n]!), low: null, high: null, xName: "coefficient", note };
  },
  toEcharts: barsCiOption,
};
const importances: Spec<BarsCi> = {
  kind: "importances",
  label: "Feature importances",
  purpose: "model",
  doc: "Permutation importance (mean ± std across splits) when the run computed it, else the model's own importances (impurity / gain), else |coefficient|.",
  inputs: { needs: ["run"] },
  options: [{ name: "source", type: "enum", default: "auto", choices: ["auto", "permutation", "model", "coefficients"] }, { name: "top", type: "int", default: 20, min: 1, max: 500 }],
  compute(ctx, r) {
    const run = runOf(ctx);
    const intro = (run.final.introspection ?? {}) as Record<string, unknown>;
    const src = r.options.source as string;
    let out: Omit<BarsCi, "names" | "values" | "low" | "high"> & { names: string[]; values: number[]; err: number[] | null };
    const pi = run.permutationImportance;
    if ((src === "auto" || src === "permutation") && pi) {
      out = { title: `Permutation importance (${pi.evalSet}, ${pi.nRepeats} repeats)`, names: pi.features, values: pi.mean, err: pi.stdAcrossSplits, xName: `drop in ${pi.scoring}`, note: "" };
    } else if ((src === "auto" || src === "model") && intro.importances && typeof intro.importances === "object") {
      const rec = intro.importances as Record<string, number>;
      out = { title: "Model importances (impurity / gain)", names: Object.keys(rec), values: Object.values(rec), err: null, xName: "importance", note: "Impurity importances favour features with many distinct values; prefer permutation importance." };
    } else if ((src === "auto" || src === "coefficients") && intro.coefficients) {
      const co = intro.coefficients as Record<string, number> | Array<Record<string, number>>;
      const rec = Array.isArray(co) ? (co[0] as Record<string, number>) : co;
      out = { title: "|Coefficient|", names: Object.keys(rec), values: Object.values(rec).map(Math.abs), err: null, xName: "|coefficient|", note: "Comparable only when the features share a scale (standardize them first)." };
    } else throw new Error(src === "permutation" ? "This run has no permutation importance (turn it on in the evaluation settings)." : "This model reports no importances.");
    const order = argsortWasm(ex(ctx), out.values.map((v) => -v)).slice(0, r.options.top as number);
    return { title: out.title, names: order.map((i) => out.names[i]!), values: order.map((i) => out.values[i]!), low: out.err ? order.map((i) => out.values[i]! - out.err![i]!) : null, high: out.err ? order.map((i) => out.values[i]! + out.err![i]!) : null, xName: out.xName, note: out.note };
  },
  toEcharts: barsCiOption,
};

// ── classification ───────────────────────────────────────────────────────
interface ConfusionData {
  set: string;
  labels: string[];
  counts: number[][];
  shown: number[][];
  normalize: string;
}
const confusion: Spec<ConfusionData> = {
  kind: "confusion",
  label: "Confusion matrix",
  purpose: "model",
  doc: "True class (rows) against predicted class (columns): counts, or proportions of each true class, predicted class or all rows.",
  inputs: { needs: ["run"] },
  options: [EVAL_OPTION, { name: "normalize", type: "enum", default: "none", choices: ["none", "true", "pred", "all"] }],
  compute(ctx, r) {
    const run = runOf(ctx);
    needTask(run, ["binary", "multiclass"], "The confusion matrix");
    const e = evalView(run, r.options.evalSet as string);
    const labels = classNames(run);
    const k = labels.length;
    const flat = contingency(ex(ctx), e.yTrue, e.predictions, k, k);
    const counts = labels.map((_, i) => flat.slice(i * k, (i + 1) * k));
    const norm = r.options.normalize as string;
    const rowS = counts.map((row) => row.reduce((s, v) => s + v, 0));
    const colS = labels.map((_, j) => counts.reduce((s, row) => s + row[j]!, 0));
    const all = rowS.reduce((s, v) => s + v, 0);
    const shown = counts.map((row, i) => row.map((v, j) => (norm === "true" ? (rowS[i] ? v / rowS[i]! : 0) : norm === "pred" ? (colS[j] ? v / colS[j]! : 0) : norm === "all" ? (all ? v / all : 0) : v)));
    return { set: e.name, labels, counts, shown, normalize: norm };
  },
  toEcharts: (d) => {
    const c = pal();
    let max = 0;
    for (const row of d.shown) for (const v of row) max = Math.max(max, v);
    const label = (v: number) => (d.normalize === "none" ? String(v) : v.toFixed(2));
    return {
      ...base(`Confusion matrix (${d.set}${d.normalize === "none" ? "" : `, normalized over ${d.normalize}`})`),
      grid: { left: 100, right: 30, top: 56, bottom: 64 },
      xAxis: { type: "category", name: "predicted", nameLocation: "middle", nameGap: 36, data: d.labels, position: "bottom" },
      yAxis: { type: "category", name: "true", nameLocation: "middle", nameGap: 70, data: d.labels, inverse: true },
      visualMap: { min: 0, max: max || 1, show: false, inRange: { color: [c.white, c.blue] } },
      series: [{ type: "heatmap", label: { show: true }, data: d.shown.flatMap((row, i) => row.map((v, j) => ({ value: [j, i, v], label: { formatter: label(v), color: v > (max || 1) * 0.6 ? c.white : c.black } }))) }],
    } as EChartsOption;
  },
};
interface CurveSet<T> {
  set: string;
  kind: "probability" | "decision";
  curves: Array<{ name: string; curve: T; prevalence: number }>;
}
function oneVsRest<T>(ctx: ChartContext, which: string, label: string, f: (y01: number[], s: number[]) => T): CurveSet<T> {
  const run = runOf(ctx);
  needTask(run, ["binary", "multiclass"], label);
  const e = evalView(run, which);
  const labels = classNames(run);
  const classes = run.task === "binary" ? [1] : labels.map((_, c) => c);
  let kind: "probability" | "decision" = "probability";
  const curves = classes.map((c) => {
    const s = scoreFor(run, e, c);
    kind = s.kind;
    const y01 = e.yTrue.map((y): number => (y === c ? 1 : 0));
    const pos = y01.reduce((a, b) => a + b, 0);
    return { name: run.task === "binary" ? `${labels[1] ?? "1"} (positive)` : `${labels[c] ?? c} vs rest`, curve: f(y01, s.score), prevalence: y01.length ? pos / y01.length : 0 };
  });
  return { set: e.name, kind, curves };
}
const roc: Spec<CurveSet<RocCurve>> = {
  kind: "roc",
  label: "ROC curve",
  purpose: "model",
  doc: "True positive rate against false positive rate over all thresholds (sklearn roc_curve), AUC in the legend; one-vs-rest per class for multiclass.",
  inputs: { needs: ["run"] },
  options: [EVAL_OPTION],
  compute: (ctx, r) => oneVsRest(ctx, r.options.evalSet as string, "The ROC curve", (y, s) => rocCurve(ex(ctx), y, s)),
  toEcharts: (d) => ({
    ...base(`ROC curve (${d.set})`),
    legend: { bottom: 0 },
    grid: { left: 64, right: 24, top: 48, bottom: 72 },
    xAxis: unitAxis("false positive rate"),
    yAxis: unitAxis("true positive rate"),
    series: [
      ...d.curves.map((c) => ({ name: `${c.name}: AUC ${fmt(c.curve.auc)}`, type: "line", showSymbol: false, data: c.curve.fpr.map((x, i) => [x, c.curve.tpr[i]!]) })),
      { name: "chance", type: "line", showSymbol: false, data: [[0, 0], [1, 1]], lineStyle: { color: pal().black, type: "dashed" } },
    ],
  }) as EChartsOption,
};
const pr: Spec<CurveSet<PrCurve>> = {
  kind: "pr",
  label: "Precision–recall curve",
  purpose: "model",
  doc: "Precision against recall over all thresholds (sklearn precision_recall_curve), average precision in the legend, prevalence as the chance level.",
  inputs: { needs: ["run"] },
  options: [EVAL_OPTION],
  compute: (ctx, r) => oneVsRest(ctx, r.options.evalSet as string, "The precision–recall curve", (y, s) => prCurve(ex(ctx), y, s)),
  toEcharts: (d) => ({
    ...base(`Precision–recall curve (${d.set})`),
    legend: { bottom: 0 },
    grid: { left: 64, right: 24, top: 48, bottom: 72 },
    xAxis: unitAxis("recall"),
    yAxis: unitAxis("precision"),
    series: [
      ...d.curves.map((c) => ({ name: `${c.name}: AP ${fmt(c.curve.averagePrecision)}`, type: "line", step: "end", showSymbol: false, data: c.curve.recall.map((x, i) => [x, c.curve.precision[i]!]) })),
      ...(d.curves.length === 1 ? [{ name: `chance (prevalence ${fmt(d.curves[0]!.prevalence, 2)})`, type: "line", showSymbol: false, data: [[0, d.curves[0]!.prevalence], [1, d.curves[0]!.prevalence]], lineStyle: { color: pal().black, type: "dashed" } }] : []),
    ],
  }) as EChartsOption,
};
interface ReliabilityData {
  set: string;
  strategy: string;
  curves: Array<{ name: string; probPred: number[]; probTrue: number[]; counts: number[] }>;
  edges: number[];
  hist: number[];
}
const reliability: Spec<ReliabilityData> = {
  kind: "reliability",
  label: "Reliability diagram (calibration)",
  purpose: "model",
  doc: "Observed fraction of positives against the mean predicted probability per bin (sklearn calibration_curve), with the count of rows per bin below.",
  inputs: { needs: ["run"] },
  options: [EVAL_OPTION, { name: "bins", type: "int", default: 10, min: 2, max: 50 }, { name: "strategy", type: "enum", default: "uniform", choices: ["uniform", "quantile"] }],
  compute(ctx, r) {
    const run = runOf(ctx);
    needTask(run, ["binary", "multiclass"], "The reliability diagram");
    const e = evalView(run, r.options.evalSet as string);
    const labels = classNames(run);
    if (!probaOf(e, labels.length)) throw new Error("The reliability diagram needs predicted probabilities (this model gives none; try a calibrated model).");
    const nb = r.options.bins as number;
    const classes = run.task === "binary" ? [1] : labels.map((_, c) => c);
    const curves = classes.map((c) => {
      const s = scoreFor(run, e, c).score;
      const cc = calibrationCurve(ex(ctx), e.yTrue.map((y) => (y === c ? 1 : 0)), s, nb, r.options.strategy as "uniform");
      return { name: run.task === "binary" ? (labels[1] ?? "1") : (labels[c] ?? String(c)), ...cc };
    });
    const s1 = scoreFor(run, e, classes[0]!).score;
    const h = hist2d(ex(ctx), s1, s1.map(() => 0), 20, 1, [0, 1], [-1, 1]);
    return { set: e.name, strategy: r.options.strategy as string, curves, edges: Array.from({ length: 21 }, (_, i) => i / 20), hist: h };
  },
  toEcharts: (d) => {
    const c = pal();
    return {
      ...base(`Reliability diagram (${d.set}, ${d.strategy} bins)`),
      legend: { bottom: 0 },
      grid: [{ left: 64, right: 24, top: 48, height: "52%" }, { left: 64, right: 24, top: "72%", bottom: 64 }],
      xAxis: [{ ...unitAxis(""), gridIndex: 0 }, { ...unitAxis("mean predicted probability"), gridIndex: 1 }],
      yAxis: [{ ...unitAxis("fraction of positives"), gridIndex: 0 }, { type: "value", gridIndex: 1, name: "rows", minInterval: 1 }],
      series: [
        { name: "perfectly calibrated", type: "line", showSymbol: false, data: [[0, 0], [1, 1]], lineStyle: { color: c.black, type: "dashed" } },
        ...d.curves.map((k) => ({ name: k.name, type: "line", symbolSize: 6, data: k.probPred.map((x, i) => ({ value: [x, k.probTrue[i]!], name: `n=${k.counts[i]}` })) })),
        { name: `predicted probability (${d.curves[0]?.name})`, type: "bar", xAxisIndex: 1, yAxisIndex: 1, barWidth: "90%", data: d.hist.map((v, i) => [(d.edges[i]! + d.edges[i + 1]!) / 2, v]), itemStyle: { color: c.blue, opacity: 0.6 } },
      ],
    } as EChartsOption;
  },
};
const probaHist: Spec<HistData> = {
  kind: "proba_hist",
  label: "Predicted probability by true class",
  purpose: "model",
  doc: "Histogram of the predicted probability of the positive (or chosen) class, one colour per true class: good separation shows two humps far apart.",
  inputs: { needs: ["run"] },
  options: [EVAL_OPTION, { name: "class", type: "string", default: "", doc: "Class whose probability is shown (default: positive / first)." }, { name: "bins", type: "int", default: 20, min: 2, max: 100 }],
  compute(ctx, r) {
    const run = runOf(ctx);
    needTask(run, ["binary", "multiclass"], "The probability histogram");
    const e = evalView(run, r.options.evalSet as string);
    const labels = classNames(run);
    const want = r.options.class as string;
    const c = want ? labels.indexOf(want) : run.task === "binary" ? 1 : 0;
    if (c < 0) throw new Error(`Unknown class "${want}".`);
    const s = scoreFor(run, e, c);
    if (s.kind !== "probability") throw new Error("This model gives no probabilities.");
    const nb = r.options.bins as number;
    const k = labels.length;
    const flat = hist2d(ex(ctx), s.score, e.yTrue, nb, k, [0, 1], [-0.5, k - 0.5]);
    const counts = labels.map((_, t) => flat.slice(t * nb, (t + 1) * nb));
    return { title: `P(${labels[c]}) by true class (${e.name})`, xName: `predicted probability of ${labels[c]}`, edges: Array.from({ length: nb + 1 }, (_, i) => i / nb), counts, names: labels.map((l) => `true ${l}`), marks: [] };
  },
  toEcharts: histOption,
};
interface ThresholdData {
  set: string;
  positive: string;
  curve: PrCurve;
  youden: number;
  bestF1: { threshold: number; f1: number };
}
const thresholdPlot: Spec<ThresholdData> = {
  kind: "threshold",
  label: "Precision, recall and F1 vs threshold",
  purpose: "model",
  doc: "Binary classification: precision, recall and F1 of the positive class at every threshold on its score, with the best-F1 and Youden-J thresholds marked.",
  inputs: { needs: ["run"] },
  options: [EVAL_OPTION],
  compute(ctx, r) {
    const run = runOf(ctx);
    needTask(run, ["binary"], "The threshold plot");
    const e = evalView(run, r.options.evalSet as string);
    const s = scoreFor(run, e, 1).score;
    const y01 = e.yTrue.map((y) => (y === 1 ? 1 : 0));
    const curve = prCurve(ex(ctx), y01, s);
    const t = thresholdScan(ex(ctx), y01, s);
    return { set: e.name, positive: classNames(run)[1] ?? "1", curve, youden: t.youden.threshold, bestF1: { threshold: t.f1.threshold, f1: t.f1.f1 } };
  },
  toEcharts: (d) => {
    const c = pal();
    const th = d.curve.thresholds;
    const line = (x: number, name: string, color: string) => ({ name, type: "line", showSymbol: false, data: [[x, 0], [x, 1]], lineStyle: { color, type: "dashed" } });
    return {
      ...base(`Threshold plot for ${d.positive} (${d.set})`),
      legend: { bottom: 0 },
      grid: { left: 64, right: 24, top: 48, bottom: 72 },
      tooltip: { trigger: "axis" },
      xAxis: vAxis("threshold"),
      yAxis: unitAxis(""),
      series: [
        { name: "precision", type: "line", step: "end", showSymbol: false, data: th.map((x, i) => [x, d.curve.precision[i]!]) },
        { name: "recall", type: "line", step: "end", showSymbol: false, data: th.map((x, i) => [x, d.curve.recall[i]!]) },
        { name: "F1", type: "line", step: "end", showSymbol: false, data: th.map((x, i) => [x, d.curve.f1[i]!]) },
        line(d.bestF1.threshold, `best F1 ${fmt(d.bestF1.f1)} at ${fmt(d.bestF1.threshold)}`, c.red),
        line(d.youden, `Youden J at ${fmt(d.youden)}`, c.black),
      ],
    } as EChartsOption;
  },
};

// ── cross-validation, loss ───────────────────────────────────────────────
interface FoldData {
  metric: string;
  sets: string[];
  values: number[][];
  boxes: Array<ReturnType<typeof boxStats> | null>;
}
const cvFolds: Spec<FoldData> = {
  kind: "cv_folds",
  label: "Metric across CV folds",
  purpose: "model",
  doc: "One point per split for a metric, per evaluation set (and train), with a box: the spread shows how stable the score is.",
  inputs: { needs: ["run"] },
  options: [{ name: "metric", type: "string", default: "", doc: "Metric id (default: the first one)." }],
  compute(ctx, r) {
    const run = runOf(ctx);
    if (run.splits.length < 2) throw new Error("Needs a cross-validation (more than one split).");
    const first = run.splits[0]!.evals.find((e) => e.name !== "train") ?? run.splits[0]!.evals[0];
    const metric = (r.options.metric as string) || Object.keys(first?.metrics ?? {}).find((m) => typeof first!.metrics[m] === "number") || "";
    if (!metric) throw new Error("No metric to show.");
    const sets = [...new Set(run.splits.flatMap((s) => s.evals.map((e) => e.name)))];
    const withTrain = run.splits.some((s) => typeof s.trainMetrics[metric] === "number");
    const names = withTrain && !sets.includes("train") ? [...sets, "train"] : sets;
    const values = names.map((n) => run.splits.map((s) => (n === "train" && !s.evals.some((e) => e.name === "train") ? s.trainMetrics[metric] : s.evals.find((e) => e.name === n)?.metrics[metric])).filter((v): v is number => typeof v === "number" && Number.isFinite(v)));
    return { metric, sets: names, values, boxes: values.map((v) => (v.length ? boxStats(ex(ctx), v) : null)) };
  },
  toEcharts: (d) => ({
    ...base(`${d.metric} across ${Math.max(...d.values.map((v) => v.length))} splits`),
    xAxis: { type: "category", data: d.sets.map((s, i) => `${s} (n=${d.values[i]!.length})`) },
    yAxis: vAxis(d.metric),
    series: [
      { type: "boxplot", data: d.boxes.map((b) => (b ? [b.low, b.q1, b.q2, b.q3, b.high] : [])), itemStyle: { color: pal().white } },
      { type: "scatter", symbolSize: 7, data: d.values.flatMap((v, i) => v.map((x) => [i, x])), itemStyle: { opacity: 0.75 } },
    ],
  }) as EChartsOption,
};
interface LossData {
  loss: number[];
  stopped: number | null;
}
const lossCurve: Spec<LossData> = {
  kind: "loss_curve",
  label: "Training loss curve",
  purpose: "model",
  doc: "Training loss per epoch of the final neural network (MLP), with the early-stopping epoch.",
  inputs: { needs: ["run"] },
  options: [],
  compute(ctx) {
    const intro = (runOf(ctx).final.introspection ?? {}) as Record<string, unknown>;
    const loss = intro.lossHistory as number[] | undefined;
    if (!Array.isArray(loss) || !loss.length) throw new Error("This model records no loss history (neural networks do).");
    return { loss, stopped: typeof intro.earlyStoppedEpoch === "number" ? intro.earlyStoppedEpoch : null };
  },
  toEcharts: (d) => ({
    ...base(`Training loss (${d.loss.length} epochs)`),
    tooltip: { trigger: "axis" },
    xAxis: { type: "value", name: "epoch", nameLocation: "middle", nameGap: 28, min: 1 },
    yAxis: vAxis("loss"),
    series: [{ name: "loss", type: "line", showSymbol: d.loss.length <= 60, data: d.loss.map((v, i) => [i + 1, v]), ...(d.stopped !== null ? { markLine: { symbol: "none", data: [{ xAxis: d.stopped, name: "early stop" }], lineStyle: { color: pal().red, type: "dashed" } } } : {}) }],
  }) as EChartsOption,
};

// ── decomposition ────────────────────────────────────────────────────────
interface ScreeData {
  ratio: number[];
  cumulative: number[];
}
const scree: Spec<ScreeData> = {
  kind: "scree",
  label: "Scree plot",
  purpose: "model",
  doc: "Share of variance explained by each principal component, and the cumulative share.",
  inputs: { needs: ["run"] },
  options: [],
  compute(ctx) {
    const intro = (runOf(ctx).final.introspection ?? {}) as Record<string, unknown>;
    const ratio = intro.explainedVarianceRatio as number[] | undefined;
    if (!Array.isArray(ratio)) throw new Error("The scree plot is for PCA models.");
    let s = 0;
    return { ratio, cumulative: ratio.map((v) => (s += v)) };
  },
  toEcharts: (d) => ({
    ...base("Variance explained by component"),
    legend: { bottom: 0 },
    tooltip: { trigger: "axis" },
    xAxis: { type: "category", data: d.ratio.map((_, i) => `PC${i + 1}`) },
    yAxis: { type: "value", min: 0, max: 1, name: "share of variance" },
    series: [
      { name: "component", type: "bar", data: d.ratio },
      { name: "cumulative", type: "line", data: d.cumulative, lineStyle: { color: pal().red }, itemStyle: { color: pal().red } },
    ],
  }) as EChartsOption,
};
interface BiplotData {
  scores: Array<[number, number]>;
  arrows: Array<{ name: string; x: number; y: number }>;
  ratio: [number, number] | null;
  set: string;
}
const biplot: Spec<BiplotData> = {
  kind: "biplot",
  label: "PCA biplot",
  purpose: "model",
  doc: "Rows on the first two principal components, with each feature's loading drawn as an arrow (rescaled to the scores).",
  inputs: { needs: ["run"] },
  options: [EVAL_OPTION, { name: "maxArrows", type: "int", default: 15, min: 1, max: 100 }],
  compute(ctx, r) {
    const run = runOf(ctx);
    needTask(run, ["decomposition"], "The biplot");
    const e = evalView(run, r.options.evalSet as string);
    const intro = (run.final.introspection ?? {}) as Record<string, unknown>;
    const loadings = intro.loadings as Array<Record<string, number>> | undefined;
    const n = e.yTrue.length || e.predictions.length;
    const comp = e.components ?? [];
    const w = n ? comp.length / n : 0;
    if (!loadings || loadings.length < 2 || w < 2) throw new Error("The biplot needs a PCA with at least two components.");
    const scores = Array.from({ length: n }, (_, i) => [comp[i * w]!, comp[i * w + 1]!] as [number, number]);
    const names = Object.keys(loadings[0]!);
    const len = names.map((f) => Math.hypot(loadings[0]![f]!, loadings[1]![f]!));
    const order = argsortWasm(ex(ctx), len.map((v) => -v)).slice(0, r.options.maxArrows as number);
    const [x0, x1] = range(scores.map((s) => s[0]));
    const [y0, y1] = range(scores.map((s) => s[1]));
    const reach = Math.max(Math.abs(x0), Math.abs(x1), Math.abs(y0), Math.abs(y1));
    const scale = len[order[0]!]! > 0 ? (0.8 * reach) / len[order[0]!]! : 1;
    const ratio = intro.explainedVarianceRatio as number[] | undefined;
    return { scores, arrows: order.map((j) => ({ name: names[j]!, x: loadings[0]![names[j]!]! * scale, y: loadings[1]![names[j]!]! * scale })), ratio: ratio && ratio.length >= 2 ? [ratio[0]!, ratio[1]!] : null, set: e.name };
  },
  toEcharts: (d) => {
    const c = pal();
    const pct = (k: 0 | 1) => (d.ratio ? ` (${(d.ratio[k] * 100).toFixed(1)}%)` : "");
    return {
      ...base(`PCA biplot (${d.set})`),
      xAxis: vAxis(`PC1${pct(0)}`),
      yAxis: vAxis(`PC2${pct(1)}`),
      series: [
        { type: "scatter", symbolSize: 4, data: d.scores, itemStyle: { opacity: 0.5 } },
        ...d.arrows.map((a) => ({ name: a.name, type: "line", symbol: ["none", "arrow"], symbolSize: 8, data: [[0, 0], [a.x, a.y]], lineStyle: { color: c.red, width: 1.5 }, itemStyle: { color: c.red }, endLabel: { show: true, formatter: a.name, color: c.black, fontSize: 10 } })),
      ],
    } as EChartsOption;
  },
};

// ── clustering, anomaly ──────────────────────────────────────────────────
interface ClusterScatter {
  xName: string;
  yName: string;
  clusters: string[];
  points: Array<[number, number, number]>;
  /** Row id of each point. */
  rowIds: string[];
}
const clusterScatter: Spec<ClusterScatter> = {
  kind: "cluster_scatter",
  label: "Clusters on two columns",
  purpose: "model",
  doc: "Rows on two dataset columns, coloured by their cluster (noise, label −1, in black).",
  inputs: { columns: { min: 2, max: 2, numeric: true }, needs: ["run", "dataset"] },
  options: [EVAL_OPTION],
  compute(ctx, r) {
    const run = runOf(ctx);
    needTask(run, ["clustering"], "The cluster scatter");
    const e = evalView(run, r.options.evalSet as string);
    const ds = ctx.dataset!;
    const col = (ref: string) => {
      const c = ds.columns.find((x) => x.meta.id === ref || x.meta.name === ref);
      if (!c) throw new Error(`Column "${ref}" not found.`);
      return c;
    };
    const xc = col(r.columns[0]!);
    const yc = col(r.columns[1]!);
    const at = new Map(ds.rowIds.map((id, i) => [id, i]));
    const clusters = [...new Set(e.predictions)].sort((a, b) => a - b);
    const code = new Map(clusters.map((l, k) => [l, k]));
    const points: ClusterScatter["points"] = [];
    const rowIds: string[] = [];
    e.rowIds.forEach((id, k) => {
      const i = at.get(id);
      if (i === undefined || !xc.valid[i] || !yc.valid[i]) return;
      points.push([Number(xc.values[i]), Number(yc.values[i]), code.get(e.predictions[k]!)!]);
      rowIds.push(id);
    });
    return { xName: xc.meta.name, yName: yc.meta.name, clusters: clusters.map((l) => (l === -1 ? "noise" : `cluster ${l}`)), points, rowIds };
  },
  toEcharts: (d) => ({
    ...base(`Clusters: ${d.yName} vs ${d.xName}`),
    legend: { bottom: 0 },
    xAxis: vAxis(d.xName),
    yAxis: vAxis(d.yName),
    series: d.clusters.map((name, k) => ({ name, type: "scatter", symbolSize: 5, data: d.points.filter((p) => p[2] === k).map((p) => [p[0], p[1]]), ...(name === "noise" ? { itemStyle: { color: pal().black, opacity: 0.5 } } : { itemStyle: { opacity: 0.75 } }) })),
  }) as EChartsOption,
};
interface SilhouetteData {
  clusters: Array<{ name: string; values: number[] }>;
  mean: number;
  n: number;
}
const silhouettePlot: Spec<SilhouetteData> = {
  kind: "silhouette",
  label: "Silhouette plot",
  purpose: "model",
  doc: "Each training row's silhouette (sklearn silhouette_samples, on the model's input features), sorted within its cluster; the dashed line is the mean. Noise rows are left out.",
  inputs: { needs: ["run"] },
  options: [],
  compute(ctx) {
    const run = runOf(ctx);
    const s = run.final.diagnostics?.silhouette;
    if (!s) throw new Error("No silhouette for this run: it needs a clustering with at least two clusters on at most 5000 rows.");
    const labels = [...new Set(s.labels.filter((l) => l >= 0))].sort((a, b) => a - b);
    const clusters = labels.map((l) => {
      const v = s.values.filter((_, i) => s.labels[i] === l);
      return { name: `cluster ${l}`, values: sortWasm(ex(ctx), v).reverse() };
    });
    const all = clusters.flatMap((c) => c.values);
    return { clusters, mean: all.reduce((a, b) => a + b, 0) / Math.max(all.length, 1), n: all.length };
  },
  toEcharts: (d) => {
    let y = 0;
    const series = d.clusters.map((c) => {
      const data = c.values.map((v) => [v, y++]);
      y += Math.max(2, Math.round(d.n / 60));
      return { name: `${c.name} (n=${c.values.length})`, type: "bar", barWidth: "100%", barCategoryGap: 0, data, encode: { x: 0, y: 1 } };
    });
    return {
      ...base(`Silhouette plot (mean ${fmt(d.mean)})`),
      legend: { bottom: 0 },
      grid: { left: 40, right: 24, top: 48, bottom: 72 },
      xAxis: { type: "value", min: Math.min(-0.1, ...d.clusters.flatMap((c) => c.values.slice(-1))), max: 1, name: "silhouette", nameLocation: "middle", nameGap: 28 },
      yAxis: { type: "value", inverse: true, show: false, max: y },
      series: [...series, { name: "mean", type: "line", showSymbol: false, data: [[d.mean, 0], [d.mean, y]], lineStyle: { color: pal().red, type: "dashed" } }],
    } as EChartsOption;
  },
};
const anomalyScores: Spec<HistData> = {
  kind: "anomaly_scores",
  label: "Anomaly score histogram",
  purpose: "model",
  doc: "Distribution of anomaly scores (higher = more abnormal), with the model's outlier threshold.",
  inputs: { needs: ["run"] },
  options: [EVAL_OPTION, { name: "bins", type: "int", default: 40, min: 2, max: 200 }],
  compute(ctx, r) {
    const run = runOf(ctx);
    needTask(run, ["anomaly"], "The anomaly score histogram");
    const e = evalView(run, r.options.evalSet as string);
    if (!e.scores) throw new Error("No anomaly scores for these rows.");
    const h = histogramUniform(ex(ctx), e.scores.filter(Number.isFinite), r.options.bins as number);
    const off = (run.final.introspection as Record<string, unknown> | null)?.offset;
    return { title: `Anomaly scores (${e.name}, n=${e.scores.length})`, xName: "anomaly score", edges: h.edges, counts: [h.counts], names: ["rows"], marks: typeof off === "number" ? [{ x: -off, label: "outlier threshold" }] : [] };
  },
  toEcharts: histOption,
};
interface KDistData {
  k: number;
  sorted: number[];
  columns: string[];
}
const kDistance: Spec<KDistData> = {
  kind: "k_distance",
  label: "k-distance plot (DBSCAN ε)",
  purpose: "data",
  doc: "Distance from each row to its k-th nearest other row, sorted: the elbow suggests DBSCAN's ε (take k = min_samples − 1). Use the scaling the model will see.",
  inputs: { columns: { min: 1, max: 50, numeric: true }, needs: ["dataset"] },
  options: [{ name: "k", type: "int", default: 4, min: 1, max: 100 }],
  compute(ctx, r) {
    const ds = ctx.dataset!;
    const cs = r.columns.map((ref) => {
      const c = ds.columns.find((x) => x.meta.id === ref || x.meta.name === ref);
      if (!c) throw new Error(`Column "${ref}" not found.`);
      return c;
    });
    const rows = ds.rowIds.map((_, i) => i).filter((i) => cs.every((c) => c.valid[i] && Number.isFinite(Number(c.values[i]))));
    if (rows.length > 20000) throw new Error("Too many rows for the k-distance plot (at most 20 000).");
    const X = rows.flatMap((i) => cs.map((c) => Number(c.values[i])));
    const k = r.options.k as number;
    return { k, sorted: sortWasm(ex(ctx), kDistances(ex(ctx), X, cs.length, k)), columns: cs.map((c) => c.meta.name) };
  },
  toEcharts: (d) => ({
    ...base(`Sorted ${d.k}-distance (${d.sorted.length} rows)`),
    tooltip: { trigger: "axis" },
    xAxis: { type: "value", name: "rows, sorted", nameLocation: "middle", nameGap: 28, min: 0, max: d.sorted.length },
    yAxis: vAxis(`distance to ${d.k}-th neighbour`),
    series: [{ type: "line", showSymbol: false, data: d.sorted.map((v, i) => [i, v]) }],
  }) as EChartsOption,
};

// ── row payloads (8.4) ───────────────────────────────────────────────────
const firstSeries = <T extends { rowIds: string[] }>(d: T, p: { seriesIndex: number; dataIndex: number }) => (p.seriesIndex === 0 && d.rowIds[p.dataIndex] !== undefined ? [d.rowIds[p.dataIndex]!] : []);
predVsActual.rowsAt = firstSeries;
residVsFitted.rowsAt = firstSeries;
scaleLocation.rowsAt = firstSeries;
residLeverage.rowsAt = firstSeries;
clusterScatter.rowsAt = (d, p) => {
  const members = d.points.map((_, i) => i).filter((i) => d.points[i]![2] === p.seriesIndex);
  const i = members[p.dataIndex];
  return i === undefined ? [] : [d.rowIds[i]!];
};

for (const s of [predVsActual, residVsFitted, residualQq, residualHist, scaleLocation, residLeverage, coefficients, importances, confusion, roc, pr, reliability, probaHist, thresholdPlot, cvFolds, lossCurve, scree, biplot, clusterScatter, silhouettePlot, anomalyScores, kDistance] as ChartSpec<unknown>[]) registerChart(s);
