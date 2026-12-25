/**
 * Report builder (engines plan 7.1): every applicable metric of the registry for a run's
 * outputs, with a confidence interval (percentile bootstrap over rows, or Wilson for
 * proportions), plus the tables a report shows (class report, confusion matrix, thresholds,
 * residual diagnostics, cluster sizes, contingency).
 */
import type { EngineExports } from "../engine/types";
import type { ParamValues } from "../core/params";
import { MetricUndefinedError, multiclassConfusion } from "../engine/metrics-api";
import { bootstrapInterval, breuschPagan, durbinWatson, jarqueBera, shapiroWilk, wilsonInterval } from "../engine/stats-api";
import * as E from "../engine/metrics-ext-api";
import { alloc, readF64, writeF64 } from "../engine/memory";
import { availableOutputs, getMetric, metricsFor, resolveMetricParams, type MetricInput, type MetricSpec } from "./registry";
import "./specs";

export interface MetricValue {
  id: string;
  label: string;
  value: number | null;
  direction: MetricSpec["direction"];
  ci: { low: number; high: number; method: "bootstrap" | "wilson"; level: number } | null;
  /** Why the value (or its interval) is missing. */
  note?: string;
}

export interface MetricReport {
  task: MetricInput["task"];
  n: number;
  metrics: MetricValue[];
  details: Record<string, unknown>;
}

export interface EvaluateOptions {
  /** Only these metrics (default: every applicable one). */
  ids?: string[];
  /** Per-metric parameters, e.g. { pinball_loss: { alpha: 0.9 } }. */
  params?: Record<string, ParamValues>;
  /** false: no intervals (per-split summaries). */
  ci?: false | { nResamples?: number; confidenceLevel?: number; seed?: bigint };
  /** Include the tables (default true). */
  details?: boolean;
}

/** The rows `idx` of every per-row array of the input. */
export function subsetInput(input: MetricInput, idx: ArrayLike<number>): MetricInput {
  const take = (v?: number[], w = 1) => {
    if (!v) return undefined;
    const out = new Array<number>(idx.length * w);
    for (let r = 0; r < idx.length; r++) for (let j = 0; j < w; j++) out[r * w + j] = v[idx[r]! * w + j]!;
    return out;
  };
  const o: MetricInput = { task: input.task };
  if (input.k !== undefined) o.k = input.k;
  if (input.nFeatures !== undefined) o.nFeatures = input.nFeatures;
  if (input.nModelFeatures !== undefined) o.nModelFeatures = input.nModelFeatures;
  const set = <K extends keyof MetricInput>(key: K, v: MetricInput[K] | undefined) => {
    if (v !== undefined) o[key] = v;
  };
  set("yTrue", take(input.yTrue));
  set("yPred", take(input.yPred));
  set("proba", take(input.proba, input.k ?? 1));
  set("scores", take(input.scores));
  set("X", take(input.X, input.nFeatures ?? 1));
  set("lower", take(input.lower));
  set("upper", take(input.upper));
  return o;
}

function safe(f: () => number): { v: number | null; note?: string } {
  try {
    const v = f();
    return Number.isFinite(v) ? { v } : { v: null, note: "undefined on these rows" };
  } catch (e) {
    if (e instanceof MetricUndefinedError) return { v: null, note: "undefined on these rows" };
    return { v: null, note: e instanceof Error ? e.message : String(e) };
  }
}

/** Run f and free the Wasm buffers it allocated (its results are JS values). */
function scoped<T>(ex: EngineExports, f: () => T): T {
  const mark = ex.heapMark();
  try {
    return f();
  } finally {
    ex.heapReset(mark);
  }
}

export function evaluateMetrics(ex: EngineExports, input: MetricInput, options: EvaluateOptions = {}): MetricReport {
  const kept = finiteRows(input);
  if (!kept) return scoped(ex, () => evaluateInner(ex, input, options));
  // Rows with a non-finite output (NaN, ±∞: for example a diverged model) are left out, as missing values
  // are: every metric is computed on the same rows, and the ranking metrics never see a NaN score.
  const r = scoped(ex, () => evaluateInner(ex, subsetInput(input, kept.rows), options));
  const note = `${kept.dropped} row(s) with a non-finite value left out.`;
  return { ...r, metrics: r.metrics.map((m) => ({ ...m, note: m.note ? `${m.note} ${note}` : note })) };
}

/** The rows whose every value is finite (null when there are all of them). */
function finiteRows(input: MetricInput): { rows: number[]; dropped: number } | null {
  const n = input.yPred?.length ?? input.yTrue?.length ?? 0;
  const ok = new Array<boolean>(n).fill(true);
  const mark = (v: number[] | undefined, w = 1) => {
    if (!v) return;
    for (let i = 0; i < v.length; i++) if (!Number.isFinite(v[i]!)) ok[Math.floor(i / w)] = false;
  };
  mark(input.yTrue);
  mark(input.yPred);
  mark(input.proba, input.k ?? 1);
  mark(input.scores);
  mark(input.X, input.nFeatures ?? 1);
  mark(input.lower);
  mark(input.upper);
  const rows = ok.flatMap((v, i) => (v ? [i] : []));
  return rows.length === n ? null : { rows, dropped: n - rows.length };
}

function evaluateInner(ex: EngineExports, input: MetricInput, options: EvaluateOptions): MetricReport {
  const n = input.yPred?.length ?? input.yTrue?.length ?? 0;
  const specs = options.ids ? options.ids.map(getMetric).filter((m) => metricsFor(input).includes(m)) : metricsFor(input);
  const ci = options.ci === false ? null : { nResamples: 500, confidenceLevel: 0.95, seed: 0n, ...(options.ci ?? {}) };
  const metrics: MetricValue[] = specs.map((m) => {
    const p = resolveMetricParams(m, options.params?.[m.id]);
    const r = safe(() => m.compute(ex, input, p));
    const out: MetricValue = { id: m.id, label: m.label, value: r.v, direction: m.direction, ci: null, ...(r.note ? { note: r.note } : {}) };
    if (r.v === null || !ci || m.ci === "none") return out;
    try {
      if (m.ci === "wilson" && m.proportion) {
        const { k, n: t } = m.proportion(ex, input, p);
        if (t > 0) {
          const [low, high] = wilsonInterval(ex, k, t, ci.confidenceLevel);
          out.ci = { low, high, method: "wilson", level: ci.confidenceLevel };
        }
      } else if (n >= 2) {
        const b = bootstrapInterval(ex, n, (idx) => scoped(ex, () => safe(() => m.compute(ex, subsetInput(input, idx), p)).v ?? NaN), { nResamples: ci.nResamples, confidenceLevel: ci.confidenceLevel, seed: ci.seed, method: "percentile" });
        if (b.distribution.every((v) => Number.isFinite(v)) && Number.isFinite(b.low) && Number.isFinite(b.high)) out.ci = { low: b.low, high: b.high, method: "bootstrap", level: ci.confidenceLevel };
        else out.note = "No interval: the metric is undefined on some resamples.";
      }
    } catch (e) {
      out.note = `No interval: ${e instanceof Error ? e.message : String(e)}`;
    }
    return out;
  });
  return { task: input.task, n, metrics, details: options.details === false ? {} : metricDetails(ex, input) };
}

/** Tables shown next to the metrics. */
export function metricDetails(ex: EngineExports, input: MetricInput): Record<string, unknown> {
  const have = availableOutputs(input);
  const d: Record<string, unknown> = {};
  const y = input.yTrue;
  const p = input.yPred;
  const tryAdd = (key: string, f: () => unknown) => {
    try {
      d[key] = f();
    } catch (e) {
      d[key] = { unavailable: e instanceof Error ? e.message : String(e) };
    }
  };
  if ((input.task === "binary" || input.task === "multiclass") && y && p) {
    const k = input.k ?? 2;
    const conf = multiclassConfusion(ex, y, p, k);
    d.confusionMatrix = Array.from({ length: k }, (_, r) => conf.slice(r * k, (r + 1) * k));
    tryAdd("classReport", () => E.classReport(ex, conf, k));
    if (input.task === "binary" && have.has("probaOrScores")) {
      const s = input.proba && input.k === 2 ? y.map((_, r) => input.proba![2 * r + 1]!) : input.scores!;
      tryAdd("thresholds", () => ({ basedOn: input.proba ? "probability of class 1" : "decision score", ...E.thresholdScan(ex, y, s) }));
    }
  }
  if (input.task === "regression" && y && p && y.length >= 3) {
    const n = y.length;
    const pa = alloc(ex, n * 8);
    const pb = alloc(ex, n * 8);
    const po = alloc(ex, n * 8);
    writeF64(ex, pa, y);
    writeF64(ex, pb, p);
    if (ex.vecSub(pa, pb, po, n) !== 0) throw new Error("vecSub failed");
    const res = Array.from(readF64(ex, po, n));
    tryAdd("residuals", () => ({
      ...(y.length <= 5000 ? { shapiroWilk: shapiroWilk(ex, res) } : {}),
      jarqueBera: jarqueBera(ex, res),
      durbinWatson: durbinWatson(ex, res),
      breuschPaganOnFitted: breuschPagan(ex, res, p, 1),
      note: "Residuals y − ŷ. Durbin–Watson is meaningful only when rows are in time order.",
    }));
  }
  if (input.task === "clustering" && p) {
    const sizes = new Map<number, number>();
    p.forEach((c) => sizes.set(c, (sizes.get(c) ?? 0) + 1));
    d.clusterSizes = Object.fromEntries([...sizes.entries()].sort((a, b) => a[0] - b[0]));
    d.nClusters = [...sizes.keys()].filter((c) => c !== -1).length;
    d.noiseCount = sizes.get(-1) ?? 0;
    if (y) {
      const a = [...new Set(y)].sort((u, v) => u - v);
      const b = [...new Set(p)].sort((u, v) => u - v);
      const ma = new Map(a.map((x, j) => [x, j]));
      const mb = new Map(b.map((x, j) => [x, j]));
      const c = E.contingency(ex, y.map((v) => ma.get(v)!), p.map((v) => mb.get(v)!), a.length, b.length);
      d.contingency = { rows: a, columns: b, counts: Array.from({ length: a.length }, (_, r) => c.slice(r * b.length, (r + 1) * b.length)) };
    }
  }
  return d;
}
