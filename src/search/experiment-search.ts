/**
 * Hyperparameter search v2 (engines plan 6.7, M-G7). Search spaces come from the algorithm's
 * parameter schema (any number / int / enum / bool / list parameter), not from a fixed list.
 * Every candidate runs through `runExperiment`, so the preprocessing script is refitted inside
 * each training fold. Grid = sklearn ParameterGrid order; random draws use the Wasm PRNG
 * ("search" stream). Nested cross-validation: an outer protocol around the whole search.
 */
import type { EngineExports } from "../engine/types";
import type { ParamSpec, ParamValues } from "../core/params";
import { serializeParams, validateParams } from "../core/params";
import { CancelledError } from "../core/progress";
import { seedPrng, selectStream } from "../engine/api";
import { sampleListIndex, sampleLogUniform, sampleUniform } from "../engine/search-sample-api";
import { fisherYatesIndices } from "../preprocessing/splits/prng-shuffle";
import { apiMean, apiSampleStd } from "../preprocessing/ops/agg-wasm";
import { rebuild } from "../pipeline/ops/util";
import "../models/specs";
import { getAlgorithm, type AlgorithmSpec } from "../models/registry";
import { planExperimentSplits, runExperiment, type EvaluationProtocol, type ExperimentConfig, type ExperimentContext, type ExperimentInput, type ExperimentResult, type MetricSummary } from "../evaluation/protocol";

export type Dimension =
  | { kind: "list"; values: unknown[] }
  | { kind: "uniform"; low: number; high: number }
  | { kind: "log_uniform"; low: number; high: number }
  /** Integers low..high inclusive. */
  | { kind: "int_uniform"; low: number; high: number };

export type SearchSpace = Record<string, Dimension>;

export class SearchError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SearchError";
  }
}

const SEARCHABLE_TYPES = new Set(["number", "int", "enum", "bool", "list"]);

/** Parameters of the algorithm that a search may vary (from its schema). */
export function searchableParams(spec: AlgorithmSpec): ParamSpec[] {
  return spec.params.filter((p) => !p.reportOnly && SEARCHABLE_TYPES.has(p.type) && !(p.type === "list" && p.items === "string"));
}

/** A starting range for a parameter, from its default and bounds (the UI shows it for editing). */
export function suggestDimension(p: ParamSpec): Dimension | null {
  if (p.type === "enum") return { kind: "list", values: [...(p.choices ?? [])] };
  if (p.type === "bool") return { kind: "list", values: [false, true] };
  if (p.type === "list") return { kind: "list", values: [p.default] };
  const d = p.default;
  if (typeof d !== "number") return p.min !== undefined && p.max !== undefined ? { kind: "uniform", low: p.min, high: p.max } : null;
  if (p.type === "int") {
    const lo = p.min ?? -Infinity;
    const hi = p.max ?? Infinity;
    const vals = [...new Set([Math.max(lo, Math.round(d / 2)), d, Math.min(hi, d * 2)])].filter((v) => Number.isInteger(v));
    return { kind: "list", values: vals };
  }
  if (d > 0) {
    const low = p.min !== undefined ? Math.max(p.min, d / 10) : d / 10;
    const high = p.max !== undefined ? Math.min(p.max, d * 10) : d * 10;
    if (low > 0 && high > low) return { kind: "log_uniform", low, high };
  }
  return p.min !== undefined && p.max !== undefined && p.max > p.min ? { kind: "uniform", low: p.min, high: p.max } : null;
}

export function validateSearchSpace(spec: AlgorithmSpec, space: SearchSpace): void {
  const names = Object.keys(space);
  if (!names.length) throw new SearchError("The search space is empty: add at least one parameter.");
  const byName = new Map(searchableParams(spec).map((p) => [p.name, p]));
  for (const n of names) {
    const p = byName.get(n);
    if (!p) throw new SearchError(`"${n}" is not a searchable parameter of ${spec.label}.`);
    const d = space[n]!;
    if (d.kind === "list") {
      if (!d.values.length) throw new SearchError(`The list for "${n}" is empty.`);
      continue;
    }
    if (p.type !== "number" && p.type !== "int") throw new SearchError(`"${n}" takes a list of values, not a range.`);
    if (!(Number.isFinite(d.low) && Number.isFinite(d.high) && d.high > d.low)) throw new SearchError(`The range for "${n}" needs low < high.`);
    if (d.kind === "log_uniform" && !(d.low > 0)) throw new SearchError(`The log-uniform range for "${n}" needs low > 0.`);
    if (d.kind === "int_uniform" && !(Number.isInteger(d.low) && Number.isInteger(d.high))) throw new SearchError(`The integer range for "${n}" needs integer bounds.`);
    if (p.type === "int" && d.kind !== "int_uniform") throw new SearchError(`"${n}" is an integer: use a list or an integer range.`);
  }
}

/** sklearn ParameterGrid: keys sorted, the last key varies fastest. Lists only. */
export function gridCandidates(space: SearchSpace): ParamValues[] {
  const keys = Object.keys(space).sort();
  let out: ParamValues[] = [{}];
  for (const k of keys) {
    const d = space[k]!;
    if (d.kind !== "list") throw new SearchError(`Grid search needs a list of values for "${k}" (ranges are for random search).`);
    out = out.flatMap((c) => d.values.map((v) => ({ ...c, [k]: v })));
  }
  return out;
}

export const FACTORY_RANDOM_ITERATIONS = 10;

/**
 * Random search candidates. Lists only: distinct grid points (all of them when the grid is not
 * larger than nIter, like sklearn ParameterSampler); otherwise independent draws per key (sorted).
 */
export function randomCandidates(ex: EngineExports, space: SearchSpace, nIter: number, seed: bigint): ParamValues[] {
  if (!Number.isInteger(nIter) || nIter < 1) throw new SearchError("The number of random candidates must be ≥ 1.");
  const keys = Object.keys(space).sort();
  if (keys.every((k) => space[k]!.kind === "list")) {
    const grid = gridCandidates(space);
    if (grid.length <= nIter) return grid;
    return fisherYatesIndices(ex, grid.length, seed, "search").slice(0, nIter).map((i) => grid[i]!);
  }
  seedPrng(ex, seed);
  selectStream(ex, "search");
  return Array.from({ length: nIter }, () => {
    const c: ParamValues = {};
    for (const k of keys) {
      const d = space[k]!;
      if (d.kind === "list") c[k] = d.values[sampleListIndex(ex, d.values.length)];
      else if (d.kind === "uniform") c[k] = sampleUniform(ex, d.low, d.high);
      else if (d.kind === "log_uniform") c[k] = sampleLogUniform(ex, d.low, d.high);
      else c[k] = d.low + sampleListIndex(ex, d.high - d.low + 1);
    }
    return c;
  });
}

export interface SearchSettings {
  strategy: "grid" | "random";
  space: SearchSpace;
  /** Random search: number of candidates (default 10). */
  nIter?: number;
  seed?: bigint | number | string;
  /** Metric of the evaluation summary to optimise; auto = r2 (regression) or accuracy. */
  metric?: string;
  /** Evaluation set whose mean is compared; auto = validation when the protocol has one, else test. */
  evalSet?: string;
  /** Re-run the best candidate with the full protocol (final model, baselines; default true). */
  refitBest?: boolean;
}

export interface SearchTrial {
  index: number;
  params: Record<string, unknown>;
  score: number | null;
  std: number | null;
  error: string | null;
  ms: number;
}

export interface SearchOutcome {
  algorithmId: string;
  strategy: "grid" | "random";
  metric: string;
  higherIsBetter: boolean;
  evalSet: string;
  trials: SearchTrial[];
  bestIndex: number | null;
  /** Every trial sharing the best score (the first one wins). */
  tiedBest: number[];
  bestParams: Record<string, unknown> | null;
  /** Ready-to-use parameters of the best candidate (all parameters, defaults included). */
  preset: { algorithmId: string; params: Record<string, unknown> } | null;
  best: ExperimentResult | null;
}

const LOWER_IS_BETTER = new Set(["mae", "rmse", "log_loss"]);

export type SearchConfig = ExperimentConfig & { search: SearchSettings };

export async function runSearch(ex: EngineExports, input: ExperimentInput, config: SearchConfig, ctx: ExperimentContext = {}): Promise<SearchOutcome> {
  const spec = getAlgorithm(config.algorithmId);
  const s = config.search;
  validateSearchSpace(spec, s.space);
  const seed = BigInt(s.seed ?? config.protocol.seed ?? 0);
  const candidates = s.strategy === "grid" ? gridCandidates(s.space) : randomCandidates(ex, s.space, s.nIter ?? FACTORY_RANDOM_ITERATIONS, seed);
  const base = config.params ?? {};
  let metric = s.metric && s.metric !== "auto" ? s.metric : "";
  let evalSet = s.evalSet && s.evalSet !== "auto" ? s.evalSet : "";
  const trials: SearchTrial[] = [];
  for (let i = 0; i < candidates.length; i++) {
    if (ctx.isCancelled?.()) throw new CancelledError("Search cancelled.");
    ctx.onProgress?.({ stage: "search", done: i, total: candidates.length });
    const params = { ...base, ...candidates[i]! };
    const t0 = performance.now();
    const shown = serializeParams(candidates[i]!);
    const problems = validateParams(spec.params, params);
    if (problems.length) {
      trials.push({ index: i, params: shown, score: null, std: null, error: problems.join(" "), ms: 0 });
      continue;
    }
    try {
      const res = await runExperiment(ex, input, { ...config, params, protocol: { ...config.protocol, refit: false }, baselines: false, permutationImportance: null }, {
        ...(ctx.isCancelled ? { isCancelled: ctx.isCancelled } : {}),
        ...(ctx.onProgress ? { onProgress: (p) => ctx.onProgress!({ ...p, label: `candidate ${i + 1}/${candidates.length}${p.label ? `: ${p.label}` : ""}` }) } : {}),
      });
      metric ||= res.task === "regression" ? "r2" : "accuracy";
      evalSet ||= res.summary.validation ? "validation" : res.summary.test ? "test" : "train";
      const m: MetricSummary | undefined = res.summary[evalSet]?.[metric];
      if (!m) throw new Error(`Metric "${metric}" is not available on the ${evalSet} set.`);
      trials.push({ index: i, params: shown, score: m.mean, std: m.std, error: m.mean === null ? `${metric} is undefined on the ${evalSet} set.` : null, ms: performance.now() - t0 });
    } catch (e) {
      if (e instanceof CancelledError) throw e;
      trials.push({ index: i, params: shown, score: null, std: null, error: e instanceof Error ? e.message : String(e), ms: performance.now() - t0 });
    }
  }
  ctx.onProgress?.({ stage: "search", done: candidates.length, total: candidates.length });
  const higher = !LOWER_IS_BETTER.has(metric);
  let bestIndex: number | null = null;
  for (const t of trials) {
    if (t.score === null) continue;
    if (bestIndex === null || (higher ? t.score > trials[bestIndex]!.score! : t.score < trials[bestIndex]!.score!)) bestIndex = t.index;
  }
  const tiedBest = bestIndex === null ? [] : trials.filter((t) => t.score !== null && t.score === trials[bestIndex!]!.score).map((t) => t.index);
  const bestParams = bestIndex === null ? null : { ...base, ...candidates[bestIndex]! };
  let best: ExperimentResult | null = null;
  if (bestParams && (s.refitBest ?? true)) best = await runExperiment(ex, input, { ...config, params: bestParams }, ctx);
  return {
    algorithmId: spec.id,
    strategy: s.strategy,
    metric: metric || "auto",
    higherIsBetter: higher,
    evalSet: evalSet || "test",
    trials,
    bestIndex,
    tiedBest,
    bestParams: bestParams ? serializeParams(bestParams) : null,
    preset: bestParams ? { algorithmId: spec.id, params: best?.params ?? serializeParams(bestParams) } : null,
    best,
  };
}

export interface NestedFold {
  repeat: number;
  fold: number;
  nTrain: number;
  nTest: number;
  bestParams: Record<string, unknown> | null;
  innerScore: number | null;
  /** Metric means on the outer test rows (model refitted with the best parameters on the outer training rows). */
  outerMetrics: Record<string, number | null>;
  baselineMetrics: Record<string, number | null>;
  error: string | null;
}

export interface NestedOutcome {
  algorithmId: string;
  metric: string;
  folds: NestedFold[];
  /** Outer-test metrics across outer folds: the unbiased estimate of the tuned procedure. */
  summary: Record<string, { mean: number | null; std: number | null; n: number }>;
  baselineSummary: Record<string, { mean: number | null; std: number | null; n: number }>;
  /** Search on all rows (the model to use), when requested. */
  final: SearchOutcome | null;
}

/**
 * Nested cross-validation: for every split of `outer`, the whole search (inner protocol =
 * config.protocol) runs on the outer training rows only; the best parameters are then refitted
 * there and scored on the outer test rows.
 */
export async function runNestedSearch(ex: EngineExports, input: ExperimentInput, config: SearchConfig & { outer: EvaluationProtocol; finalSearch?: boolean }, ctx: ExperimentContext = {}): Promise<NestedOutcome> {
  const spec = getAlgorithm(config.algorithmId);
  if (!spec.needsTarget) throw new SearchError("Nested cross-validation needs a supervised algorithm.");
  const outer = planExperimentSplits(ex, input, { ...config, protocol: config.outer });
  const ds = input.dataset;
  const ids = (rows: number[]) => rows.map((i) => ds.rowIds[i]!);
  const folds: NestedFold[] = [];
  let metric = config.search.metric ?? "auto";
  for (let f = 0; f < outer.length; f++) {
    if (ctx.isCancelled?.()) throw new CancelledError("Nested search cancelled.");
    ctx.onProgress?.({ stage: "outer", done: f, total: outer.length });
    const o = outer[f]!;
    const row: NestedFold = { repeat: o.repeat, fold: o.fold, nTrain: o.train.length, nTest: o.test.length, bestParams: null, innerScore: null, outerMetrics: {}, baselineMetrics: {}, error: null };
    try {
      const sub = await rebuild(ds, { rows: o.train });
      const inner = await runSearch(ex, { ...input, dataset: sub }, { ...config, search: { ...config.search, refitBest: false } }, ctx);
      metric = inner.metric;
      if (inner.bestIndex === null || !inner.bestParams) throw new Error("Every candidate failed in the inner search.");
      row.bestParams = inner.bestParams;
      row.innerScore = inner.trials[inner.bestIndex]!.score;
      const res = await runExperiment(ex, input, { algorithmId: config.algorithmId, params: { ...(config.params ?? {}), ...inner.bestParams }, ...(config.task ? { task: config.task } : {}), protocol: { kind: "predefined", splits: [{ train: ids(o.train), test: ids(o.test) }], seed: config.outer.seed ?? 0 } }, ctx);
      const mean = (m: Record<string, MetricSummary> | undefined) => Object.fromEntries(Object.entries(m ?? {}).map(([k, v]) => [k, v.mean]));
      row.outerMetrics = mean(res.summary.test);
      row.baselineMetrics = mean(res.baselineSummary.test);
    } catch (e) {
      if (e instanceof CancelledError) throw e;
      row.error = e instanceof Error ? e.message : String(e);
    }
    folds.push(row);
  }
  ctx.onProgress?.({ stage: "outer", done: outer.length, total: outer.length });
  const summarize = (pick: (r: NestedFold) => Record<string, number | null>) => {
    const names = new Set(folds.flatMap((r) => Object.keys(pick(r))));
    return Object.fromEntries(
      [...names].map((n) => {
        const v = folds.map((r) => pick(r)[n]).filter((x): x is number => typeof x === "number" && Number.isFinite(x));
        return [n, { mean: v.length ? apiMean(ex, v) : null, std: v.length >= 2 ? apiSampleStd(ex, v) : null, n: v.length }];
      }),
    );
  };
  const final = config.finalSearch ?? true ? await runSearch(ex, input, config, ctx) : null;
  return { algorithmId: spec.id, metric, folds, summary: summarize((r) => r.outerMetrics), baselineSummary: summarize((r) => r.baselineMetrics), final };
}
