/**
 * Hyperparameter search. Search spaces come from the algorithm's
 * parameter schema (any number / int / enum / bool / list parameter), not from a fixed list.
 * Every candidate runs through `runExperiment`, so the preprocessing script is refitted inside
 * each training fold. Grid = sklearn ParameterGrid order; random draws use the Wasm PRNG
 * ("search" stream). Nested cross-validation: an outer protocol around the whole search.
 */
import { freeAfterStep } from "../engine/memory";
import type { EngineExports } from "../engine/types";
import type { ParamSpec, ParamValues } from "../core/params";
import { serializeParams, validateParams } from "../core/params";
import { CancelledError } from "../core/progress";
import { seedPrng, selectStream } from "../engine/api";
import { sampleListIndex, sampleLogUniform, sampleUniform } from "../engine/search-sample-api";
import { fisherYatesIndices } from "../preprocessing/splits/prng-shuffle";
import "../models/specs";
import { getAlgorithm, type AlgorithmSpec } from "../models/registry";
import { runExperiment, type ExperimentConfig, type ExperimentContext, type ExperimentInput, type ExperimentResult, type MetricSummary } from "../evaluation/protocol";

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
  /** Metric of the evaluation summary to optimise; auto = r2 (regression), accuracy, or silhouette (clustering). */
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
      const res = await freeAfterStep(ex, () => runExperiment(ex, input, { ...config, params, protocol: { ...config.protocol, refit: false }, baselines: false, permutationImportance: null }, {
        ...(ctx.isCancelled ? { isCancelled: ctx.isCancelled } : {}),
        ...(ctx.onProgress ? { onProgress: (p) => ctx.onProgress!({ ...p, label: `candidate ${i + 1}/${candidates.length}${p.label ? `: ${p.label}` : ""}` }) } : {}),
      }));
      metric ||= res.task === "regression" ? "r2" : res.task === "clustering" ? "silhouette" : res.task === "anomaly" ? "anomaly_roc_auc" : "accuracy";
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
