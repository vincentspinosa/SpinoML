/**
 * Hyperparameter search: the experiment is built as for `train`, then the "experiment.search" job runs
 * `runSearch` (grid or random over the searched settings; the best candidate refitted with the full protocol,
 * `refitBest`).
 */
import type { ExperimentResult } from "../../../src/evaluation/protocol";
import { SearchError, validateSearchSpace, type Dimension, type SearchConfig, type SearchOutcome, type SearchSpace } from "../../../src/search/experiment-search";
import type { AlgorithmSpec } from "../../../src/models/registry";
import { validateParams } from "../../../src/core/params";
import { listMetrics as registeredMetrics } from "../../../src/metrics/registry";
import { OptionError } from "../internal/errors";
import { unknownNames } from "../internal/options";
import { seedText, type PreparedTraining } from "./train";

/** The values to try for a setting: a list, or a range (random search). */
export interface SearchRange {
  kind: "list" | "uniform" | "log_uniform" | "int_uniform";
  low?: number;
  high?: number;
  values?: unknown[];
}

export interface SearchOptions {
  /** "grid" (default) or "random". */
  strategy?: "grid" | "random";
  /** Candidates of a random search (default 10). */
  iterations?: number;
  /** The metric to optimise (default "auto": the task's main metric). */
  metric?: string;
  /**
   * The searched settings: a list of values, a range `{ kind: "uniform" | "log_uniform"
   * | "int_uniform", low, high }`, `{ kind: "list", values }`, or a training configuration's entry
   * `{ on, dim }` (searched when `on`).
   */
  spaces: Record<string, unknown>;
}

export const SEARCH_KEYS = ["strategy", "iterations", "metric", "spaces"] as const;

function dimensionOf(v: unknown, where: string, k: string): Dimension | null {
  if (Array.isArray(v)) return { kind: "list", values: [...v] };
  if (!v || typeof v !== "object") throw new OptionError(`${where}: "spaces.${k}" is a list of values or a range { kind, low, high }.`, { option: `spaces.${k}` });
  const o = v as Record<string, unknown>;
  if ("dim" in o || "on" in o) {
    if (typeof o.on !== "boolean") throw new OptionError(`${where}: "spaces.${k}.on" is true or false.`, { option: `spaces.${k}` });
    return o.on ? dimensionOf(o.dim, where, k) : null;
  }
  if (o.kind === "list") {
    if (!Array.isArray(o.values)) throw new OptionError(`${where}: "spaces.${k}.values" is a list.`, { option: `spaces.${k}` });
    return { kind: "list", values: [...o.values] };
  }
  if (o.kind === "uniform" || o.kind === "log_uniform" || o.kind === "int_uniform") {
    if (typeof o.low !== "number" || typeof o.high !== "number") throw new OptionError(`${where}: "spaces.${k}" needs numbers "low" and "high".`, { option: `spaces.${k}` });
    return { kind: o.kind, low: o.low, high: o.high };
  }
  throw new OptionError(`${where}: "spaces.${k}.kind" is "list", "uniform", "log_uniform" or "int_uniform".`, { option: `spaces.${k}` });
}

/** The search settings and space, checked before anything runs. */
export function searchConfigOf(spec: AlgorithmSpec, p: PreparedTraining, o: Record<string, unknown>, where: string): SearchConfig {
  const strategy = o.strategy ?? "grid";
  if (strategy !== "grid" && strategy !== "random") throw new OptionError(`${where}: "strategy" is "grid" or "random".`, { option: "strategy" });
  const iterations = o.iterations ?? 10;
  if (typeof iterations !== "number" || !Number.isInteger(iterations) || iterations < 1) throw new OptionError(`${where}: "iterations" is a whole number ≥ 1.`, { option: "iterations" });
  const metric = o.metric ?? "auto";
  if (typeof metric !== "string") throw new OptionError(`${where}: "metric" is a metric id or "auto".`, { option: "metric" });
  const metrics = registeredMetrics().map((m) => m.id);
  if (metric !== "auto" && !metrics.includes(metric)) throw new OptionError(`${where}: unknown metric ${unknownNames([metric], metrics)}. listMetrics() gives them.`, { option: "metric" });
  if (metric === "auto" && spec.family === "anomaly" && !p.input.truthId) throw new OptionError(`${where}: without the known strange rows, there is no score to compare the settings with: give the column that says which rows are strange as the target.`, { option: "metric" });
  if (!o.spaces || typeof o.spaces !== "object" || Array.isArray(o.spaces)) throw new OptionError(`${where}: "spaces" gives the settings to search, e.g. { alpha: [0.1, 1, 10] }.`, { option: "spaces" });
  const space: SearchSpace = {};
  const known = spec.params.map((s) => s.name);
  for (const [k, v] of Object.entries(o.spaces as Record<string, unknown>)) {
    if (!known.includes(k)) throw new OptionError(`${where}: ${spec.label} has no parameter ${unknownNames([k], known)}.`, { option: `spaces.${k}` });
    const d = dimensionOf(v, where, k);
    if (!d) continue;
    // Each value is checked now, not after the other candidates were trained.
    const { dependsOn: _d, ...free } = spec.params.find((s) => s.name === k)!;
    for (const x of d.kind === "list" ? d.values : [d.low, d.high]) {
      const wrong = validateParams([free], { [k]: x } as never);
      if (wrong.length) throw new OptionError(`${where}: "spaces.${k}": ${wrong.join(" ")}`, { option: `spaces.${k}` });
    }
    space[k] = d;
  }
  try {
    validateSearchSpace(spec, space);
  } catch (err) {
    if (err instanceof SearchError) throw new OptionError(`${where}: ${err.message}`, { option: "spaces" });
    throw err;
  }
  return { ...p.config, search: { strategy, space, nIter: iterations, seed: seedText(p.seed, where), ...(metric !== "auto" ? { metric } : {}), refitBest: true } };
}

export interface SearchTrialView {
  index: number;
  /** The candidate's searched settings. */
  params: Record<string, unknown>;
  score: number | null;
  std: number | null;
  error: string | null;
  ms: number;
}

/** What a search found; `useBest()` is the Model with the best settings. */
export interface SearchResultView {
  algorithmId: string;
  strategy: "grid" | "random";
  metric: string;
  higherIsBetter: boolean;
  evalSet: string;
  trials: SearchTrialView[];
  bestIndex: number | null;
  tiedBest: number[];
  bestParams: Record<string, unknown> | null;
  bestScore: number | null;
}

export function searchView(o: SearchOutcome, evalLabel: Record<string, string>): SearchResultView {
  const plain = (p: Record<string, unknown>) => JSON.parse(JSON.stringify(p, (_k, x) => (typeof x === "bigint" ? x.toString() : x))) as Record<string, unknown>;
  return {
    algorithmId: o.algorithmId,
    strategy: o.strategy,
    metric: o.metric,
    higherIsBetter: o.higherIsBetter,
    evalSet: evalLabel[o.evalSet] ?? o.evalSet,
    trials: o.trials.map((t) => ({ index: t.index, params: plain(t.params), score: t.score, std: t.std, error: t.error, ms: t.ms })),
    bestIndex: o.bestIndex,
    tiedBest: [...o.tiedBest],
    bestParams: o.bestParams ? plain(o.bestParams) : null,
    bestScore: o.bestIndex !== null ? (o.trials[o.bestIndex]?.score ?? null) : null,
  };
}

export type { ExperimentResult };
