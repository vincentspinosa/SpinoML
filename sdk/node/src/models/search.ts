/**
 * Hyperparameter search (SDK Implementation §12, Step 8 F): Train a Model › Hyperparameter search.
 * The experiment is built as for `train`, then the website's "experiment.search" job runs
 * `runSearch` (grid or random over the searched settings; the best candidate refitted with the
 * full protocol, `refitBest`).
 */
import type { ExperimentResult } from "../../../../src/evaluation/protocol";
import { SearchError, validateSearchSpace, type Dimension, type SearchConfig, type SearchOutcome, type SearchSpace } from "../../../../src/search/experiment-search";
import type { AlgorithmSpec } from "../../../../src/models/registry";
import { OptionError } from "../internal/errors";
import { closest } from "../internal/options";
import type { NameMap } from "../internal/names";
import { toSdkKeys } from "../internal/names";
import { seedText, type PreparedTraining } from "./train";

export interface SearchOptions {
  /** "grid" (default) or "random". */
  strategy?: "grid" | "random";
  /** Candidates of a random search (default 10). */
  iterations?: number;
  /** The metric to optimise (default "auto": the task's main metric). */
  metric?: string;
  /**
   * The searched settings (SDK names): a list of values, a range `{ kind: "uniform" | "log_uniform"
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

/** The search settings and space (engine names), checked as Train's search estimate checks them. */
export function searchConfigOf(spec: AlgorithmSpec, names: NameMap, p: PreparedTraining, o: Record<string, unknown>, where: string): SearchConfig {
  const strategy = o.strategy ?? "grid";
  if (strategy !== "grid" && strategy !== "random") throw new OptionError(`${where}: "strategy" is "grid" or "random".`, { option: "strategy" });
  const iterations = o.iterations ?? 10;
  if (typeof iterations !== "number" || !Number.isInteger(iterations) || iterations < 1) throw new OptionError(`${where}: "iterations" is a whole number ≥ 1.`, { option: "iterations" });
  const metric = o.metric ?? "auto";
  if (typeof metric !== "string") throw new OptionError(`${where}: "metric" is a metric id or "auto".`, { option: "metric" });
  if (!o.spaces || typeof o.spaces !== "object" || Array.isArray(o.spaces)) throw new OptionError(`${where}: "spaces" gives the settings to search, e.g. { alpha: [0.1, 1, 10] }.`, { option: "spaces" });
  const space: SearchSpace = {};
  const known = spec.params.map((s) => names.toSdk[s.name] ?? s.name);
  for (const [k, v] of Object.entries(o.spaces as Record<string, unknown>)) {
    const engine = names.toEngine[k];
    if (!engine) {
      const c = closest(k, known);
      throw new OptionError(`${where}: ${spec.label} has no parameter "${k}"${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}.`, { option: `spaces.${k}` });
    }
    const d = dimensionOf(v, where, k);
    if (d) space[engine] = d;
  }
  try {
    validateSearchSpace(spec, space);
  } catch (err) {
    if (err instanceof SearchError) {
      const msg = err.message.replace(/"([A-Za-z0-9]+)"/g, (all, n: string) => (names.toSdk[n] ? `"${names.toSdk[n]}"` : all));
      throw new OptionError(`${where}: ${msg}`, { option: "spaces" });
    }
    throw err;
  }
  return { ...p.config, search: { strategy, space, nIter: iterations, seed: seedText(p.seed, where), ...(metric !== "auto" ? { metric } : {}), refitBest: true } };
}

export interface SearchTrialView {
  index: number;
  /** The candidate's searched settings (SDK names). */
  params: Record<string, unknown>;
  score: number | null;
  std: number | null;
  error: string | null;
  ms: number;
}

/** What a search found; `useBest()` is the Model with the best settings. */
export interface SearchResultView {
  algorithm_id: string;
  strategy: "grid" | "random";
  metric: string;
  higher_is_better: boolean;
  eval_set: string;
  trials: SearchTrialView[];
  best_index: number | null;
  tied_best: number[];
  best_params: Record<string, unknown> | null;
  best_score: number | null;
}

export function searchView(o: SearchOutcome, names: NameMap, evalLabel: Record<string, string>): SearchResultView {
  const sdk = (p: Record<string, unknown>) => toSdkKeys(JSON.parse(JSON.stringify(p, (_k, x) => (typeof x === "bigint" ? x.toString() : x))) as Record<string, unknown>, names);
  return {
    algorithm_id: o.algorithmId,
    strategy: o.strategy,
    metric: o.metric,
    higher_is_better: o.higherIsBetter,
    eval_set: evalLabel[o.evalSet] ?? o.evalSet,
    trials: o.trials.map((t) => ({ index: t.index, params: sdk(t.params), score: t.score, std: t.std, error: t.error, ms: t.ms })),
    best_index: o.bestIndex,
    tied_best: [...o.tiedBest],
    best_params: o.bestParams ? sdk(o.bestParams) : null,
    best_score: o.bestIndex !== null ? (o.trials[o.bestIndex]?.score ?? null) : null,
  };
}

export type { ExperimentResult };
