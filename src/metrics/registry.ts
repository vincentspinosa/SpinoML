/**
 * Metric registry (engines plan 7.1): one spec per metric with its tasks, the outputs it needs,
 * its direction, documentation and confidence-interval method. The report builder
 * (evaluate.ts) picks every metric whose task and requirements match what a run produced.
 */
import type { EngineExports } from "../engine/types";
import type { ParamSpec, ParamValues } from "../core/params";
import { resolveParams } from "../core/params";

export type MetricTask = "regression" | "binary" | "multiclass" | "clustering" | "anomaly";

/** What a metric needs from a run. */
export type Requirement = "yTrue" | "yPred" | "proba" | "scores" | "probaOrScores" | "X" | "interval" | "nModelFeatures";

export interface MetricInput {
  task: MetricTask;
  /** Regression values; class ids 0..k−1; reference cluster labels; anomaly truth (1 = outlier, 0 = inlier). */
  yTrue?: number[];
  /** Predictions; class ids; cluster labels (−1 = noise); anomaly labels (1 inlier, −1 outlier). */
  yPred?: number[];
  /** n × k class probabilities. */
  proba?: number[];
  /** Number of classes (classification). */
  k?: number;
  /** Binary: score of class 1 (decision function). Anomaly: higher = more abnormal. */
  scores?: number[];
  /** Features (clustering internal metrics), row-major n × nFeatures. */
  X?: number[];
  nFeatures?: number;
  /** Prediction interval bounds (regression). */
  lower?: number[];
  upper?: number[];
  /** Model features, for the adjusted R². */
  nModelFeatures?: number;
}

export interface MetricSpec {
  id: string;
  label: string;
  doc: { formula: string; reference: string; range: string; note?: string };
  tasks: readonly MetricTask[];
  requires: readonly Requirement[];
  direction: "higher" | "lower" | "none";
  params?: ParamSpec[];
  /** bootstrap: percentile bootstrap over rows; wilson: Wilson interval of a proportion; none. */
  ci: "bootstrap" | "wilson" | "none";
  /** Included in the per-split summaries of the evaluation protocol. */
  summary?: boolean;
  /** Throws MetricUndefinedError (or returns NaN) when undefined on this input. */
  compute(ex: EngineExports, input: MetricInput, params: ParamValues): number;
  /** Wilson CI: successes and trials. */
  proportion?(ex: EngineExports, input: MetricInput, params: ParamValues): { k: number; n: number };
}

const registry = new Map<string, MetricSpec>();

export function registerMetric(spec: MetricSpec): void {
  if (registry.has(spec.id)) throw new Error(`Metric already registered: ${spec.id}`);
  registry.set(spec.id, spec);
}

export function getMetric(id: string): MetricSpec {
  const m = registry.get(id);
  if (!m) throw new Error(`Unknown metric "${id}".`);
  return m;
}

export function listMetrics(): MetricSpec[] {
  return [...registry.values()];
}

export function resolveMetricParams(spec: MetricSpec, values: ParamValues = {}): ParamValues {
  return resolveParams(spec.params ?? [], values);
}

/** Requirements an input satisfies. */
export function availableOutputs(input: MetricInput): Set<Requirement> {
  const s = new Set<Requirement>();
  const n = input.yPred?.length ?? input.yTrue?.length ?? 0;
  if (input.yTrue?.length) s.add("yTrue");
  if (input.yPred?.length) s.add("yPred");
  if (input.proba && input.k && input.proba.length === n * input.k) s.add("proba");
  if (input.scores?.length === n && n > 0) s.add("scores");
  if (s.has("proba") || s.has("scores")) s.add("probaOrScores");
  if (input.X && input.nFeatures && input.X.length === n * input.nFeatures) s.add("X");
  if (input.lower?.length === n && input.upper?.length === n && n > 0) s.add("interval");
  if (input.nModelFeatures !== undefined) s.add("nModelFeatures");
  return s;
}

/** Metrics applicable to this input: task matches and every requirement is available. */
export function metricsFor(input: MetricInput): MetricSpec[] {
  const have = availableOutputs(input);
  return listMetrics().filter((m) => m.tasks.includes(input.task) && m.requires.every((r) => have.has(r)));
}
