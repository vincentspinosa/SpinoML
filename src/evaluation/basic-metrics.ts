/**
 * Per-split metric summaries of the evaluation protocol: the registry metrics marked `summary`
 * (src/metrics), without intervals. Intervals and tables come from evaluateMetrics.
 */
import type { EngineExports } from "../engine/types";
import { evaluateMetrics } from "../metrics/evaluate";
import { listMetrics, type MetricInput } from "../metrics/registry";

export type MetricValues = Record<string, number | null>;

function summaryOf(ex: EngineExports, input: MetricInput): MetricValues {
  const ids = listMetrics().filter((m) => m.summary && m.tasks.includes(input.task)).map((m) => m.id);
  const r = evaluateMetrics(ex, input, { ids, ci: false, details: false });
  return Object.fromEntries(r.metrics.map((m) => [m.id, m.value]));
}

export function regressionMetrics(ex: EngineExports, y: number[], p: number[]): MetricValues {
  if (!y.length) return {};
  return summaryOf(ex, { task: "regression", yTrue: y, yPred: p });
}

/**
 * y, pred: class ids 0..k−1 (global). proba: n × k in the same order, when the model gives
 * probabilities; decision: binary scores for class 1.
 */
export function classificationMetrics(ex: EngineExports, y: number[], pred: number[], k: number, proba?: number[], decision?: number[]): MetricValues {
  if (!y.length) return {};
  const input: MetricInput = { task: k === 2 ? "binary" : "multiclass", yTrue: y, yPred: pred, k };
  if (proba && proba.length === y.length * k) input.proba = proba;
  if (k === 2 && decision && decision.length === y.length) input.scores = decision;
  return summaryOf(ex, input);
}
