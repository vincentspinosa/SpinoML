/**
 * Training-row diagnostics of the final model, kept for the model charts:
 * silhouette samples for clusterings (at most 5000 rows).
 */
import type { EngineExports } from "../engine/types";
import { freeAfter } from "../engine/memory";
import type { PredictOutput } from "../models/registry";
import { adjustedRandIndex, daviesBouldin, silhouette } from "../engine/metrics-unsup-api";
import { rocAucBinary } from "../engine/metrics-api";
import { silhouetteSamples } from "../engine/chart-stats-api";

export interface ModelDiagnostics {
  rowIds: string[];
  silhouette?: { labels: number[]; values: number[] };
}

const CLUSTERERS = new Set(["kmeans"]);
export const SILHOUETTE_MAX_ROWS = 5000;

/**
 * What can be measured without a target: how compact and separate the clusters are (the
 * silhouette compares every pair of rows, so only up to SILHOUETTE_MAX_ROWS), or the share of
 * rows flagged as outliers. Empty when it is undefined, as with a single cluster.
 */
export function withoutTargetMetrics(ex: EngineExports, task: "clustering" | "anomaly", X: number[], nFeatures: number, labels: number[]): Record<string, number> {
  if (!labels.length) return {};
  if (task === "anomaly") return { outlier_share: labels.filter((l) => l === -1).length / labels.length };
  const clusters = new Set(labels.filter((l) => l >= 0)).size;
  if (clusters < 2 || clusters >= labels.filter((l) => l >= 0).length) return {};
  const out: Record<string, number> = {};
  const add = (id: string, f: () => { value: number }) => {
    try {
      const { value } = freeAfter(ex, f);
      if (Number.isFinite(value)) out[id] = value;
    } catch {
      // Undefined on these rows: left out.
    }
  };
  if (labels.length <= SILHOUETTE_MAX_ROWS) add("silhouette", () => silhouette(ex, X, labels, nFeatures));
  add("davies_bouldin", () => daviesBouldin(ex, X, labels, nFeatures));
  return out;
}

/**
 * The known answer of the rows, compared with what the model found by itself: the adjusted Rand index of a
 * clustering, the ROC AUC of the outlier scores. Rows without an answer are left out.
 */
export function knownAnswerMetrics(ex: EngineExports, task: "clustering" | "anomaly", truth: readonly (string | null)[], o: PredictOutput): Record<string, number> {
  const rows = truth.flatMap((t, i) => (t === null ? [] : [i]));
  const values = [...new Set(rows.map((i) => truth[i]!))].sort();
  if (values.length < 2) return {};
  const code = new Map(values.map((v, i) => [v, i]));
  if (task === "clustering") return { ari: adjustedRandIndex(ex, rows.map((i) => code.get(truth[i]!)!), rows.map((i) => o.predictions[i]!)) };
  if (values.length !== 2 || !o.scores) return {};
  // The outliers: true (or 1), else the rarer of the two answers.
  const count = (v: string) => rows.filter((i) => truth[i] === v).length;
  const outlier = values.includes("true") ? "true" : values.includes("1") ? "1" : count(values[0]!) <= count(values[1]!) ? values[0]! : values[1]!;
  return { anomaly_roc_auc: rocAucBinary(ex, rows.map((i) => (truth[i] === outlier ? 1 : 0)), rows.map((i) => o.scores![i]!)) };
}

export function trainingDiagnostics(
  ex: EngineExports,
  algorithmId: string,
  X: number[],
  nFeatures: number,
  rowIds: string[],
  trainOutput: PredictOutput | null,
): ModelDiagnostics | null {
  if (CLUSTERERS.has(algorithmId) && trainOutput && rowIds.length <= SILHOUETTE_MAX_ROWS && nFeatures > 0) {
    const labels = trainOutput.predictions;
    const distinct = [...new Set(labels.filter((l) => l >= 0))].sort((a, b) => a - b);
    const code = new Map(distinct.map((l, i) => [l, i]));
    const local = labels.map((l) => (l >= 0 ? code.get(l)! : -1));
    if (distinct.length >= 2) return { rowIds, silhouette: { labels, values: silhouetteSamples(ex, X, local, nFeatures, distinct.length) } };
  }
  return null;
}
