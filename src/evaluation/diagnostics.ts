/**
 * Training-row diagnostics of the final model, kept for the model charts (engines plan 8.3):
 * OLS influence (leverage, studentized residuals, Cook's distance) for an unweighted linear
 * regression, and silhouette samples for clusterings (at most 5000 rows).
 */
import type { EngineExports } from "../engine/types";
import type { PredictOutput } from "../models/registry";
import { olsInfluence, silhouetteSamples, type OlsInfluence } from "../engine/chart-stats-api";

export interface ModelDiagnostics {
  rowIds: string[];
  influence?: OlsInfluence;
  silhouette?: { labels: number[]; values: number[] };
}

const CLUSTERERS = new Set(["kmeans", "dbscan", "agglomerative", "gaussian_mixture"]);
export const SILHOUETTE_MAX_ROWS = 5000;

export function trainingDiagnostics(
  ex: EngineExports,
  algorithmId: string,
  state: Record<string, unknown>,
  X: number[],
  nFeatures: number,
  y: number[] | null,
  rowIds: string[],
  weighted: boolean,
  trainOutput: PredictOutput | null,
): ModelDiagnostics | null {
  if (algorithmId === "linear_regression" && state.kind === "linear" && y && !weighted && nFeatures > 0) {
    return { rowIds, influence: olsInfluence(ex, X, y, nFeatures, state.fitIntercept !== false) };
  }
  if (CLUSTERERS.has(algorithmId) && trainOutput && rowIds.length <= SILHOUETTE_MAX_ROWS && nFeatures > 0) {
    const labels = trainOutput.predictions;
    const distinct = [...new Set(labels.filter((l) => l >= 0))].sort((a, b) => a - b);
    const code = new Map(distinct.map((l, i) => [l, i]));
    const local = labels.map((l) => (l >= 0 ? code.get(l)! : -1));
    if (distinct.length >= 2) return { rowIds, silhouette: { labels, values: silhouetteSamples(ex, X, local, nFeatures, distinct.length) } };
  }
  return null;
}
