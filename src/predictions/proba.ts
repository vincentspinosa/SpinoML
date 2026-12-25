/**
 * Probability outputs from saved algorithm state (F-46), through the
 * algorithm registry. Returns null when the model exposes no probabilities;
 * never fabricates them from hard labels.
 */
import type { EngineExports } from "../engine/types";
import { algorithmSpecForState } from "../training/adapters";

export interface ProbaResult {
  /** Row-major n × nClasses. */
  proba: number[];
  nClasses: number;
  /** Class labels in column order (original label values). */
  labels: number[];
}

export function predictProbaFromSavedState(exports: EngineExports, algorithmId: string, state: Record<string, unknown>, X: number[]): ProbaResult | null {
  const spec = algorithmSpecForState(algorithmId, state);
  if (!spec.supports.proba || !spec.supports.predictsNewData) return null;
  const out = spec.predict(exports, state as never, X);
  if (!out.proba || !out.width) return null;
  const width = out.width;
  const ids = out.classes ?? (Array.isArray(state.classes) ? (state.classes as number[]).slice(0, width) : Array.from({ length: width }, (_, i) => i));
  const map = state.labels as number[] | undefined;
  return { proba: out.proba, nClasses: width, labels: map ? ids.map((i) => map[i] ?? i) : ids };
}
