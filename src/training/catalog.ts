/**
 * Train/Use catalogue, derived from the algorithm registry (engines plan 6.1).
 * Kept as a view for the current pages; the registry is the source of truth.
 */
import "../models/specs";
import { listAlgorithms, type TaskFamily } from "../models/registry";

export type { TaskFamily };

export interface CatalogEntry {
  algorithmId: string;
  taskFamily: TaskFamily;
  /** Short label for the UI. */
  notes: string;
  /** Needs a target column for fit. */
  needsTarget: boolean;
}

const FAMILY_ORDER: TaskFamily[] = ["regression", "classification", "clustering", "anomaly", "decomposition"];

/** Every registered algorithm (baselines excluded), grouped by family. */
export const TRAIN_CATALOG: CatalogEntry[] = FAMILY_ORDER.flatMap((f) =>
  listAlgorithms()
    .filter((s) => s.family === f)
    .map((s) => ({ algorithmId: s.id, taskFamily: s.family, notes: s.label, needsTarget: s.needsTarget })),
);

export function catalogEntry(algorithmId: string): CatalogEntry {
  const e = TRAIN_CATALOG.find((c) => c.algorithmId === algorithmId);
  if (!e) throw new Error(`Unknown Train/Use algorithm: ${algorithmId}`);
  return e;
}
