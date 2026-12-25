/**
 * In-memory experiment store. Snapshots are frozen; mutations are refused.
 */

import type { ExperimentSnapshot } from "./types";

export interface ExperimentStore {
  /** Creation counter for MET-12 order. */
  nextOrder: number;
  snapshots: ExperimentSnapshot[];
}

export function createExperimentStore(): ExperimentStore {
  return { nextOrder: 1, snapshots: [] };
}

export function addSnapshot(
  store: ExperimentStore,
  draft: Omit<ExperimentSnapshot, "id" | "createdOrder" | "createdAtIso"> & {
    id?: string;
  },
): ExperimentSnapshot {
  const createdOrder = store.nextOrder++;
  const snap: ExperimentSnapshot = Object.freeze({
    id: draft.id ?? `exp_${String(createdOrder).padStart(4, "0")}`,
    createdOrder,
    createdAtIso: new Date().toISOString(),
    algorithmId: draft.algorithmId,
    featureNames: Object.freeze([...draft.featureNames]),
    targetName: draft.targetName,
    seed: draft.seed,
    splitKind: draft.splitKind,
    datasetFingerprint: draft.datasetFingerprint,
    nTrain: draft.nTrain,
    nEval: draft.nEval,
    evalRowIds: Object.freeze([...draft.evalRowIds]),
    metricKind: draft.metricKind,
    metricSettings: Object.freeze({ ...draft.metricSettings }),
    labelMapping:
      draft.labelMapping == null
        ? null
        : Object.freeze([...draft.labelMapping]),
    positiveLabel: draft.positiveLabel,
    metrics: Object.freeze({
      primaryValue: draft.metrics.primaryValue,
      rows: Object.freeze(draft.metrics.rows.map((r) => ({ ...r }))),
    }),
    cvSummary: draft.cvSummary
      ? Object.freeze({
          ...draft.cvSummary,
          foldScores: Object.freeze(
            draft.cvSummary.foldScores.map((f) => ({ ...f })),
          ),
          successfulValues: Object.freeze([...draft.cvSummary.successfulValues]),
          failedFolds: Object.freeze(
            draft.cvSummary.failedFolds.map((f) => ({ ...f })),
          ),
        })
      : null,
    notes: draft.notes,
  });
  store.snapshots = [...store.snapshots, snap];
  return snap;
}

/** Experiments are immutable — delete is allowed; in-place edit is not. */
export function removeSnapshot(store: ExperimentStore, id: string): boolean {
  const before = store.snapshots.length;
  store.snapshots = store.snapshots.filter((s) => s.id !== id);
  return store.snapshots.length < before;
}

export function getSnapshot(
  store: ExperimentStore,
  id: string,
): ExperimentSnapshot | undefined {
  return store.snapshots.find((s) => s.id === id);
}
