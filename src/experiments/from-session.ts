/**
 * Build an immutable experiment draft from a leakage-safe Train session result.
 */

import type { CanonicalDataset } from "../dataset/types";
import type { SessionResult } from "../training/session";
import { FACTORY_SPLIT_SEED } from "../preprocessing/splits";
import { primaryMetricSettings } from "./cv-run";
import type { ExperimentSnapshot } from "./types";

export function draftFromSession(
  ds: CanonicalDataset,
  result: SessionResult,
  seed: bigint = FACTORY_SPLIT_SEED,
): Omit<ExperimentSnapshot, "id" | "createdOrder" | "createdAtIso"> {
  const evalIds =
    result.split.rowIdsByPartition["test"] ??
    result.split.partitions
      .find((p) => p.name === "test")
      ?.rowIndices.map((i) => ds.rowIds[i]!) ??
    [];

  const settings = primaryMetricSettings(result.metricKind);
  const primaryRow =
    result.testMetrics.find((m) => m.name === settings.primary) ??
    result.testMetrics[0];
  const primaryValue = primaryRow?.value ?? NaN;

  return {
    algorithmId: result.algorithmId,
    featureNames: [...result.featureNames],
    targetName: result.targetName,
    seed: String(seed),
    splitKind: result.split.kind,
    datasetFingerprint: ds.fingerprint,
    nTrain: result.nTrain,
    nEval: result.nTest,
    evalRowIds: [...evalIds],
    metricKind: result.metricKind,
    metricSettings: settings,
    labelMapping: null,
    positiveLabel: null,
    metrics: {
      primaryValue,
      rows: result.testMetrics.map((m) => ({ name: m.name, value: m.value })),
    },
    cvSummary: null,
    notes: "Snapshot from Train session (immutable)",
  };
}
