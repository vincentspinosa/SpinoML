/** "Metrics (train vs test)" from an evaluation run (a training, or predictions read as a run). */
import type { CanonicalDataset } from "../dataset/types";
import type { ExperimentResult } from "../evaluation/protocol";
import { getMetric } from "../metrics/registry";
import "../metrics/specs";
import { getAlgorithm, hasAlgorithm, isClassificationTask } from "../models/registry";
import type { MetricBarsChart } from "./types";

const labelOf = (run: ExperimentResult) => (hasAlgorithm(run.algorithmId) ? getAlgorithm(run.algorithmId).label : run.algorithmId);

/** The run's summary metrics (the mean over the splits), on the training rows and on each evaluated set. */
export function computeMetricBars(ds: CanonicalDataset, run: ExperimentResult): MetricBarsChart {
  if (run.task !== "regression" && !isClassificationTask(run.task)) throw new Error("Metric bars need a regression or classification model.");
  const sets = ["train", ...Object.keys(run.summary).filter((s) => s !== "train")].filter((s) => run.summary[s]);
  const metrics: MetricBarsChart["metrics"] = sets.flatMap((series) =>
    Object.entries(run.summary[series]!).flatMap(([id, m]) =>
      m.mean !== null && Number.isFinite(m.mean) ? [{ name: getMetric(id).label, value: m.mean, direction: getMetric(id).direction === "lower" ? ("lower_better" as const) : ("higher_better" as const), series }] : [],
    ),
  );
  if (!metrics.length) throw new Error("This training has no metric to draw.");
  return {
    kind: "metric_bars",
    datasetId: ds.id,
    datasetVersion: ds.version,
    datasetFingerprint: ds.fingerprint,
    columnNames: [...run.featureNames, ...(run.targetName ? [run.targetName] : [])],
    metrics,
    nSplits: Math.max(1, run.splits.length),
    modelLabel: labelOf(run),
  };
}
