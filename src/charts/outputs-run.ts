/**
 * Model outputs as a read-only run: an outputs file (from a file) is
 * wrapped as an `ExperimentResult` with one split holding its evaluated sets, so every chart that
 * reads predictions works unchanged. With the model file too, the fitted state and its
 * introspection (coefficients, importances, loss curve…) are restored.
 */
import type { EngineExports } from "../engine/types";
import type { ExperimentResult } from "../evaluation/protocol";
import type { ModelOutputsFile } from "../registry/formats";
import type { SpinomlModelFile } from "../models/bundle";
import { getAlgorithm } from "../models/registry";

/** Charts that read the fitted model (they need the training's model file, not only its outputs). */
export const NEEDS_FITTED_MODEL = new Set(["coefficients", "importances", "loss_curve", "anomaly_scores"]);
/** Charts that read diagnostics computed during the training only (not stored in files). */
export const NEEDS_TRAINING = new Set(["silhouette", "metric_bars"]);

const TASKS = new Set(["regression", "binary", "multiclass", "clustering", "anomaly"]);

export function outputsAsRun(o: ModelOutputsFile, model: SpinomlModelFile | null, ex: EngineExports | null): ExperimentResult {
  const task = (TASKS.has(o.task) ? o.task : o.labels ? (o.labels.length > 2 ? "multiclass" : "binary") : "regression") as ExperimentResult["task"];
  const state = model?.algorithmState.state ?? {};
  let introspection: Record<string, unknown> | null = null;
  if (model && ex) {
    try {
      const spec = getAlgorithm(model.algorithmState.algorithmId);
      introspection = spec.introspect ? spec.introspect(ex, state as never, model.featureNames) : null;
    } catch {
      introspection = null;
    }
  }
  const sets = o.sets.filter((s) => s.yTrue.length || s.predictions.length);
  return {
    algorithmId: o.algorithmId,
    algorithmVersion: 0,
    params: {},
    task,
    protocol: { kind: "holdout", seed: "0" } as unknown as ExperimentResult["protocol"],
    featureNames: model?.featureNames ?? [],
    targetName: o.targetName,
    labels: o.labels,
    labelType: (o.labelType as ExperimentResult["labelType"]) ?? null,
    splits: [
      {
        repeat: 0,
        fold: 0,
        nTrain: 0,
        trainMetrics: {},
        evals: sets.map((s) => ({ name: s.name, rowIds: s.rowIds, yTrue: s.yTrue, predictions: s.predictions, ...(s.proba ? { proba: s.proba } : {}), ...(s.decision ? { decision: s.decision } : {}), metrics: {}, baselineMetrics: {} })),
        converged: null,
        nIter: null,
        warnings: [],
        fitMs: 0,
      },
    ],
    oof: null,
    summary: {},
    baselineSummary: {},
    final: { state, introspection, fittedPipeline: null, converged: null, nTrainRows: 0, trainOutput: null, trainingProfile: null, diagnostics: null },
    datasetFingerprint: o.datasetFingerprint,
    warnings: [],
    checks: [],
  } as unknown as ExperimentResult;
}
