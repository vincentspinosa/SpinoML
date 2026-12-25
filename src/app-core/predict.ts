/**
 * Predict core (UI plan U9, MVP M4.1–M4.4), shared by the website, the worker and the Node.js SDK:
 * whether a model can read rows, whether its preprocessing is replayed on them (once, never on rows
 * already preprocessed), every model on the same rows, and the files of a prediction run. Pure: no UI.
 */
import { predictNewData, type NewDataPrediction } from "../predictions/predict";
import type { SpinomlModelFile } from "../models/bundle";
import type { CanonicalDataset } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { checkPredictSchema } from "../predictions/schema";
import { checkInputSchema, type FittedPipeline } from "../pipeline/fitted";
import { decidePrep, type PrepDecision, type VersionPrep } from "../pipeline/lineage";
import { asRun, type PredictionPair } from "../predictions/compare-new-data";
import { ARTIFACT_FORMAT_VERSION, type ModelOutputsFile, type PredictionRunFile } from "../registry/formats";

export function isBinary(file: SpinomlModelFile): boolean {
  return file.details?.task === "binary";
}

/** The model file's fitted preprocessing (null: none, the model reads its features as they are). */
export function preprocessingOfFile(file: SpinomlModelFile): FittedPipeline | null {
  return (file.details?.fittedPipeline as unknown as FittedPipeline | null | undefined) ?? null;
}

/** Replay the model's preprocessing on these rows? (the dataset version's lineage, then its columns). */
export function prepDecisionFor(fitted: FittedPipeline, dataset: CanonicalDataset, prep: VersionPrep | undefined): PrepDecision {
  return decidePrep(fitted, { prep, columns: dataset.columns.map((c) => c.meta.name) });
}

/** The model file to run: without its preprocessing when the rows are already preprocessed. */
export function fileToRun(file: SpinomlModelFile, mode: "apply" | "skip" | null): SpinomlModelFile {
  if (mode !== "skip" || !file.details?.fittedPipeline) return file;
  return { ...file, details: { ...file.details, fittedPipeline: null } };
}

/** Can this model read these rows? (with its preprocessing replayed: its input columns; otherwise the model's features). */
export function schemaCheck(file: SpinomlModelFile, ds: CanonicalDataset, mode: "apply" | "skip" | null = "apply"): { ok: boolean; errors: string[]; warnings: string[]; targetPresent: boolean } {
  const target = file.targetName;
  const targetPresent = !!target && ds.columns.some((c) => c.meta.name === target);
  const fp = file.details?.fittedPipeline as unknown as FittedPipeline | null | undefined;
  if (fp && mode === null) {
    return { ok: false, errors: ["Say whether these rows are as imported or already preprocessed."], warnings: [], targetPresent };
  }
  if (fp && mode === "apply") {
    const r = checkInputSchema(fp, ds);
    return { ok: r.errors.length === 0, errors: r.errors, warnings: r.warnings, targetPresent };
  }
  const r = checkPredictSchema(ds, file.featureNames);
  return r.ok ? { ok: true, errors: [], warnings: [], targetPresent } : { ok: false, errors: [r.reason], warnings: [], targetPresent };
}

// ── Every model on the same rows ─────────────────────────────────────────

/** Every model on the same rows, one after the other (also the worker job's body). */
export async function runModels(
  ex: EngineExports,
  p: { dataset: CanonicalDataset; models: Array<{ file: SpinomlModelFile; label: string; threshold?: number }>; /** Score only these rows (the SDK's row selection). */ metricRowIds?: readonly string[] },
  progress?: (done: number, label: string) => void,
): Promise<Array<{ result: NewDataPrediction | null; error: string | null }>> {
  const out: Array<{ result: NewDataPrediction | null; error: string | null }> = [];
  for (let i = 0; i < p.models.length; i++) {
    const m = p.models[i]!;
    progress?.(i, m.label);
    try {
      out.push({ result: await predictNewData(ex, m.file, p.dataset, { ...(m.threshold !== undefined ? { threshold: m.threshold } : {}), ...(p.metricRowIds ? { metricRowIds: p.metricRowIds } : {}) }), error: null });
    } catch (err) {
      out.push({ result: null, error: (err as Error).message });
    }
  }
  progress?.(p.models.length, "");
  return out;
}


// ── Files ────────────────────────────────────────────────────────────────

function q(s: string): string {
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function newPredictionsCsv(r: NewDataPrediction): string {
  const k = r.classLabels?.length ?? 0;
  const head = ["row_id", "prediction", ...(r.proba && k ? r.classLabels!.map((l) => `proba_${l}`) : []), ...(r.scores ? ["score"] : []), ...(r.extrapolation ? ["extrapolation", "out_of_range", "mahalanobis_percentile"] : [])];
  const lines = [head.map(q).join(",")];
  r.rowIds.forEach((id, i) => {
    const row = [id, String(r.predictions[i])];
    if (r.proba && k) for (let c = 0; c < k; c++) row.push(String(r.proba[i * k + c]));
    if (r.scores) row.push(String(r.scores[i]));
    if (r.extrapolation) row.push(r.extrapolation.flagged[i] ? "yes" : "no", r.extrapolation.outOfRange[i]!.join(" "), String(r.extrapolation.mahalanobisPercentile[i]));
    lines.push(row.map(q).join(","));
  });
  return lines.join("\n") + "\n";
}

/**
 * One model's outputs on the predicted rows, in the format Visualize Data reads (predictions,
 * probabilities, true values where the data has them).
 */
export function predictionOutputs(file: SpinomlModelFile, r: NewDataPrediction, data: CanonicalDataset): ModelOutputsFile {
  const run = asRun({ label: "", file, result: r }, data);
  const e = run.splits[0]!.evals[0]!;
  const labels = run.labels;
  const idx = (v: unknown) => (labels ? labels.indexOf(String(v)) : Number(v));
  // Every predicted row (the target may be missing): predictions for all, true values where known.
  return {
    format: "spinoml-model-outputs",
    formatVersion: ARTIFACT_FORMAT_VERSION,
    algorithmId: file.manifest.algorithmId,
    task: run.task,
    targetName: file.targetName,
    labels,
    labelType: file.details?.labelType ?? null,
    datasetFingerprint: data.fingerprint,
    sets: [
      { name: "prediction", rowIds: r.rowIds, yTrue: [], predictions: r.predictions.map(idx), ...(r.proba ? { proba: r.proba } : {}) },
      ...(e.rowIds.length ? [{ name: "prediction (rows with a known target)", rowIds: e.rowIds, yTrue: e.yTrue, predictions: e.predictions, ...(e.proba ? { proba: e.proba } : {}) }] : []),
    ],
  };
}

const plainPairs = (pairs: PredictionPair[]) => JSON.parse(JSON.stringify(pairs)) as unknown;

/** The prediction run file (`spinoml-prediction-run`): the models used, their outputs, metrics and the comparison. */
export function predictionRunFileCore(d: { name: string; dataset: CanonicalDataset }, done: Array<{ label: string; file: SpinomlModelFile; result: NewDataPrediction }>, pairs: PredictionPair[], createdAt: string = new Date().toISOString()): PredictionRunFile {
  return {
    format: "spinoml-prediction-run",
    formatVersion: ARTIFACT_FORMAT_VERSION,
    createdAt,
    dataset: { name: d.name, fingerprint: d.dataset.fingerprint },
    models: done.map((x) => ({ format: "spinoml-model" as const, ...x.file, kind: "spinoml-model" as const })),
    outputs: done.map((x) => ({ model: x.label, output: predictionOutputs(x.file, x.result, d.dataset) })),
    metrics: done.map((x) => ({ model: x.label, metrics: x.result.metrics ? (JSON.parse(JSON.stringify(x.result.metrics)) as never) : null })),
    comparison: plainPairs(pairs),
  };
}
