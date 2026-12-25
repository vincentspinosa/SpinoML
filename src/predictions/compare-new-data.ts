/**
 * Compare several models on the same new rows (MVP plan M4, D9): the comparison of the engines
 * plan 7.2 (`compareRuns`, with its MET-13 guard) on the rows of a prediction run. Each model's
 * predictions are a single evaluation set, so the row-level tests apply: McNemar and DeLong for
 * classification; for regression, the paired t-test and Wilcoxon on the per-row absolute errors.
 */
import type { EngineExports } from "../engine/types";
import type { CanonicalDataset } from "../dataset/types";
import type { ExperimentResult } from "../evaluation/protocol";
import type { SpinomlModelFile } from "../models/bundle";
import { compareRuns, type ModelComparison } from "../experiments/compare-models";
import { pairedT, wilcoxon, type TestResult } from "../engine/compare-api";
import { MetricUndefinedError } from "../engine/metrics-api";
import type { NewDataPrediction } from "./predict";

export interface PredictionPair {
  a: string;
  b: string;
  comparison: ModelComparison;
  /** Regression: tests on the per-row absolute errors |e_a| − |e_b| (negative mean: A closer). */
  errorTests: { rows: number; pairedT: (TestResult & { df: number; meanDifference: number }) | null; wilcoxon: (TestResult & { exact: boolean }) | null } | null;
}

export interface ComparedModel {
  label: string;
  file: SpinomlModelFile;
  result: NewDataPrediction;
}

const isClass = (task: string) => task === "binary" || task === "multiclass" || task === "classification";

/** The prediction of one model as a one-split run (what `compareRuns` reads). */
export function asRun(m: ComparedModel, data: CanonicalDataset): ExperimentResult {
  const det = m.file.details;
  const task = det?.task ?? m.result.metrics?.task ?? "regression";
  const target = data.columns.find((c) => c.meta.name === m.file.targetName) ?? null;
  const at = new Map(data.rowIds.map((id, i) => [id, i]));
  const labels = isClass(task) ? (det?.labels ?? m.result.classLabels ?? null) : null;
  const idx = (v: unknown) => (labels ? labels.indexOf(String(v)) : Number(v));
  const rows: number[] = [];
  m.result.rowIds.forEach((id, k) => {
    const i = at.get(id);
    if (i !== undefined && target && target.valid[i]) rows.push(k);
  });
  const rowIds = rows.map((k) => m.result.rowIds[k]!);
  const yTrue = rows.map((k) => idx(target!.values[at.get(m.result.rowIds[k]!)!] as unknown));
  const predictions = rows.map((k) => idx(m.result.predictions[k]));
  const width = labels?.length ?? 0;
  const proba = m.result.proba && width ? rows.flatMap((k) => m.result.proba!.slice(k * width, (k + 1) * width)) : undefined;
  const metrics = Object.fromEntries((m.result.metrics?.metrics ?? []).map((x) => [x.id, x.value]));
  return {
    algorithmId: m.file.manifest.algorithmId,
    params: (det?.params ?? {}) as Record<string, unknown>,
    task: task as ExperimentResult["task"],
    targetName: m.file.targetName,
    labels,
    featureNames: m.file.featureNames,
    protocol: (det?.protocol ?? {}) as never,
    datasetFingerprint: data.fingerprint,
    oof: null,
    summary: {},
    splits: [{ repeat: 0, fold: 0, nTrain: det?.nTrainRows ?? 1, evals: [{ name: "test", rowIds, yTrue, predictions, ...(proba ? { proba } : {}), metrics }] }],
  } as unknown as ExperimentResult;
}

/** Every pair of models that predicted the same data (needs the target in the data). */
export function comparePredictions(ex: EngineExports, data: CanonicalDataset, models: ComparedModel[]): PredictionPair[] {
  const usable = models.filter((m) => m.result.metrics);
  const runs = usable.map((m) => asRun(m, data));
  const out: PredictionPair[] = [];
  for (let i = 0; i < usable.length; i++) {
    for (let j = i + 1; j < usable.length; j++) {
      const a = runs[i]!;
      const b = runs[j]!;
      const metric = isClass(a.task) ? "accuracy" : "rmse";
      const comparison = compareRuns(ex, a, b, { metric, evalSet: "test" });
      // The run-level notes speak of splits and folds; here every model predicted the same rows once.
      comparison.notes = comparison.notes.filter((n) => !/split|fold/i.test(n));
      let errorTests: PredictionPair["errorTests"] = null;
      if (comparison.comparable && !isClass(a.task)) {
        const ea = a.splits[0]!.evals[0]!;
        const eb = b.splits[0]!.evals[0]!;
        const d = ea.yTrue.map((y, k) => Math.abs(y - ea.predictions[k]!) - Math.abs(y - eb.predictions[k]!));
        const safe = <T,>(f: () => T): T | null => {
          try {
            return f();
          } catch (e) {
            if (e instanceof MetricUndefinedError) return null;
            throw e;
          }
        };
        errorTests = { rows: d.length, pairedT: d.length >= 2 ? safe(() => pairedT(ex, d)) : null, wilcoxon: d.length >= 2 ? safe(() => wilcoxon(ex, d)) : null };
        if (!errorTests.pairedT && !errorTests.wilcoxon) comparison.notes.push("The two models make the same absolute errors on every row: the tests are undefined.");
      }
      out.push({ a: usable[i]!.label, b: usable[j]!.label, comparison, errorTests });
    }
  }
  return out;
}
