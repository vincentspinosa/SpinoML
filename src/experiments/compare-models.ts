/**
 * Statistical comparison of two evaluation runs (engines plan 7.2). The MET-13 guard is kept:
 * runs are compared only on the same rows, target and class labels; other differences are
 * listed, never hidden. Fold scores: paired t, Wilcoxon signed-rank and the Nadeau–Bengio
 * corrected resampled t (folds overlap, so the plain paired t is too optimistic). Row-level
 * predictions (out-of-fold, or the single evaluation set): McNemar on the discordant pairs and,
 * for two classes with probabilities, DeLong's test of the ROC AUCs.
 */
import type { EngineExports } from "../engine/types";
import type { ExperimentResult } from "../evaluation/protocol";
import { delong, mcnemar, pairedT, wilcoxon, type TestResult } from "../engine/compare-api";
import { MetricUndefinedError } from "../engine/metrics-api";
import { getMetric } from "../metrics/registry";
import "../metrics/specs";
import { isClassificationTask } from "../models/registry";

export interface ModelComparison {
  comparable: boolean;
  reason?: string;
  metric: string;
  higherIsBetter: boolean;
  evalSet: string;
  /** Differences in configuration, shown with the result. */
  differences: Array<{ field: string; a: string; b: string }>;
  folds: { a: number[]; b: number[] } | null;
  pairedT: (TestResult & { df: number; meanDifference: number }) | null;
  correctedT: (TestResult & { df: number; meanDifference: number; testTrainRatio: number }) | null;
  wilcoxon: (TestResult & { exact: boolean }) | null;
  mcnemar: (TestResult & { exact: boolean; aRightBWrong: number; aWrongBRight: number; rows: number }) | null;
  delong: { aucA: number; aucB: number; z: number; pValue: number; se: number; rows: number } | null;
  notes: string[];
}

const same = (a: readonly string[], b: readonly string[]) => a.length === b.length && a.every((v, i) => v === b[i]);

/** Row-level predictions of a run: out-of-fold for CV, else the first split's evaluation set. */
function rowLevel(r: ExperimentResult, evalSet: string): { rowIds: string[]; y: number[]; p: number[]; proba?: number[] } | null {
  if (r.oof) return { rowIds: r.oof.rowIds, y: r.oof.yTrue, p: r.oof.predictions, ...(r.oof.proba ? { proba: r.oof.proba } : {}) };
  if (r.splits.length !== 1) return null;
  const e = r.splits[0]!.evals.find((x) => x.name === evalSet);
  return e ? { rowIds: e.rowIds, y: e.yTrue, p: e.predictions, ...(e.proba ? { proba: e.proba } : {}) } : null;
}

export function compareRuns(ex: EngineExports, a: ExperimentResult, b: ExperimentResult, options: { metric?: string; evalSet?: string } = {}): ModelComparison {
  const evalSet = options.evalSet ?? (a.summary.validation ? "validation" : "test");
  const metric = options.metric ?? (a.task === "regression" ? "rmse" : "accuracy");
  let higher = true;
  try {
    higher = getMetric(metric).direction !== "lower";
  } catch {
    /* unknown metric: compare as higher-is-better */
  }
  const out: ModelComparison = { comparable: false, metric, higherIsBetter: higher, evalSet, differences: [], folds: null, pairedT: null, correctedT: null, wilcoxon: null, mcnemar: null, delong: null, notes: [] };
  const diff = (field: string, x: unknown, y: unknown) => {
    const sx = typeof x === "string" ? x : JSON.stringify(x);
    const sy = typeof y === "string" ? y : JSON.stringify(y);
    if (sx !== sy) out.differences.push({ field, a: sx, b: sy });
  };
  diff("algorithm", a.algorithmId, b.algorithmId);
  diff("params", a.params, b.params);
  diff("features", a.featureNames, b.featureNames);
  diff("protocol", a.protocol, b.protocol);
  diff("dataset", a.datasetFingerprint, b.datasetFingerprint);

  // MET-13 guard
  if (a.task !== b.task) return { ...out, reason: "Comparison blocked (MET-13): the tasks differ." };
  if (a.targetName !== b.targetName) return { ...out, reason: "Comparison blocked (MET-13): the targets differ." };
  if (!same(a.labels ?? [], b.labels ?? [])) return { ...out, reason: "Comparison blocked (MET-13): the class labels differ." };
  if (a.splits.length !== b.splits.length) return { ...out, reason: "Comparison blocked (MET-13): the runs have different splits." };
  for (let s = 0; s < a.splits.length; s++) {
    const ea = a.splits[s]!.evals.find((e) => e.name === evalSet);
    const eb = b.splits[s]!.evals.find((e) => e.name === evalSet);
    if (!ea || !eb || !same(ea.rowIds, eb.rowIds)) return { ...out, reason: "Comparison blocked (MET-13): the evaluation rows differ (same protocol and seed needed). Silent alignment is forbidden." };
  }
  out.comparable = true;

  // Fold-score tests
  const sa = a.splits.map((s) => s.evals.find((e) => e.name === evalSet)?.metrics[metric] ?? null);
  const sb = b.splits.map((s) => s.evals.find((e) => e.name === evalSet)?.metrics[metric] ?? null);
  if (sa.length >= 2 && sa.every((v) => v !== null) && sb.every((v) => v !== null)) {
    const xa = sa as number[];
    const xb = sb as number[];
    out.folds = { a: xa, b: xb };
    const d = xa.map((v, i) => v - xb[i]!);
    const tryT = <T,>(f: () => T): T | null => {
      try {
        return f();
      } catch (e) {
        if (e instanceof MetricUndefinedError) {
          out.notes.push("Identical fold scores: the t-tests are undefined.");
          return null;
        }
        throw e;
      }
    };
    out.pairedT = tryT(() => pairedT(ex, d));
    const first = a.splits[0]!;
    const nTest = first.evals.find((e) => e.name === evalSet)!.rowIds.length;
    const ratio = nTest / first.nTrain;
    const ct = tryT(() => pairedT(ex, d, ratio));
    out.correctedT = ct ? { ...ct, testTrainRatio: ratio } : null;
    try {
      out.wilcoxon = wilcoxon(ex, d);
    } catch (e) {
      if (!(e instanceof MetricUndefinedError)) throw e;
      out.notes.push("All fold differences are zero: Wilcoxon is undefined.");
    }
    if (d.length < 6) out.notes.push(`Only ${d.length} paired fold scores: the fold tests have little power.`);
    out.notes.push("Prefer the corrected resampled t-test: overlapping training folds make the plain paired t-test too optimistic (Nadeau & Bengio 2003).");
  } else if (sa.length < 2) out.notes.push("A single split: no fold-score test; row-level tests below.");

  // Row-level tests
  if (isClassificationTask(a.task)) {
    const ra = rowLevel(a, evalSet);
    const rb = rowLevel(b, evalSet);
    if (ra && rb && same(ra.rowIds, rb.rowIds)) {
      let bc = 0;
      let cb = 0;
      ra.y.forEach((y, i) => {
        const okA = ra.p[i] === y;
        const okB = rb.p[i] === rb.y[i];
        if (okA && !okB) bc++;
        if (!okA && okB) cb++;
      });
      const exact = bc + cb < 25;
      out.mcnemar = { ...mcnemar(ex, bc, cb, exact), aRightBWrong: bc, aWrongBRight: cb, rows: ra.y.length };
      if (a.task === "binary" && ra.proba && rb.proba) {
        try {
          const p1 = (pr: number[]) => ra.y.map((_, i) => pr[2 * i + 1]!);
          out.delong = { ...delong(ex, ra.y, p1(ra.proba), p1(rb.proba)), rows: ra.y.length };
        } catch (e) {
          if (!(e instanceof MetricUndefinedError)) throw e;
          out.notes.push("DeLong needs at least two rows of each class.");
        }
      }
      out.notes.push(rowLevelNote(a));
    }
  }
  return out;
}

function rowLevelNote(a: ExperimentResult): string {
  return a.oof ? "Row-level tests use the out-of-fold predictions (each row predicted by a model that did not see it)." : "Row-level tests use the evaluation set of the single split.";
}
