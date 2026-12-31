/** The metric specs. Every value comes from a Wasm kernel. */
import type { EngineExports } from "../engine/types";
import * as M from "../engine/metrics-api";
import * as E from "../engine/metrics-ext-api";
import * as U from "../engine/metrics-unsup-api";
import type { MetricInput, MetricSpec, MetricTask } from "./registry";
import { registerMetric } from "./registry";

const CLF: MetricTask[] = ["binary", "multiclass"];
const yt = (i: MetricInput) => i.yTrue!;
const yp = (i: MetricInput) => i.yPred!;
const kOf = (i: MetricInput) => i.k ?? 2;

// Confusion matrix and class report, cached per input object (bootstrap inputs are new objects).
const confCache = new WeakMap<MetricInput, number[]>();
function conf(ex: EngineExports, i: MetricInput): number[] {
  let c = confCache.get(i);
  if (!c) {
    c = M.multiclassConfusion(ex, yt(i), yp(i), kOf(i));
    confCache.set(i, c);
  }
  return c;
}
const reportCache = new WeakMap<MetricInput, E.ClassReport>();
function report(ex: EngineExports, i: MetricInput): E.ClassReport {
  let r = reportCache.get(i);
  if (!r) {
    r = E.classReport(ex, conf(ex, i), kOf(i));
    reportCache.set(i, r);
  }
  return r;
}
/** Binary score of class 1: probability when available, else the decision score. */
function score1(i: MetricInput): number[] {
  if (i.proba && i.k === 2) return Array.from({ length: i.yTrue!.length }, (_, r) => i.proba![2 * r + 1]!);
  return i.scores!;
}
function column(i: MetricInput, c: number): number[] {
  const k = kOf(i);
  return Array.from({ length: i.yTrue!.length }, (_, r) => i.proba![r * k + c]!);
}
const present = (i: MetricInput) => [...new Set(yt(i))].sort((a, b) => a - b);

function aucOvr(ex: EngineExports, i: MetricInput): number {
  const cls = present(i);
  if (cls.length < 2) throw new M.MetricUndefinedError("roc_auc");
  const v = cls.map((c) => M.rocAucBinary(ex, yt(i).map((y) => (y === c ? 1 : 0)), column(i, c)));
  return E.weightedAverage(ex, v);
}
/** Top-label confidence and correctness (multiclass), or the class-1 probability vs y (binary). */
function calibrationPairs(i: MetricInput): { correct: number[]; conf: number[] } {
  const k = kOf(i);
  if (k === 2) return { correct: yt(i), conf: score1(i) };
  const correct: number[] = [];
  const cf: number[] = [];
  for (let r = 0; r < yt(i).length; r++) {
    let best = 0;
    for (let c = 1; c < k; c++) if (i.proba![r * k + c]! > i.proba![r * k + best]!) best = c;
    correct.push(best === yt(i)[r] ? 1 : 0);
    cf.push(i.proba![r * k + best]!);
  }
  return { correct, conf: cf };
}

const reg = (s: MetricSpec) => registerMetric(s);
const val = (r: M.MetricResult) => r.value;

// ── regression ────────────────────────────────────────────────────────────
const R: MetricTask[] = ["regression"];
const RQ = ["yTrue", "yPred"] as const;
reg({ id: "mae", label: "Mean absolute error", doc: { formula: "mean |y − ŷ|", reference: "sklearn mean_absolute_error", range: "[0, ∞), 0 best" }, tasks: R, requires: RQ, direction: "lower", ci: "bootstrap", summary: true, compute: (ex, i) => val(M.mae(ex, yt(i), yp(i))) });
reg({ id: "mse", label: "Mean squared error", doc: { formula: "mean (y − ŷ)²", reference: "sklearn mean_squared_error", range: "[0, ∞), 0 best" }, tasks: R, requires: RQ, direction: "lower", ci: "bootstrap", compute: (ex, i) => val(M.mse(ex, yt(i), yp(i))) });
reg({ id: "rmse", label: "Root mean squared error", doc: { formula: "√(mean (y − ŷ)²)", reference: "sklearn root_mean_squared_error", range: "[0, ∞), 0 best" }, tasks: R, requires: RQ, direction: "lower", ci: "bootstrap", summary: true, compute: (ex, i) => val(M.rmse(ex, yt(i), yp(i))) });
reg({ id: "r2", label: "R²", doc: { formula: "1 − Σ(y − ŷ)² / Σ(y − ȳ)²", reference: "sklearn r2_score", range: "(−∞, 1], 1 best" }, tasks: R, requires: RQ, direction: "higher", ci: "bootstrap", summary: true, compute: (ex, i) => val(M.r2(ex, yt(i), yp(i))) });
reg({ id: "median_absolute_error", label: "Median absolute error", doc: { formula: "median |y − ŷ|", reference: "sklearn median_absolute_error", range: "[0, ∞)" }, tasks: R, requires: RQ, direction: "lower", ci: "bootstrap", summary: true, compute: (ex, i) => val(M.medianAbsoluteError(ex, yt(i), yp(i))) });
reg({ id: "max_error", label: "Maximum error", doc: { formula: "max |y − ŷ|", reference: "sklearn max_error", range: "[0, ∞)" }, tasks: R, requires: RQ, direction: "lower", ci: "none", compute: (ex, i) => val(M.maxError(ex, yt(i), yp(i))) });
reg({ id: "mape", label: "Mean absolute percentage error (%)", doc: { formula: "100 · mean |y − ŷ| / max(|y|, ε)", reference: "sklearn mean_absolute_percentage_error × 100", range: "[0, ∞) %", note: "In percent (sklearn returns a fraction). Very large as soon as a true value is near 0: read the mean absolute error then." }, tasks: R, requires: RQ, direction: "lower", ci: "bootstrap", compute: (ex, i) => val(M.mape(ex, yt(i), yp(i))) });

// ── classification ────────────────────────────────────────────────────────
const CQ = ["yTrue", "yPred"] as const;
const correct = (i: MetricInput) => yt(i).reduce((s, y, r) => s + (y === yp(i)[r] ? 1 : 0), 0);
reg({ id: "accuracy", label: "Accuracy", doc: { formula: "share of correct predictions", reference: "sklearn accuracy_score", range: "[0, 1]" }, tasks: CLF, requires: CQ, direction: "higher", ci: "wilson", summary: true, compute: (ex, i) => M.accuracy(ex, yt(i), yp(i)), proportion: (_ex, i) => ({ k: correct(i), n: yt(i).length }) });
reg({ id: "balanced_accuracy", label: "Balanced accuracy", doc: { formula: "mean of per-class recall (classes present in y)", reference: "sklearn balanced_accuracy_score", range: "[0, 1]" }, tasks: CLF, requires: CQ, direction: "higher", ci: "bootstrap", summary: true, compute: (ex, i) => { const r = E.classReport(ex, conf(ex, i), kOf(i), { zeroDivision: NaN }); return r.macro.recall; } });
for (const [what, key] of [["precision", "precision"], ["recall", "recall"], ["f1", "f1"]] as const) {
  const L = what === "f1" ? "F1" : what[0]!.toUpperCase() + what.slice(1);
  reg({ id: what, label: `${L} (class 1)`, doc: { formula: what === "f1" ? "2PR / (P + R) of the positive class" : what === "precision" ? "TP / (TP + FP)" : "TP / (TP + FN)", reference: `sklearn ${what === "f1" ? "f1" : what}_score (average='binary')`, range: "[0, 1]", note: "Positive class = the second label (class id 1). Undefined ratios count as 0, as sklearn." }, tasks: ["binary"], requires: CQ, direction: "higher", ci: what === "f1" ? "bootstrap" : "wilson", summary: true, compute: (ex, i) => report(ex, i)[key][1]!, ...(what !== "f1" ? { proportion: (ex: EngineExports, i: MetricInput) => { const c = conf(ex, i); return what === "precision" ? { k: c[3]!, n: c[1]! + c[3]! } : { k: c[3]!, n: c[2]! + c[3]! }; } } : {}) });
  for (const avg of ["macro", "weighted"] as const) {
    reg({ id: `${what}_${avg}`, label: `${L} (${avg})`, doc: { formula: `${what} per class, ${avg === "macro" ? "unweighted mean" : "mean weighted by support"}`, reference: `sklearn ${what === "f1" ? "f1" : what}_score(average='${avg}')`, range: "[0, 1]" }, tasks: ["multiclass"], requires: CQ, direction: "higher", ci: "bootstrap", summary: what === "f1" && true, compute: (ex, i) => report(ex, i)[avg][key] });
  }
}
reg({ id: "mcc", label: "Matthews correlation", doc: { formula: "binary: (TP·TN − FP·FN)/√(…); multiclass: Gorodkin R_K", reference: "sklearn matthews_corrcoef", range: "[−1, 1]" }, tasks: CLF, requires: CQ, direction: "higher", ci: "bootstrap", summary: true, compute: (ex, i) => E.mccMulticlass(ex, conf(ex, i), kOf(i)) });
reg({ id: "log_loss", label: "Log loss", doc: { formula: "−mean log p(true class)", reference: "sklearn log_loss", range: "[0, ∞)" }, tasks: CLF, requires: ["yTrue", "proba"], direction: "lower", ci: "bootstrap", summary: true, compute: (ex, i) => (kOf(i) === 2 ? M.logLossBinary(ex, yt(i), score1(i)) : M.logLossMulticlass(ex, yt(i), i.proba!, kOf(i))) });
reg({ id: "brier", label: "Brier score", doc: { formula: "mean (p₁ − y)²", reference: "sklearn brier_score_loss", range: "[0, 1]" }, tasks: ["binary"], requires: ["yTrue", "proba"], direction: "lower", ci: "bootstrap", summary: true, compute: (ex, i) => M.brierScore(ex, yt(i), score1(i)) });
reg({ id: "roc_auc", label: "ROC AUC", doc: { formula: "P(score of a positive > score of a negative)", reference: "sklearn roc_auc_score", range: "[0, 1], 0.5 = chance" }, tasks: ["binary"], requires: ["yTrue", "probaOrScores"], direction: "higher", ci: "bootstrap", summary: true, compute: (ex, i) => M.rocAucBinary(ex, yt(i), score1(i)) });
reg({ id: "average_precision", label: "Average precision", doc: { formula: "Σ (R_n − R_{n−1}) P_n", reference: "sklearn average_precision_score", range: "[0, 1]" }, tasks: ["binary"], requires: ["yTrue", "probaOrScores"], direction: "higher", ci: "bootstrap", summary: true, compute: (ex, i) => M.averagePrecisionBinary(ex, yt(i), score1(i)) });
const MP = ["yTrue", "proba"] as const;
reg({ id: "roc_auc_ovr", label: "ROC AUC (one-vs-rest, macro)", doc: { formula: "mean over classes of AUC(class vs rest)", reference: "sklearn roc_auc_score(multi_class='ovr', average='macro')", range: "[0, 1]" }, tasks: ["multiclass"], requires: MP, direction: "higher", ci: "bootstrap", summary: true, compute: (ex, i) => aucOvr(ex, i) });
reg({ id: "ece", label: "Expected calibration error", doc: { formula: "Σ_b (n_b/n) |mean(correct)_b − mean(confidence)_b|, 10 equal-width bins", reference: "Guo et al. (2017); binary: class-1 probability vs y", range: "[0, 1], 0 best" }, tasks: CLF, requires: MP, direction: "lower", ci: "bootstrap", params: [{ name: "nBins", type: "int", default: 10, min: 1 }], compute: (ex, i, p) => { const c = calibrationPairs(i); return E.calibrationError(ex, c.correct, c.conf, p.nBins as number).ece; } });

// ── clustering ────────────────────────────────────────────────────────────
const CL: MetricTask[] = ["clustering"];
reg({ id: "silhouette", label: "Silhouette", doc: { formula: "mean (b − a) / max(a, b)", reference: "sklearn silhouette_score", range: "[−1, 1]" }, tasks: CL, requires: ["yPred", "X"], direction: "higher", ci: "none", compute: (ex, i) => U.silhouette(ex, i.X!, yp(i), i.nFeatures!).value });
reg({ id: "davies_bouldin", label: "Davies–Bouldin", doc: { formula: "mean max (s_i + s_j)/d_ij", reference: "sklearn davies_bouldin_score", range: "[0, ∞), 0 best" }, tasks: CL, requires: ["yPred", "X"], direction: "lower", ci: "none", compute: (ex, i) => U.daviesBouldin(ex, i.X!, yp(i), i.nFeatures!).value });
const EX = ["yTrue", "yPred"] as const;
reg({ id: "ari", label: "Adjusted Rand index", doc: { formula: "chance-adjusted pair agreement", reference: "sklearn adjusted_rand_score", range: "[−0.5, 1]" }, tasks: CL, requires: EX, direction: "higher", ci: "bootstrap", compute: (ex, i) => U.adjustedRandIndex(ex, yt(i), yp(i)) });

// ── anomaly detection ─────────────────────────────────────────────────────
const AN: MetricTask[] = ["anomaly"];
reg({ id: "anomaly_roc_auc", label: "ROC AUC (outlier scores)", doc: { formula: "AUC of the anomaly score against the outlier label", reference: "sklearn roc_auc_score", range: "[0, 1]" }, tasks: AN, requires: ["yTrue", "scores"], direction: "higher", ci: "bootstrap", compute: (ex, i) => M.rocAucBinary(ex, yt(i), i.scores!) });
reg({ id: "outlier_share", label: "Share flagged as outliers", doc: { formula: "share of rows predicted −1", reference: "—", range: "[0, 1]" }, tasks: AN, requires: ["yPred"], direction: "none", ci: "wilson", compute: (_ex, i) => yp(i).filter((v) => v === -1).length / yp(i).length, proportion: (_ex, i) => ({ k: yp(i).filter((v) => v === -1).length, n: yp(i).length }) });
