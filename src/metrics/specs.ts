/** The metric specs (engines plan 7.1). Every value comes from a Wasm kernel. */
import type { EngineExports } from "../engine/types";
import * as M from "../engine/metrics-api";
import * as E from "../engine/metrics-ext-api";
import * as U from "../engine/metrics-unsup-api";
import { pearsonTest, spearmanTest } from "../engine/stats-api";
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

function aucOvr(ex: EngineExports, i: MetricInput, weighted: boolean): number {
  const cls = present(i);
  if (cls.length < 2) throw new M.MetricUndefinedError("roc_auc");
  const v = cls.map((c) => M.rocAucBinary(ex, yt(i).map((y) => (y === c ? 1 : 0)), column(i, c)));
  const w = cls.map((c) => yt(i).filter((y) => y === c).length);
  return E.weightedAverage(ex, v, weighted ? w : undefined);
}
function aucOvo(ex: EngineExports, i: MetricInput, weighted: boolean): number {
  const cls = present(i);
  if (cls.length < 2) throw new M.MetricUndefinedError("roc_auc");
  const n = yt(i).length;
  const vals: number[] = [];
  const prev: number[] = [];
  for (let x = 0; x < cls.length; x++) {
    for (let z = x + 1; z < cls.length; z++) {
      const a = cls[x]!;
      const b = cls[z]!;
      const rows = yt(i).flatMap((y, r) => (y === a || y === b ? [r] : []));
      const k = kOf(i);
      const sa = M.rocAucBinary(ex, rows.map((r) => (yt(i)[r] === a ? 1 : 0)), rows.map((r) => i.proba![r * k + a]!));
      const sb = M.rocAucBinary(ex, rows.map((r) => (yt(i)[r] === b ? 1 : 0)), rows.map((r) => i.proba![r * k + b]!));
      vals.push(E.weightedAverage(ex, [sa, sb]));
      prev.push(rows.length / n);
    }
  }
  return E.weightedAverage(ex, vals, weighted ? prev : undefined);
}
function apOvr(ex: EngineExports, i: MetricInput, mode: "macro" | "weighted" | "micro"): number {
  const k = kOf(i);
  if (mode === "micro") {
    const ys: number[] = [];
    for (let r = 0; r < yt(i).length; r++) for (let c = 0; c < k; c++) ys.push(yt(i)[r] === c ? 1 : 0);
    return M.averagePrecisionBinary(ex, ys, i.proba!);
  }
  const cls = present(i);
  const v = cls.map((c) => M.averagePrecisionBinary(ex, yt(i).map((y) => (y === c ? 1 : 0)), column(i, c)));
  return E.weightedAverage(ex, v, mode === "weighted" ? cls.map((c) => yt(i).filter((y) => y === c).length) : undefined);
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
/** Cluster labels coded 0..K−1 (sorted), noise kept as its own code only when asked. */
function codes(v: number[]): { c: number[]; k: number } {
  const u = [...new Set(v)].sort((a, b) => a - b);
  const m = new Map(u.map((x, j) => [x, j]));
  return { c: v.map((x) => m.get(x)!), k: u.length };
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
reg({ id: "adjusted_r2", label: "Adjusted R²", doc: { formula: "1 − (1 − R²)(n − 1)/(n − p − 1)", reference: "Theil (1961)", range: "(−∞, 1]" }, tasks: R, requires: [...RQ, "nModelFeatures"], direction: "higher", ci: "bootstrap", compute: (ex, i) => M.adjustedR2(ex, val(M.r2(ex, yt(i), yp(i))), yt(i).length, i.nModelFeatures!) });
reg({ id: "explained_variance", label: "Explained variance", doc: { formula: "1 − Var(y − ŷ) / Var(y)", reference: "sklearn explained_variance_score", range: "(−∞, 1]" }, tasks: R, requires: RQ, direction: "higher", ci: "bootstrap", summary: true, compute: (ex, i) => val(M.explainedVariance(ex, yt(i), yp(i))) });
reg({ id: "median_absolute_error", label: "Median absolute error", doc: { formula: "median |y − ŷ|", reference: "sklearn median_absolute_error", range: "[0, ∞)" }, tasks: R, requires: RQ, direction: "lower", ci: "bootstrap", summary: true, compute: (ex, i) => val(M.medianAbsoluteError(ex, yt(i), yp(i))) });
reg({ id: "max_error", label: "Maximum error", doc: { formula: "max |y − ŷ|", reference: "sklearn max_error", range: "[0, ∞)" }, tasks: R, requires: RQ, direction: "lower", ci: "none", compute: (ex, i) => val(M.maxError(ex, yt(i), yp(i))) });
reg({ id: "mape", label: "Mean absolute percentage error (%)", doc: { formula: "100 · mean |y − ŷ| / max(|y|, ε)", reference: "sklearn mean_absolute_percentage_error × 100", range: "[0, ∞) %", note: "In percent (sklearn returns a fraction). Explodes near y = 0: prefer WAPE." }, tasks: R, requires: RQ, direction: "lower", ci: "bootstrap", compute: (ex, i) => val(M.mape(ex, yt(i), yp(i))) });
reg({ id: "wape", label: "Weighted absolute percentage error", doc: { formula: "Σ|y − ŷ| / Σ|y|", reference: "Kolassa & Schütz (2007)", range: "[0, ∞)" }, tasks: R, requires: RQ, direction: "lower", ci: "bootstrap", compute: (ex, i) => E.wape(ex, yt(i), yp(i)) });
reg({ id: "msle", label: "Mean squared log error", doc: { formula: "mean (log(1 + y) − log(1 + ŷ))²", reference: "sklearn mean_squared_log_error", range: "[0, ∞)", note: "Needs y, ŷ > −1." }, tasks: R, requires: RQ, direction: "lower", ci: "bootstrap", compute: (ex, i) => val(M.msle(ex, yt(i), yp(i))) });
reg({ id: "rmsle", label: "Root mean squared log error", doc: { formula: "√MSLE", reference: "sklearn root_mean_squared_log_error", range: "[0, ∞)" }, tasks: R, requires: RQ, direction: "lower", ci: "bootstrap", compute: (ex, i) => Math.sqrt(val(M.msle(ex, yt(i), yp(i)))) });
reg({ id: "poisson_deviance", label: "Mean Poisson deviance", doc: { formula: "2 mean(y log(y/ŷ) − y + ŷ)", reference: "sklearn mean_poisson_deviance", range: "[0, ∞)", note: "Needs y ≥ 0, ŷ > 0." }, tasks: R, requires: RQ, direction: "lower", ci: "bootstrap", compute: (ex, i) => E.tweedieDeviance(ex, yt(i), yp(i), 1) });
reg({ id: "gamma_deviance", label: "Mean Gamma deviance", doc: { formula: "2 mean(log(ŷ/y) + y/ŷ − 1)", reference: "sklearn mean_gamma_deviance", range: "[0, ∞)", note: "Needs y, ŷ > 0." }, tasks: R, requires: RQ, direction: "lower", ci: "bootstrap", compute: (ex, i) => E.tweedieDeviance(ex, yt(i), yp(i), 2) });
reg({ id: "tweedie_deviance", label: "Mean Tweedie deviance", doc: { formula: "Tweedie unit deviance of power p, averaged", reference: "sklearn mean_tweedie_deviance", range: "[0, ∞)" }, tasks: R, requires: RQ, direction: "lower", ci: "bootstrap", params: [{ name: "power", type: "number", default: 1.5, doc: "0 normal, 1 Poisson, 2 Gamma, (1, 2) compound Poisson–Gamma; (0, 1) invalid." }], compute: (ex, i, p) => E.tweedieDeviance(ex, yt(i), yp(i), p.power as number) });
reg({ id: "pinball_loss", label: "Mean pinball loss", doc: { formula: "mean(α max(y − ŷ, 0) + (1 − α) max(ŷ − y, 0))", reference: "sklearn mean_pinball_loss", range: "[0, ∞)" }, tasks: R, requires: RQ, direction: "lower", ci: "bootstrap", params: [{ name: "alpha", type: "number", default: 0.5, min: 0, max: 1 }], compute: (ex, i, p) => E.pinballLoss(ex, yt(i), yp(i), p.alpha as number) });
reg({ id: "d2_absolute_error", label: "D² absolute error", doc: { formula: "1 − Σ|y − ŷ| / Σ|y − median(y)|", reference: "sklearn d2_absolute_error_score", range: "(−∞, 1]" }, tasks: R, requires: RQ, direction: "higher", ci: "bootstrap", compute: (ex, i) => E.d2Pinball(ex, yt(i), yp(i), 0.5) });
reg({ id: "d2_pinball", label: "D² pinball", doc: { formula: "1 − pinball(y, ŷ) / pinball(y, quantile_α(y))", reference: "sklearn d2_pinball_score", range: "(−∞, 1]" }, tasks: R, requires: RQ, direction: "higher", ci: "bootstrap", params: [{ name: "alpha", type: "number", default: 0.5, min: 0, max: 1 }], compute: (ex, i, p) => E.d2Pinball(ex, yt(i), yp(i), p.alpha as number) });
reg({ id: "d2_tweedie", label: "D² Tweedie", doc: { formula: "1 − dev(y, ŷ) / dev(y, ȳ)", reference: "sklearn d2_tweedie_score", range: "(−∞, 1]" }, tasks: R, requires: RQ, direction: "higher", ci: "bootstrap", params: [{ name: "power", type: "number", default: 1 }], compute: (ex, i, p) => E.d2Tweedie(ex, yt(i), yp(i), p.power as number) });
reg({ id: "pearson_r", label: "Pearson r (y, ŷ)", doc: { formula: "corr(y, ŷ)", reference: "scipy.stats.pearsonr", range: "[−1, 1]" }, tasks: R, requires: RQ, direction: "higher", ci: "bootstrap", compute: (ex, i) => pearsonTest(ex, yt(i), yp(i)).coefficient });
reg({ id: "spearman_rho", label: "Spearman ρ (y, ŷ)", doc: { formula: "rank correlation of y and ŷ", reference: "scipy.stats.spearmanr", range: "[−1, 1]" }, tasks: R, requires: RQ, direction: "higher", ci: "bootstrap", compute: (ex, i) => spearmanTest(ex, yt(i), yp(i)).coefficient });
reg({ id: "interval_coverage", label: "Interval coverage", doc: { formula: "share of y inside [lower, upper]", reference: "Gneiting & Raftery (2007)", range: "[0, 1], close to the nominal level", note: "Needs prediction intervals." }, tasks: R, requires: ["yTrue", "interval"], direction: "none", ci: "wilson", compute: (ex, i) => E.intervalCoverage(ex, yt(i), i.lower!, i.upper!).coverage, proportion: (ex, i) => ({ k: Math.round(E.intervalCoverage(ex, yt(i), i.lower!, i.upper!).coverage * yt(i).length), n: yt(i).length }) });
reg({ id: "interval_width", label: "Mean interval width", doc: { formula: "mean(upper − lower)", reference: "—", range: "[0, ∞)" }, tasks: R, requires: ["yTrue", "interval"], direction: "lower", ci: "bootstrap", compute: (ex, i) => E.intervalCoverage(ex, yt(i), i.lower!, i.upper!).meanWidth });

// ── classification ────────────────────────────────────────────────────────
const CQ = ["yTrue", "yPred"] as const;
const correct = (i: MetricInput) => yt(i).reduce((s, y, r) => s + (y === yp(i)[r] ? 1 : 0), 0);
reg({ id: "accuracy", label: "Accuracy", doc: { formula: "share of correct predictions", reference: "sklearn accuracy_score", range: "[0, 1]" }, tasks: CLF, requires: CQ, direction: "higher", ci: "wilson", summary: true, compute: (ex, i) => M.accuracy(ex, yt(i), yp(i)), proportion: (_ex, i) => ({ k: correct(i), n: yt(i).length }) });
reg({ id: "balanced_accuracy", label: "Balanced accuracy", doc: { formula: "mean of per-class recall (classes present in y)", reference: "sklearn balanced_accuracy_score", range: "[0, 1]" }, tasks: CLF, requires: CQ, direction: "higher", ci: "bootstrap", summary: true, compute: (ex, i) => { const r = E.classReport(ex, conf(ex, i), kOf(i), { zeroDivision: NaN }); return r.macro.recall; } });
for (const [what, key] of [["precision", "precision"], ["recall", "recall"], ["f1", "f1"]] as const) {
  const L = what === "f1" ? "F1" : what[0]!.toUpperCase() + what.slice(1);
  reg({ id: what, label: `${L} (class 1)`, doc: { formula: what === "f1" ? "2PR / (P + R) of the positive class" : what === "precision" ? "TP / (TP + FP)" : "TP / (TP + FN)", reference: `sklearn ${what === "f1" ? "f1" : what}_score (average='binary')`, range: "[0, 1]", note: "Positive class = the second label (class id 1). Undefined ratios count as 0, as sklearn." }, tasks: ["binary"], requires: CQ, direction: "higher", ci: what === "f1" ? "bootstrap" : "wilson", summary: true, compute: (ex, i) => report(ex, i)[key][1]!, ...(what !== "f1" ? { proportion: (ex: EngineExports, i: MetricInput) => { const c = conf(ex, i); return what === "precision" ? { k: c[3]!, n: c[1]! + c[3]! } : { k: c[3]!, n: c[2]! + c[3]! }; } } : {}) });
  for (const avg of ["macro", "weighted", "micro"] as const) {
    reg({ id: `${what}_${avg}`, label: `${L} (${avg})`, doc: { formula: `${what} per class, ${avg === "macro" ? "unweighted mean" : avg === "weighted" ? "mean weighted by support" : "from global counts"}`, reference: `sklearn ${what === "f1" ? "f1" : what}_score(average='${avg}')`, range: "[0, 1]" }, tasks: ["multiclass"], requires: CQ, direction: "higher", ci: "bootstrap", summary: what === "f1" && avg !== "micro", compute: (ex, i) => report(ex, i)[avg][key] });
  }
}
reg({ id: "specificity", label: "Specificity (class 0 recall)", doc: { formula: "TN / (TN + FP)", reference: "recall of the negative class", range: "[0, 1]" }, tasks: ["binary"], requires: CQ, direction: "higher", ci: "wilson", compute: (ex, i) => report(ex, i).recall[0]!, proportion: (ex, i) => { const c = conf(ex, i); return { k: c[0]!, n: c[0]! + c[1]! }; } });
reg({ id: "mcc", label: "Matthews correlation", doc: { formula: "binary: (TP·TN − FP·FN)/√(…); multiclass: Gorodkin R_K", reference: "sklearn matthews_corrcoef", range: "[−1, 1]" }, tasks: CLF, requires: CQ, direction: "higher", ci: "bootstrap", summary: true, compute: (ex, i) => E.mccMulticlass(ex, conf(ex, i), kOf(i)) });
reg({ id: "cohen_kappa", label: "Cohen's κ", doc: { formula: "(p_o − p_e) / (1 − p_e)", reference: "sklearn cohen_kappa_score", range: "[−1, 1]" }, tasks: CLF, requires: CQ, direction: "higher", ci: "bootstrap", compute: (ex, i) => E.kappa(ex, conf(ex, i), kOf(i)) });
reg({ id: "kappa_quadratic", label: "Quadratic weighted κ", doc: { formula: "κ with weights (i − j)² between class ids", reference: "sklearn cohen_kappa_score(weights='quadratic')", range: "[−1, 1]", note: "Meaningful for ordered classes." }, tasks: ["multiclass"], requires: CQ, direction: "higher", ci: "bootstrap", compute: (ex, i) => E.kappa(ex, conf(ex, i), kOf(i), "quadratic") });
reg({ id: "jaccard", label: "Jaccard (class 1)", doc: { formula: "TP / (TP + FP + FN)", reference: "sklearn jaccard_score", range: "[0, 1]" }, tasks: ["binary"], requires: CQ, direction: "higher", ci: "bootstrap", compute: (ex, i) => { const c = conf(ex, i); return M.jaccardFromCounts(ex, { tn: c[0]!, fp: c[1]!, fn: c[2]!, tp: c[3]! }, true); } });
reg({ id: "log_loss", label: "Log loss", doc: { formula: "−mean log p(true class)", reference: "sklearn log_loss", range: "[0, ∞)" }, tasks: CLF, requires: ["yTrue", "proba"], direction: "lower", ci: "bootstrap", summary: true, compute: (ex, i) => (kOf(i) === 2 ? M.logLossBinary(ex, yt(i), score1(i)) : M.logLossMulticlass(ex, yt(i), i.proba!, kOf(i))) });
reg({ id: "brier", label: "Brier score", doc: { formula: "mean (p₁ − y)²", reference: "sklearn brier_score_loss", range: "[0, 1]" }, tasks: ["binary"], requires: ["yTrue", "proba"], direction: "lower", ci: "bootstrap", summary: true, compute: (ex, i) => M.brierScore(ex, yt(i), score1(i)) });
reg({ id: "roc_auc", label: "ROC AUC", doc: { formula: "P(score of a positive > score of a negative)", reference: "sklearn roc_auc_score", range: "[0, 1], 0.5 = chance" }, tasks: ["binary"], requires: ["yTrue", "probaOrScores"], direction: "higher", ci: "bootstrap", summary: true, compute: (ex, i) => M.rocAucBinary(ex, yt(i), score1(i)) });
reg({ id: "average_precision", label: "Average precision", doc: { formula: "Σ (R_n − R_{n−1}) P_n", reference: "sklearn average_precision_score", range: "[0, 1]" }, tasks: ["binary"], requires: ["yTrue", "probaOrScores"], direction: "higher", ci: "bootstrap", summary: true, compute: (ex, i) => M.averagePrecisionBinary(ex, yt(i), score1(i)) });
const MP = ["yTrue", "proba"] as const;
reg({ id: "roc_auc_ovr", label: "ROC AUC (one-vs-rest, macro)", doc: { formula: "mean over classes of AUC(class vs rest)", reference: "sklearn roc_auc_score(multi_class='ovr', average='macro')", range: "[0, 1]" }, tasks: ["multiclass"], requires: MP, direction: "higher", ci: "bootstrap", summary: true, compute: (ex, i) => aucOvr(ex, i, false) });
reg({ id: "roc_auc_ovr_weighted", label: "ROC AUC (one-vs-rest, weighted)", doc: { formula: "class AUCs weighted by prevalence", reference: "sklearn roc_auc_score(multi_class='ovr', average='weighted')", range: "[0, 1]" }, tasks: ["multiclass"], requires: MP, direction: "higher", ci: "bootstrap", compute: (ex, i) => aucOvr(ex, i, true) });
reg({ id: "roc_auc_ovo", label: "ROC AUC (one-vs-one, macro)", doc: { formula: "Hand & Till: mean over class pairs", reference: "sklearn roc_auc_score(multi_class='ovo')", range: "[0, 1]" }, tasks: ["multiclass"], requires: MP, direction: "higher", ci: "bootstrap", compute: (ex, i) => aucOvo(ex, i, false) });
reg({ id: "roc_auc_ovo_weighted", label: "ROC AUC (one-vs-one, weighted)", doc: { formula: "pairs weighted by prevalence", reference: "sklearn roc_auc_score(multi_class='ovo', average='weighted')", range: "[0, 1]" }, tasks: ["multiclass"], requires: MP, direction: "higher", ci: "bootstrap", compute: (ex, i) => aucOvo(ex, i, true) });
for (const avg of ["macro", "weighted", "micro"] as const) {
  reg({ id: `average_precision_${avg}`, label: `Average precision (one-vs-rest, ${avg})`, doc: { formula: `one-vs-rest AP, ${avg} average`, reference: `sklearn average_precision_score(average='${avg}')`, range: "[0, 1]" }, tasks: ["multiclass"], requires: MP, direction: "higher", ci: "bootstrap", compute: (ex, i) => apOvr(ex, i, avg) });
}
reg({ id: "top_k_accuracy", label: "Top-k accuracy", doc: { formula: "share of rows whose class is among the k most probable", reference: "sklearn top_k_accuracy_score", range: "[0, 1]" }, tasks: ["multiclass"], requires: MP, direction: "higher", ci: "bootstrap", params: [{ name: "k", type: "int", default: 2, min: 1 }], compute: (ex, i, p) => E.topKAccuracy(ex, yt(i), i.proba!, kOf(i), p.k as number) });
reg({ id: "ece", label: "Expected calibration error", doc: { formula: "Σ_b (n_b/n) |mean(correct)_b − mean(confidence)_b|, 10 equal-width bins", reference: "Guo et al. (2017); binary: class-1 probability vs y", range: "[0, 1], 0 best" }, tasks: CLF, requires: MP, direction: "lower", ci: "bootstrap", params: [{ name: "nBins", type: "int", default: 10, min: 1 }], compute: (ex, i, p) => { const c = calibrationPairs(i); return E.calibrationError(ex, c.correct, c.conf, p.nBins as number).ece; } });
reg({ id: "mce", label: "Maximum calibration error", doc: { formula: "max_b |mean(correct)_b − mean(confidence)_b|", reference: "Naeini et al. (2015)", range: "[0, 1]" }, tasks: CLF, requires: MP, direction: "lower", ci: "none", params: [{ name: "nBins", type: "int", default: 10, min: 1 }], compute: (ex, i, p) => { const c = calibrationPairs(i); return E.calibrationError(ex, c.correct, c.conf, p.nBins as number).mce; } });

// ── clustering ────────────────────────────────────────────────────────────
const CL: MetricTask[] = ["clustering"];
reg({ id: "silhouette", label: "Silhouette", doc: { formula: "mean (b − a) / max(a, b)", reference: "sklearn silhouette_score", range: "[−1, 1]", note: "Noise points (−1) left out." }, tasks: CL, requires: ["yPred", "X"], direction: "higher", ci: "none", compute: (ex, i) => U.silhouette(ex, i.X!, yp(i), i.nFeatures!).value });
reg({ id: "calinski_harabasz", label: "Calinski–Harabasz", doc: { formula: "between / within dispersion × (n − K)/(K − 1)", reference: "sklearn calinski_harabasz_score", range: "[0, ∞)" }, tasks: CL, requires: ["yPred", "X"], direction: "higher", ci: "none", compute: (ex, i) => U.calinskiHarabasz(ex, i.X!, yp(i), i.nFeatures!).value });
reg({ id: "davies_bouldin", label: "Davies–Bouldin", doc: { formula: "mean max (s_i + s_j)/d_ij", reference: "sklearn davies_bouldin_score", range: "[0, ∞), 0 best" }, tasks: CL, requires: ["yPred", "X"], direction: "lower", ci: "none", compute: (ex, i) => U.daviesBouldin(ex, i.X!, yp(i), i.nFeatures!).value });
const EX = ["yTrue", "yPred"] as const;
reg({ id: "ari", label: "Adjusted Rand index", doc: { formula: "chance-adjusted pair agreement", reference: "sklearn adjusted_rand_score", range: "[−0.5, 1]" }, tasks: CL, requires: EX, direction: "higher", ci: "bootstrap", compute: (ex, i) => U.adjustedRandIndex(ex, yt(i), yp(i)) });
reg({ id: "ami", label: "Adjusted mutual information", doc: { formula: "(MI − E[MI]) / (mean(H_true, H_pred) − E[MI])", reference: "sklearn adjusted_mutual_info_score", range: "(−∞, 1]" }, tasks: CL, requires: EX, direction: "higher", ci: "bootstrap", compute: (ex, i) => { const a = codes(yt(i)); const b = codes(yp(i)); return E.amiFromContingency(ex, E.contingency(ex, a.c, b.c, a.k, b.k), a.k, b.k); } });
reg({ id: "nmi", label: "Normalized mutual information", doc: { formula: "MI / mean(H_true, H_pred)", reference: "sklearn normalized_mutual_info_score", range: "[0, 1]" }, tasks: CL, requires: EX, direction: "higher", ci: "bootstrap", compute: (ex, i) => U.nmiArithmetic(ex, yt(i), yp(i)) });
reg({ id: "homogeneity", label: "Homogeneity", doc: { formula: "1 − H(C|K)/H(C)", reference: "sklearn homogeneity_score", range: "[0, 1]" }, tasks: CL, requires: EX, direction: "higher", ci: "bootstrap", compute: (ex, i) => U.homogeneity(ex, yt(i), yp(i)) });
reg({ id: "completeness", label: "Completeness", doc: { formula: "1 − H(K|C)/H(K)", reference: "sklearn completeness_score", range: "[0, 1]" }, tasks: CL, requires: EX, direction: "higher", ci: "bootstrap", compute: (ex, i) => U.completeness(ex, yt(i), yp(i)) });
reg({ id: "v_measure", label: "V-measure", doc: { formula: "harmonic mean of homogeneity and completeness", reference: "sklearn v_measure_score", range: "[0, 1]" }, tasks: CL, requires: EX, direction: "higher", ci: "bootstrap", compute: (ex, i) => U.vMeasure(ex, yt(i), yp(i)) });
reg({ id: "fowlkes_mallows", label: "Fowlkes–Mallows", doc: { formula: "TP / √((TP + FP)(TP + FN)) over pairs", reference: "sklearn fowlkes_mallows_score", range: "[0, 1]" }, tasks: CL, requires: EX, direction: "higher", ci: "bootstrap", compute: (ex, i) => U.fowlkesMallows(ex, yt(i), yp(i)) });

// ── anomaly detection ─────────────────────────────────────────────────────
const AN: MetricTask[] = ["anomaly"];
reg({ id: "anomaly_roc_auc", label: "ROC AUC (outlier scores)", doc: { formula: "AUC of the anomaly score against the outlier label", reference: "sklearn roc_auc_score", range: "[0, 1]" }, tasks: AN, requires: ["yTrue", "scores"], direction: "higher", ci: "bootstrap", compute: (ex, i) => M.rocAucBinary(ex, yt(i), i.scores!) });
reg({ id: "anomaly_average_precision", label: "Average precision (outlier scores)", doc: { formula: "AP of the anomaly score, outliers positive", reference: "sklearn average_precision_score", range: "[0, 1]" }, tasks: AN, requires: ["yTrue", "scores"], direction: "higher", ci: "bootstrap", compute: (ex, i) => M.averagePrecisionBinary(ex, yt(i), i.scores!) });
reg({ id: "outlier_share", label: "Share flagged as outliers", doc: { formula: "share of rows predicted −1", reference: "—", range: "[0, 1]" }, tasks: AN, requires: ["yPred"], direction: "none", ci: "wilson", compute: (_ex, i) => yp(i).filter((v) => v === -1).length / yp(i).length, proportion: (_ex, i) => ({ k: yp(i).filter((v) => v === -1).length, n: yp(i).length }) });
