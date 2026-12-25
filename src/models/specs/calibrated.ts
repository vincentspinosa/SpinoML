/**
 * Probability calibration (engines plan 6.6, M-G6) = sklearn CalibratedClassifierCV: a
 * meta-estimator around any classifier of the registry. Each stratified fold fits the base
 * classifier on its training rows and a calibrator (Platt sigmoid or isotonic) on the held-out
 * scores — decision_function when the base has one, else predict_proba — one-vs-rest per
 * class; ensemble=True averages the fold models, ensemble=False refits the base on all rows
 * with calibrators fitted on the out-of-fold scores.
 */
import type { ParamSpec } from "../../core/params";
import { combineCalibrated, isotonicFit, isotonicPredict, sigmoidFit, sigmoidPredict, type IsotonicFit, type SigmoidFit } from "../../engine/calibration-api";
import type { EngineExports } from "../../engine/types";
import { fitSubset, matrixFolds, predictGlobal, takeX, type LocalModel, type MatrixData } from "../selection";
import type { AlgorithmSpec, PredictOutput } from "../registry";
import { getAlgorithm, listAlgorithms, registerAlgorithm, resolveAlgorithmParams } from "../registry";

const BASES = listAlgorithms()
  .filter((s) => (s.family === "classification" || s.id === "mlp") && s.supports.predictsNewData && (s.supports.proba !== false || s.supports.decision))
  .map((s) => s.id);

const PARAMS: ParamSpec[] = [
  { name: "baseAlgorithm", type: "enum", default: BASES.includes("svc") ? "svc" : BASES[0]!, choices: BASES, basic: true, doc: "The classifier whose scores are calibrated." },
  { name: "baseParams", type: "string", default: "{}", doc: "Parameters of the base classifier as JSON, e.g. {\"C\": 0.5}; missing ones take their defaults." },
  { name: "method", type: "enum", default: "sigmoid", choices: ["sigmoid", "isotonic"], basic: true, doc: "sigmoid: Platt scaling (2 parameters, small data); isotonic: monotone step function (needs more rows)." },
  { name: "cvFolds", type: "int", default: 5, min: 2, basic: true, doc: "Stratified folds (unshuffled, as sklearn cv=5)." },
  { name: "ensemble", type: "bool", default: true, doc: "true: average the fold models; false: one base model on all rows, calibrators on out-of-fold scores." },
];

type Calibrator = { kind: "sigmoid"; fit: SigmoidFit } | { kind: "isotonic"; fit: IsotonicFit };
interface Member {
  model: LocalModel;
  calibrators: Calibrator[];
}
interface CalibratedState {
  kind: "calibrated";
  base: string;
  baseVersion: number;
  baseParams: Record<string, unknown>;
  method: "sigmoid" | "isotonic";
  nClasses: number;
  ensemble: boolean;
  /** "decision" or "proba": which base output was calibrated. */
  response: "decision" | "proba";
  members: Member[];
}

/** Scores to calibrate: n × kc, kc = 1 (binary, class 1) or k. */
function responseOf(o: PredictOutput, n: number, k: number, use: "decision" | "proba"): number[][] {
  const kc = k === 2 ? 1 : k;
  if (use === "decision") {
    const d = o.decision;
    if (!d) throw new Error("The base classifier gave no decision scores.");
    if (kc === 1) return [d.slice(0, n)];
    if (d.length !== n * k) throw new Error("The base classifier's decision scores do not have one column per class.");
    return Array.from({ length: k }, (_, c) => Array.from({ length: n }, (_, i) => d[i * k + c]!));
  }
  const p = o.proba;
  if (!p || p.length !== n * k) throw new Error("The base classifier gave no probabilities.");
  if (kc === 1) return [Array.from({ length: n }, (_, i) => p[2 * i + 1]!)];
  return Array.from({ length: k }, (_, c) => Array.from({ length: n }, (_, i) => p[i * k + c]!));
}

function fitCalibrators(ex: EngineExports, method: "sigmoid" | "isotonic", cols: number[][], y: number[], k: number): Calibrator[] {
  return cols.map((f, c) => {
    const cls = k === 2 ? 1 : c;
    const t = y.map((v) => (v === cls ? 1 : 0));
    return method === "sigmoid" ? { kind: "sigmoid" as const, fit: sigmoidFit(ex, f, t) } : { kind: "isotonic" as const, fit: isotonicFit(ex, f, t) };
  });
}

const applyCal = (ex: EngineExports, c: Calibrator, f: number[]) => (c.kind === "sigmoid" ? sigmoidPredict(ex, c.fit, f) : isotonicPredict(ex, c.fit, f));

const calibrated: AlgorithmSpec<CalibratedState> = {
  id: "calibrated",
  version: 1,
  label: "Calibrated classifier",
  family: "classification",
  needsTarget: true,
  doc: {
    summary: "Wraps a classifier and maps its scores to calibrated probabilities with Platt scaling or isotonic regression, fitted on held-out folds.",
    reference: "sklearn.calibration.CalibratedClassifierCV (sigmoid / isotonic, ensemble)",
    notes: "The base model's decision scores are used when it has them (SVM, logistic regression), as in scikit-learn; otherwise its probabilities.",
  },
  params: PARAMS,
  supports: { sampleWeight: false, classWeight: false, proba: true, decision: false, predictsNewData: true },
  scaleSensitive: false,
  stateKinds: ["calibrated"],
  fit(ex, d, p) {
    if (d.task !== "binary" && d.task !== "multiclass") throw new Error("Calibration needs a categorical target.");
    const base = getAlgorithm(p.baseAlgorithm as string);
    let raw: Record<string, unknown>;
    try {
      raw = JSON.parse((p.baseParams as string) || "{}") as Record<string, unknown>;
    } catch {
      throw new Error("baseParams is not valid JSON.");
    }
    const bp = resolveAlgorithmParams(base, raw as never);
    const k = d.nClasses ?? d.y!.reduce((m, v) => Math.max(m, v), -1) + 1;
    const data: MatrixData = { X: d.X, nFeatures: d.nFeatures, y: d.y!, task: d.task, nClasses: k };
    const use: "decision" | "proba" = base.supports.decision ? "decision" : "proba";
    const method = p.method as "sigmoid" | "isotonic";
    const folds = matrixFolds(ex, d.y!, d.task, p.cvFolds as number);
    const all = Array.from({ length: d.nFeatures }, (_, j) => j);
    const members: Member[] = [];
    const scoresOf = (m: LocalModel, rows: number[]) => {
      const o = predictGlobal(ex, base, m, takeX(data, rows, all), k);
      return responseOf(o, rows.length, k, use);
    };
    const needAll = (m: LocalModel) => {
      if (m.local && m.local.length !== k) throw new Error("A calibration fold's training rows miss a class: use fewer folds.");
    };
    if (p.ensemble) {
      for (const f of folds) {
        const m = fitSubset(ex, base, bp, data, f.train, all);
        needAll(m);
        members.push({ model: m, calibrators: fitCalibrators(ex, method, scoresOf(m, f.test), f.test.map((i) => d.y![i]!), k) });
      }
    } else {
      const kc = k === 2 ? 1 : k;
      const oof: number[][] = Array.from({ length: kc }, () => new Array<number>(d.nRows).fill(0));
      for (const f of folds) {
        const m = fitSubset(ex, base, bp, data, f.train, all);
        needAll(m);
        const cols = scoresOf(m, f.test);
        f.test.forEach((row, i) => cols.forEach((col, c) => (oof[c]![row] = col[i]!)));
      }
      const m = fitSubset(ex, base, bp, data, null, all);
      members.push({ model: m, calibrators: fitCalibrators(ex, method, oof, d.y!, k) });
    }
    return {
      state: { kind: "calibrated", base: base.id, baseVersion: base.version, baseParams: Object.fromEntries(Object.entries(bp).map(([a, b]) => [a, typeof b === "bigint" ? b.toString() : b])), method, nClasses: k, ensemble: !!p.ensemble, response: use, members },
      converged: null,
    };
  },
  predict(ex, s, X) {
    const base = getAlgorithm(s.base);
    const k = s.nClasses;
    const cal = s.members.map((m) => {
      const o = predictGlobal(ex, base, m.model, X, k);
      const rows = o.predictions.length;
      return responseOf(o, rows, k, s.response).map((col, c) => applyCal(ex, m.calibrators[c]!, col));
    });
    const rows = cal[0]![0]!.length;
    // member-major, then row-major n × kc
    const stacked = cal.map((cols) => Array.from({ length: rows * cols.length }, (_, t) => cols[t % cols.length]![Math.floor(t / cols.length)]!));
    const proba = combineCalibrated(ex, stacked, rows, k);
    const predictions = Array.from({ length: rows }, (_, i) => {
      let best = 0;
      for (let c = 1; c < k; c++) if (proba[i * k + c]! > proba[i * k + best]!) best = c;
      return best;
    });
    return { predictions, proba, width: k };
  },
  introspect: (_ex, s) => ({ base: s.base, method: s.method, ensemble: s.ensemble, calibratedOutput: s.response, members: s.members.length, calibrators: s.members.map((m) => m.calibrators.map((c) => (c.kind === "sigmoid" ? { a: c.fit.a, b: c.fit.b } : { thresholds: c.fit.x.length }))) }),
};

registerAlgorithm(calibrated);
