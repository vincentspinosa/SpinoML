/**
 * Baselines (M-G1): every evaluation also scores these on the same splits,
 * so a model's metrics can be read against "no model at all".
 */
import { apiMean, apiMedian } from "../../preprocessing/ops/agg-wasm";
import type { AlgorithmSpec } from "../registry";
import { registerAlgorithm } from "../registry";

interface DummyRegState {
  kind: "dummy_regressor";
  constant: number;
  strategy: string;
  nFeatures: number;
}

const dummyRegressor: AlgorithmSpec<DummyRegState> = {
  id: "dummy_regressor",
  version: 1,
  label: "Baseline: constant regressor",
  family: "regression",
  needsTarget: true,
  baseline: true,
  doc: { summary: "Predicts the training mean (or median) for every row. R² of the mean baseline is ≤ 0 on held-out data.", reference: "sklearn.dummy.DummyRegressor" },
  params: [{ name: "strategy", type: "enum", default: "mean", choices: ["mean", "median"], basic: true }],
  supports: { sampleWeight: false, classWeight: false, proba: false, decision: false, predictsNewData: true },
  scaleSensitive: false,
  stateKinds: ["dummy_regressor"],
  fit(ex, d, p) {
    const constant = p.strategy === "median" ? apiMedian(ex, d.y!) : apiMean(ex, d.y!);
    return { state: { kind: "dummy_regressor", constant, strategy: p.strategy as string, nFeatures: d.nFeatures }, converged: null };
  },
  predict: (_ex, s, X) => ({ predictions: new Array<number>(s.nFeatures > 0 ? X.length / s.nFeatures : 0).fill(s.constant) }),
};

interface DummyClfState {
  kind: "dummy_classifier";
  priors: number[];
  majority: number;
  nFeatures: number;
}

const dummyClassifier: AlgorithmSpec<DummyClfState> = {
  id: "dummy_classifier",
  version: 1,
  label: "Baseline: majority class",
  family: "classification",
  needsTarget: true,
  baseline: true,
  doc: { summary: "Predicts the most frequent training class; probabilities are the training class frequencies (sklearn strategy 'prior').", reference: "sklearn.dummy.DummyClassifier(strategy='prior')" },
  params: [],
  supports: { sampleWeight: false, classWeight: false, proba: true, decision: false, predictsNewData: true },
  scaleSensitive: false,
  stateKinds: ["dummy_classifier"],
  fit(ex, d) {
    const k = d.nClasses!;
    const priors = Array.from({ length: k }, (_, c) => apiMean(ex, d.y!.map((v) => (v === c ? 1 : 0))));
    let majority = 0;
    for (let c = 1; c < k; c++) if (priors[c]! > priors[majority]!) majority = c;
    return { state: { kind: "dummy_classifier", priors, majority, nFeatures: d.nFeatures }, converged: null };
  },
  predict(_ex, s, X) {
    const m = s.nFeatures > 0 ? X.length / s.nFeatures : 0;
    const proba: number[] = [];
    for (let i = 0; i < m; i++) proba.push(...s.priors);
    return { predictions: new Array<number>(m).fill(s.majority), proba, width: s.priors.length };
  },
};

registerAlgorithm(dummyRegressor);
registerAlgorithm(dummyClassifier);
