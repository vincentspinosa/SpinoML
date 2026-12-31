/** The 18 model and refit charts against scikit-learn / statsmodels / scipy / PyTorch. */
import type { EngineExports } from "../../../../src/engine/types";
import { planExperimentSplits } from "../../../../src/evaluation/protocol";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { values } from "./charts.shared";
import { getRun, modelCase, type RunCtx, type Setup } from "./model.shared";

type AnyD = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
const S = (corpus: string, algo: string, target: string | undefined, protocol: Record<string, unknown>, params: Record<string, unknown> = {}, rows?: number, features?: string[]): Setup => ({ src: { corpus, ...(rows ? { rows } : {}) }, algo, ...(target ? { target } : {}), protocol, params, ...(features ? { features } : {}) });
const HO = (test = 0.25, seed = 1) => ({ kind: "holdout", test, seed });
const KF = (nFolds = 4, seed = 2) => ({ kind: "kfold", nFolds, seed });
const SKF = (nFolds = 4, seed = 3) => ({ kind: "stratified_kfold", nFolds, seed });
const NONE = { kind: "none" };
const LOG = { maxIter: 100000, tol: 1e-12 };
const flat = (m: number[][]) => m.flat();
const item = (kind: string, setups: Array<[Setup, Record<string, unknown>?, string?]>, edge: Array<[Setup, Record<string, unknown>?, string?]>, pick: (d: AnyD, c: RunCtx) => number[], extra?: (d: AnyD, c: RunCtx, ex: EngineExports) => Record<string, unknown>, tol?: number, columns?: (s: Setup) => string[]) => {
  const mk = ([s, o, n]: [Setup, Record<string, unknown>?, string?]) => modelCase<AnyD>(kind, n ?? (o && Object.keys(o).length ? JSON.stringify(o) : ""), s, { options: o ?? {}, ...(columns ? { columns: columns(s) } : {}) }, pick, extra, tol);
  return { cases: (): AnnexCase[] => setups.map(mk), edge: (): AnnexCase[] => [...edge, ...(EXTRA[kind] ?? [])].map(mk) };
};
// The evaluation set other than "auto" (the chart must be drawn from the rows it names),
// the metric option, and the bounds of the options.
const TVT_REG = S("diabetes", "linear_regression", "target", { kind: "train_val_test", seed: 4 });
const TVT_BIN = S("breast_cancer", "logistic_regression", "target", { kind: "train_val_test", seed: 4 }, LOG);
const evalSets = (s: Setup): Array<[Setup, Record<string, unknown>, string]> => [[s, { evalSet: "validation" }, "evaluation set: validation"], [s, { evalSet: "test" }, "evaluation set: test"]];
const EXTRA: Record<string, Array<[Setup, Record<string, unknown>?, string?]>> = {
  pred_vs_actual: evalSets(TVT_REG),
  residuals_vs_fitted: evalSets(TVT_REG),
  confusion: evalSets(TVT_BIN),
  roc: evalSets(TVT_BIN),
  pr: evalSets(TVT_BIN),
  reliability: evalSets(TVT_BIN).map(([s, o, n]) => [s, { ...o, bins: 5, strategy: "uniform" }, n]),
  threshold: evalSets(TVT_BIN),
  importances: [[S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { top: 1 }, "top 1 (the minimum)"], [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { top: 500 }, "top 500 (the maximum: every feature)"]],
  learning_curve: [[S("diabetes", "ridge", "target", KF(4), { alpha: 0.3 }), { metric: "mae" }, "metric MAE"]],
};

// Regression runs (evaluation rows: the hold-out test set, or out-of-fold predictions of a cross-validation).
const REG: Setup[] = [
  S("diabetes", "linear_regression", "target", HO()), S("diabetes", "ridge", "target", KF(), { alpha: 0.3 }), S("reg_medium", "linear_regression", "y", HO(0.3, 5), {}, 300),
  S("reg_small", "ridge", "y", KF(3)), S("iris", "ridge", "petal_width_cm", HO(), { alpha: 5 }, undefined, ["sepal_length_cm", "sepal_width_cm", "petal_length_cm"]), S("wine", "linear_regression", "alcohol", KF(5), {}, undefined, ["malic_acid", "ash", "magnesium", "hue", "proline"]),
  S("diabetes", "random_forest_regressor", "target", HO(0.2, 7), { nEstimators: 1, bootstrap: false, maxDepth: 4 }), S("breast_cancer", "ridge", "mean_area", { kind: "train_val_test", seed: 4 }, { alpha: 10 }, undefined, ["mean_radius", "mean_texture", "mean_smoothness"]),
  S("reg_medium", "ridge", "y", KF(5, 9), { alpha: 7 }, 250), S("edge_collinear", "ridge", "y", HO(), { alpha: 1 }),
];
// Classification runs with probabilities.
const CLF: Setup[] = [
  S("breast_cancer", "logistic_regression", "target", HO(), LOG), S("iris", "logistic_regression", "target", SKF(), LOG), S("wine", "logistic_regression", "target", HO(0.3, 2), { ...LOG, C: 0.1 }),
  S("bin_medium", "logistic_regression", "y", SKF(5), LOG, 400), S("multi_medium", "logistic_regression", "y", HO(), { ...LOG, C: 0.9 }, 400), S("bin_small", "logistic_regression", "y", SKF(3), { ...LOG, C: 0.1 }),
  S("edge_imbalance", "logistic_regression", "y", HO(0.3, 3), LOG, 500), S("multi_small", "logistic_regression", "y", SKF(3), LOG), S("iris", "random_forest_classifier", "target", HO(), { nEstimators: 1, bootstrap: false, maxDepth: 3 }), S("wine", "logistic_regression", "target", SKF(3, 5), { ...LOG, C: 0.5 }),
];
const BIN = CLF.filter((s) => ["breast_cancer", "bin_medium", "bin_small", "edge_imbalance"].includes(s.src.corpus)).concat([S("bin_medium", "logistic_regression", "y", HO(0.25, 11), { ...LOG, C: 0.1 }, 600), S("breast_cancer", "logistic_regression", "target", SKF(4, 8), { ...LOG, C: 1.1 }), S("edge_ties", "logistic_regression", "y", HO(0.3, 2), LOG), S("bin_small", "logistic_regression", "y", HO(0.4, 4), LOG), S("edge_imbalance", "logistic_regression", "y", SKF(5, 1), { ...LOG, C: 0.1 }, 800), S("breast_cancer", "random_forest_classifier", "target", HO(0.3, 5), { nEstimators: 1, bootstrap: false, maxDepth: 3 })]);
const OLS: Setup[] = [
  S("diabetes", "linear_regression", "target", HO()), S("diabetes", "linear_regression", "target", NONE), S("reg_medium", "linear_regression", "y", NONE, {}, 200), S("reg_small", "linear_regression", "y", NONE),
  S("wine", "linear_regression", "alcohol", NONE, {}, undefined, ["malic_acid", "ash", "magnesium", "hue"]), S("iris", "linear_regression", "petal_width_cm", NONE), S("breast_cancer", "linear_regression", "mean_area", HO(0.3, 3), {}, undefined, ["mean_radius", "mean_texture"]),
  S("diabetes", "linear_regression", "target", { kind: "train_val_test", seed: 6 }), S("reg_medium", "linear_regression", "y", HO(0.2, 8), {}, 500), S("edge_n_lt_p", "linear_regression", "y", NONE, {}, undefined, ["x1", "x2", "x3"]),
];
const regEval = (d: AnyD) => [...d.yTrue, ...d.predictions, ...d.residuals, ...(d.trend ? [...d.trend.x, ...d.trend.y] : []), 1];

// Metrics of a linear regression on a few columns.
const SESS: Array<[string, string, string[], number]> = [["diabetes", "target", ["bmi", "bp", "s5"], 1], ["diabetes", "target", ["age", "sex", "bmi", "s1", "s2"], 2], ["wine", "alcohol", ["malic_acid", "hue"], 3], ["reg_medium", "y", ["x1", "x2", "x3"], 4], ["reg_small", "y", ["x1", "x2", "x3", "x4"], 5], ["iris", "petal_width_cm", ["sepal_length_cm", "petal_length_cm"], 6], ["breast_cancer", "mean_area", ["mean_radius", "mean_texture"], 7], ["edge_collinear", "y", ["a", "b"], 8], ["clusters", "x3", ["x1", "x2"], 9], ["anomaly", "x5", ["x1", "x2", "x3"], 10], ["bin_medium", "x3", ["x1", "x2"], 11], ["multi_medium", "x3", ["x1", "x2"], 12]];
const metricBars = ([corpus, target, feats, seed]: [string, string, string[], number]): AnnexCase =>
  modelCase<AnyD>("metric_bars", "", S(corpus, "linear_regression", target, HO(0.2, seed), {}, undefined, feats), {}, (d) =>
    ["train", "test"].flatMap((p) => ["Mean absolute error", "Root mean squared error", "R²"].map((m) => (d.metrics as AnyD[]).find((x) => x.series === p && x.name === m)!.value as number)), (_d, c, ex) => {
    const [split] = planExperimentSplits(ex, c.input as never, c.config as never);
    return { train: split!.train, test: split!.test };
  }, 1e-9);

// Full-batch MLP runs (one step per epoch, no shuffling) and their initial weights for PyTorch.
const MLP: Array<[string, string, string[] | undefined, Record<string, unknown>, number?]> = [
  ["diabetes", "target", ["bmi", "bp", "s5"], { hiddenLayers: [6], epochs: 15, optimizer: "adam", learningRate: 0.01 }],
  ["reg_small", "y", undefined, { hiddenLayers: [5, 3], epochs: 20, optimizer: "sgd", learningRate: 0.001, momentum: 0.9 }],
  ["iris", "petal_width_cm", ["sepal_length_cm", "petal_length_cm"], { hiddenLayers: [4], epochs: 25, optimizer: "adam", learningRate: 0.05 }],
  ["breast_cancer", "target", ["mean_radius", "mean_texture", "mean_smoothness"], { hiddenLayers: [5], epochs: 12, optimizer: "adam", learningRate: 0.01 }],
  ["iris", "target", undefined, { hiddenLayers: [6], epochs: 15, optimizer: "adam", learningRate: 0.02 }],
  ["wine", "target", ["alcohol", "hue", "flavanoids"], { hiddenLayers: [5], epochs: 10, optimizer: "sgd", learningRate: 0.01, momentum: 0 }],
  ["reg_medium", "y", ["x1", "x2", "x3", "x4"], { hiddenLayers: [8], epochs: 10, optimizer: "adam", learningRate: 0.005 }, 200],
  ["bin_small", "y", undefined, { hiddenLayers: [3], epochs: 30, optimizer: "adam", learningRate: 0.1 }],
  ["multi_small", "y", undefined, { hiddenLayers: [6, 4], epochs: 20, optimizer: "sgd", learningRate: 0.05, momentum: 0.5 }],
  ["edge_collinear", "y", undefined, { hiddenLayers: [4], hiddenActivation: "tanh", epochs: 15, optimizer: "adam", learningRate: 0.02 }],
];
const ACT: Record<string, number> = { relu: 1, tanh: 4 };
function mlpSetup([corpus, target, feats, p, rows]: (typeof MLP)[number], init = false): Setup {
  const params = { ...p, batchSize: 100000, shuffle: false, seed: 5, ...(init ? { optimizer: "sgd", learningRate: 1e-300, momentum: 0, epochs: 1 } : {}) };
  return S(corpus, "mlp", target, NONE, params, rows, feats ? [...feats] : undefined);
}
const mlpCases = (list: typeof MLP): AnnexCase[] => list.map((m) => modelCase<AnyD>("loss_curve", "", mlpSetup(m), {}, (d) => d.loss, async (_d, c, ex) => {
  const p = m[3];
  const task = c.run.task;
  // Initial weights: the same run with one SGD step at lr 1e-300 (weights unchanged; the zero biases moved by
  // ~1e-300·g are put back to 0).
  const init = ((await getRun(ex, mlpSetup(m, true))).run.final.state.params as number[]).map((v) => (Math.abs(v) < 1e-200 ? 0 : v));
  return { init, train: { what: "train", widths: [c.run.featureNames.length, ...(p.hiddenLayers as number[]), task === "multiclass" ? c.run.labels!.length : 1], act: ACT[(p.hiddenActivation as string) ?? "relu"], task: task === "regression" ? 0 : task === "binary" ? 1 : 2, X: [], y: [], init, epochs: p.epochs, batch: 100000, opt: { name: p.optimizer, lr: p.learningRate, momentum: p.momentum ?? 0 } } };
}, 1e-9));

annexSuite({
  url: import.meta.url,
  component: "model",
  area: "chart",
  script: "visualization/charts_model.py",
  tol: 1e-12,
  timeout: 1_800_000,
  items: {
    pred_vs_actual: item("pred_vs_actual", REG.map((s) => [s]), [[S("edge_constant", "linear_regression", "y", HO(), {}, undefined, ["x"])]], regEval),
    residuals_vs_fitted: item("residuals_vs_fitted", REG.map((s, i) => [s, i % 3 === 2 ? { trend: false } : {}]), [[S("reg_small", "linear_regression", "y", HO(0.1, 1))]], regEval, undefined, 1e-10),
    coefficients: item("coefficients",
      [[OLS[1]!], [OLS[2]!, { includeIntercept: true }], [OLS[4]!], [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 })], [S("wine", "ridge", "proline", NONE, { alpha: 3 }, undefined, ["alcohol", "malic_acid", "magnesium"])], [S("diabetes", "lasso", "target", NONE, { alpha: 0.1, tol: 1e-12, maxIter: 1000000 })], [S("breast_cancer", "logistic_regression", "target", NONE, { ...LOG, C: 0.5 }, undefined, ["mean_radius", "mean_texture", "mean_smoothness"])], [S("iris", "logistic_regression", "target", NONE, LOG), { class: "1" }], [S("wine", "logistic_regression", "target", NONE, LOG, undefined, ["alcohol", "hue", "flavanoids"]), { class: "2" }], [S("reg_small", "ridge", "y", NONE, { alpha: 0.01 })]],
      [[S("edge_collinear", "ridge", "y", NONE, { alpha: 1 })]],
      (d) => [...d.values, ...(d.low ?? []), ...(d.high ?? []), 1], (d, c) => ({ names: d.names, ...xyRows(c) }), 1e-8),
    importances: item("importances",
      [[OLS[1]!], [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { top: 5 }], [S("wine", "ridge", "proline", NONE, { alpha: 3 }, undefined, ["alcohol", "malic_acid", "magnesium"])], [S("breast_cancer", "logistic_regression", "target", NONE, { ...LOG, C: 0.5 }, undefined, ["mean_radius", "mean_texture", "mean_smoothness"]), { source: "coefficients" }], [S("diabetes", "random_forest_regressor", "target", NONE, { nEstimators: 1, bootstrap: false, maxDepth: 3 }), { source: "model" }], [S("wine", "random_forest_classifier", "target", NONE, { nEstimators: 1, bootstrap: false, maxDepth: 4 }), { source: "model" }], [S("reg_medium", "random_forest_regressor", "y", NONE, { nEstimators: 1, bootstrap: false, maxDepth: 5 }, 300), { source: "model", top: 4 }], [S("breast_cancer", "random_forest_classifier", "target", NONE, { nEstimators: 1, bootstrap: false, maxDepth: 2 }), { source: "model" }], [S("reg_small", "linear_regression", "y", NONE)], [S("iris", "random_forest_classifier", "target", NONE, { nEstimators: 1, bootstrap: false, maxDepth: 3 }), { source: "model" }]],
      [[S("edge_constant", "ridge", "y", NONE, { alpha: 1 }, undefined, ["const", "x"])]],
      (d) => [...d.values, 1], (d, c) => ({ names: d.names, state: c.run.final.state, ...xyRows(c) }), 1e-8),
    confusion: item("confusion", CLF.map((s, i) => [s, { normalize: ["none", "true", "pred", "all"][i % 4] }]), [[S("bin_small", "logistic_regression", "y", HO(0.1, 3), { ...LOG, C: 0.1 })]], (d) => [...flat(d.counts), ...flat(d.shown), 1]),
    roc: item("roc", CLF.map((s) => [s]), [[S("bin_small", "logistic_regression", "y", HO(0.4, 1), { ...LOG, C: 10 })]], (d) => rocPick(d), undefined, 1e-12),
    pr: item("pr", CLF.map((s) => [s]), [[S("bin_small", "logistic_regression", "y", HO(0.4, 1), { ...LOG, C: 10 })]], (d) => [...d.curves.flatMap((k: AnyD) => [...k.curve.precision, ...k.curve.recall, ...k.curve.thresholds, ...k.curve.f1, k.curve.averagePrecision, k.prevalence]), 1]),
    reliability: item("reliability", CLF.filter((s) => s.algo !== "random_forest_classifier").map((s, i) => [s, { bins: [10, 5, 8, 20, 4, 10, 6][i], strategy: i % 2 ? "quantile" : "uniform" }] as [Setup, Record<string, unknown>]).concat([[S("bin_medium", "logistic_regression", "y", HO(0.25, 11), { ...LOG, C: 0.1 }, 600), { bins: 12 }], [S("breast_cancer", "logistic_regression", "target", SKF(4, 8), LOG), { strategy: "quantile" }], [S("iris", "logistic_regression", "target", HO(), { ...LOG, C: 0.1 }), {}]] as Array<[Setup, Record<string, unknown>]>), [[S("bin_small", "logistic_regression", "y", HO(0.4, 4), LOG), { bins: 2 }], [S("bin_medium", "random_forest_classifier", "y", HO(0.4, 4), { nEstimators: 20, seed: 1 }, 600), { bins: 10 }, "probabilities on the edges of the bars (0.05, 0.1, 0.15…)"]],
      (d) => [...d.curves.flatMap((k: AnyD) => [...k.probPred, ...k.probTrue, ...k.counts, ...k.edges]), ...d.hist, 1]),
    threshold: item("threshold", BIN.slice(0, 10).map((s) => [s]), [[S("bin_small", "logistic_regression", "y", HO(0.4, 1), { ...LOG, C: 10 })]], (d) => [...d.curve.precision, ...d.curve.recall, ...d.curve.thresholds, ...d.curve.f1, d.curve.averagePrecision, d.youden, d.bestF1.threshold, d.bestF1.f1, 1]),
    loss_curve: { cases: () => mlpCases(MLP), edge: () => mlpCases([["reg_small", "y", ["x1"], { hiddenLayers: [2], epochs: 3, optimizer: "adam", learningRate: 0.1 }]]) },
    cluster_scatter: item("cluster_scatter", [
      [S("iris", "kmeans", undefined, NONE, { nClusters: 3 }, undefined, ["sepal_length_cm", "petal_length_cm"])], [S("clusters", "kmeans", undefined, NONE, { nClusters: 4 }, undefined, ["x1", "x2", "x3"])], [S("wine", "kmeans", undefined, NONE, { nClusters: 3 }, undefined, ["alcohol", "hue"])], [S("anomaly", "kmeans", undefined, NONE, { nClusters: 3 }, 300, ["x1", "x2"])], [S("clusters", "kmeans", undefined, NONE, { nClusters: 4 }, 200, ["x1", "x2"])], [S("diabetes", "kmeans", undefined, NONE, { nClusters: 5 }, undefined, ["bmi", "s5"])], [S("reg_medium", "kmeans", undefined, HO(0.3, 2), { nClusters: 2 }, 300, ["x1", "x2"])], [S("breast_cancer", "kmeans", undefined, NONE, { nClusters: 2 }, undefined, ["mean_radius", "mean_texture"])], [S("multi_medium", "kmeans", undefined, NONE, { nClusters: 3 }, 300, ["x1", "x2"])], [S("iris", "kmeans", undefined, NONE, { nClusters: 3 }, undefined, ["sepal_width_cm", "petal_width_cm"])]],
      [[S("edge_duplicates", "kmeans", undefined, NONE, { nClusters: 2 }, undefined, ["a", "b"])]],
      (d) => d.points.flat(), (_d, c) => ({ x: values(c.ds.columns.find((k) => k.meta.name === c.run.featureNames[0])!), y: values(c.ds.columns.find((k) => k.meta.name === c.run.featureNames[1])!) }), 0, (s) => s.features!.slice(0, 2)),
    silhouette: item("silhouette", [
      [S("iris", "kmeans", undefined, NONE, { nClusters: 3 }, undefined, ["sepal_length_cm", "petal_length_cm"])], [S("clusters", "kmeans", undefined, NONE, { nClusters: 4 }, undefined, ["x1", "x2", "x3"])], [S("wine", "kmeans", undefined, NONE, { nClusters: 3 }, undefined, ["alcohol", "hue"])], [S("anomaly", "kmeans", undefined, NONE, { nClusters: 3 }, 300, ["x1", "x2"])], [S("clusters", "kmeans", undefined, NONE, { nClusters: 4 }, 200, ["x1", "x2"])], [S("diabetes", "kmeans", undefined, NONE, { nClusters: 5 }, undefined, ["bmi", "s5"])], [S("reg_medium", "kmeans", undefined, NONE, { nClusters: 2 }, 300, ["x1", "x2"])], [S("breast_cancer", "kmeans", undefined, NONE, { nClusters: 2 }, undefined, ["mean_radius", "mean_texture"])], [S("multi_medium", "kmeans", undefined, NONE, { nClusters: 6 }, 300, ["x1", "x2"])], [S("iris", "kmeans", undefined, NONE, { nClusters: 3 }, undefined, ["sepal_width_cm", "petal_width_cm"])]],
      [[S("edge_duplicates", "kmeans", undefined, NONE, { nClusters: 2 }, undefined, ["a", "b"])]],
      (d) => [...d.clusters.flatMap((k: AnyD) => k.values), d.mean, d.n], (_d, c) => ({ labels: c.run.final.diagnostics!.silhouette!.labels }), 1e-12),
    anomaly_scores: item("anomaly_scores", [
      [S("anomaly", "isolation_forest", undefined, NONE, {}, 500, ["x1", "x2", "x3", "x4", "x5"])], [S("iris", "isolation_forest", undefined, NONE, { nEstimators: 50 }, undefined, ["sepal_length_cm", "petal_length_cm"]), { bins: 10 }], [S("wine", "isolation_forest", undefined, NONE, { contamination: 0.1 }, undefined, ["alcohol", "hue", "proline"])], [S("diabetes", "isolation_forest", undefined, NONE, { nEstimators: 30 }), { bins: 25 }], [S("breast_cancer", "isolation_forest", undefined, HO(0.3, 1), {}, undefined, ["mean_radius", "mean_texture"])], [S("clusters", "isolation_forest", undefined, NONE, {}, undefined, ["x1", "x2", "x3"]), { bins: 60 }], [S("reg_medium", "isolation_forest", undefined, NONE, { maxSamples: 64 }, 400, ["x1", "x2"])], [S("multi_medium", "isolation_forest", undefined, NONE, { bootstrap: true }, 300, ["x1", "x2", "x3"])], [S("anomaly", "isolation_forest", undefined, HO(0.25, 3), { contamination: 0.05 }, 800, ["x1", "x2"]), { bins: 15 }], [S("reg_small", "isolation_forest", undefined, NONE, {}, undefined, ["x1", "x2", "x3", "x4"]), { bins: 5 }]],
      [[S("edge_duplicates", "isolation_forest", undefined, NONE, {}, undefined, ["a", "b"]), { bins: 2 }]],
      (d) => [...d.edges, ...d.counts[0], ...(d.marks.length ? [d.marks[0].x] : [])], (_d, c) => ({ offset: (c.run.final.introspection as AnyD).offset })),
    learning_curve: item("learning_curve", [
      [S("diabetes", "ridge", "target", KF(4), { alpha: 0.3 })], [S("iris", "logistic_regression", "target", SKF(5), LOG)], [S("wine", "logistic_regression", "target", SKF(3), { ...LOG, C: 0.1 }), { sizes: "0.2, 0.5, 1" }], [S("reg_medium", "ridge", "y", KF(3, 7), { alpha: 5 }, 300)], [S("breast_cancer", "logistic_regression", "target", SKF(4, 2), { ...LOG, C: 0.7 }), { sizes: "0.3, 0.6, 0.9" }], [S("reg_small", "linear_regression", "y", KF(3))], [S("bin_medium", "logistic_regression", "y", SKF(4), LOG, 300)], [S("multi_medium", "logistic_regression", "y", SKF(5), { ...LOG, C: 0.1 }, 400), { sizes: "0.05, 0.5" }], [S("diabetes", "linear_regression", "target", HO(0.3, 2))], [S("wine", "logistic_regression", "target", SKF(3, 4), { ...LOG, C: 0.5 }), { sizes: "1" }]],
      [[S("reg_small", "ridge", "y", KF(2)), { sizes: "0.01, 1" }]],
      (d) => d.lines.flatMap((l: AnyD) => [l.test?.mean ?? NaN, l.test?.std ?? NaN, l.test?.n ?? NaN, l.train?.mean ?? NaN, l.train?.std ?? NaN, l.train?.n ?? NaN]), (d) => ({ sizes: d.lines.map((l: AnyD) => l.x) }), 1e-9),
    pdp_ice: (() => {
      const P: Array<[Setup, Record<string, unknown>, string]> = [
      [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { gridResolution: 10, iceLines: 5 }, "bmi"], [S("diabetes", "linear_regression", "target", NONE), { gridResolution: 7 }, "s5"], [S("wine", "ridge", "proline", NONE, { alpha: 5 }, undefined, ["alcohol", "malic_acid", "magnesium"]), { gridResolution: 12, iceLines: 4 }, "alcohol"], [S("reg_medium", "ridge", "y", NONE, { alpha: 1 }, 200), { gridResolution: 20, centered: true }, "x2"], [S("breast_cancer", "logistic_regression", "target", NONE, LOG, undefined, ["mean_radius", "mean_texture"]), { gridResolution: 8, iceLines: 3 }, "mean_texture"], [S("iris", "logistic_regression", "target", NONE, LOG, undefined, ["sepal_length_cm", "petal_length_cm"]), { gridResolution: 6, class: "2" }, "petal_length_cm"], [S("iris", "logistic_regression", "target", NONE, { ...LOG, C: 0.1 }), { gridResolution: 5, class: "0" }, "sepal_width_cm"], [S("reg_small", "ridge", "y", NONE, { alpha: 3 }), { gridResolution: 100 }, "x3"], [S("bin_small", "logistic_regression", "y", NONE, { ...LOG, C: 0.5 }), { gridResolution: 9, lowerPercentile: 0.1, upperPercentile: 0.8 }, "x1"], [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { gridResolution: 5, lowerPercentile: 0, upperPercentile: 1 }, "age"]];
      const E: Array<[Setup, Record<string, unknown>, string]> = [[S("reg_small", "linear_regression", "y", NONE), { gridResolution: 2 }, "x1"],
        [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { gridResolution: 500, iceLines: 0 }, "bmi"], [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { gridResolution: 10, iceLines: 300 }, "bmi"],
        [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { gridResolution: 10, lowerPercentile: 0.5, upperPercentile: 0.6 }, "bp"]];
      const mk = ([st, o, col]: [Setup, Record<string, unknown>, string]) => modelCase<AnyD>("pdp_ice", `${col} ${JSON.stringify(o)}`, st, { columns: [col], options: o }, (d) => [...d.grid, ...d.average, ...d.ice.flat()], undefined, 1e-8);
      return { cases: () => P.map(mk), edge: () => E.map(mk) };
    })(),
    // Many starts on both sides (nInit 30, scikit-learn n_init 30): each k reaches the same best partition.
    elbow: item("elbow", [
      [S("clusters", "kmeans", undefined, NONE, { nClusters: 4, nInit: 30 }, undefined, ["x1", "x2", "x3"]), { kMax: 4 }], [S("clusters", "kmeans", undefined, NONE, { nClusters: 2, nInit: 30 }, 300, ["x1", "x2"]), { kMax: 3 }], [S("clusters", "kmeans", undefined, NONE, { nClusters: 3, nInit: 30 }, 200, ["x2", "x3"]), { kMax: 2 }], [S("iris", "kmeans", undefined, NONE, { nClusters: 2, nInit: 30 }, undefined, ["petal_length_cm", "petal_width_cm"]), { kMax: 3 }], [S("clusters", "kmeans", undefined, NONE, { nClusters: 3, nInit: 30 }, 400, ["x1", "x3"]), { kMax: 4 }], [S("wine", "kmeans", undefined, NONE, { nClusters: 2, nInit: 30 }, undefined, ["proline"]), { kMax: 2 }], [S("clusters", "kmeans", undefined, NONE, { nClusters: 2, nInit: 30 }, 300, ["x1", "x2"]), { kMax: 2 }], [S("iris", "kmeans", undefined, NONE, { nClusters: 2, nInit: 30 }, undefined, ["petal_width_cm"]), { kMax: 2 }], [S("iris", "kmeans", undefined, NONE, { nClusters: 1, nInit: 30 }, undefined, ["petal_length_cm"]), { kMax: 2 }], [S("diabetes", "kmeans", undefined, NONE, { nClusters: 2, nInit: 30 }, undefined, ["bmi"]), { kMax: 2 }]],
      [[S("edge_duplicates", "kmeans", undefined, NONE, { nClusters: 1, nInit: 30 }, undefined, ["a"]), { kMax: 2 }]],
      (d) => d.series.flatMap((s: AnyD) => s.values.map((v: number | null) => (v === null ? NaN : v))), undefined, 1e-9),
    metric_bars: { cases: () => SESS.map(metricBars), edge: () => [metricBars(["edge_collinear", "y", ["a", "b", "a_plus_b"], 2])] },
  },
});

function rocPick(d: AnyD): number[] { return [...d.curves.flatMap((k: AnyD) => [...k.curve.fpr, ...k.curve.tpr, ...k.curve.thresholds, k.curve.auc, k.prevalence]), 1]; }
/** The final model's training rows (X, y), for the coefficients. */
function xyRows(c: RunCtx): Record<string, unknown> { const ids = c.run.final.diagnostics?.rowIds; return ids ? { rows: ids.map((id) => c.ds.rowIds.indexOf(id)) } : {}; }
