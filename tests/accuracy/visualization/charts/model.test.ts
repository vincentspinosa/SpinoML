/** The 30 model and refit charts against scikit-learn / statsmodels / scipy / PyTorch (Proving scientific accuracy §3.7). */
import type { EngineExports } from "../../../../src/engine/types";
import { runLeakSafeSession, type SessionResult } from "../../../../src/training/session";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { column, dataset, nn, values } from "./charts.shared";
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
// Step 0 (Tests Completeness Scan): the evaluation set other than "auto" (the chart must be drawn from the rows it names),
// the metric option, and the bounds of the options.
const TVT_REG = S("diabetes", "linear_regression", "target", { kind: "train_val_test", seed: 4 });
const TVT_BIN = S("breast_cancer", "logistic_regression", "target", { kind: "train_val_test", seed: 4 }, LOG);
const evalSets = (s: Setup): Array<[Setup, Record<string, unknown>, string]> => [[s, { evalSet: "validation" }, "evaluation set: validation"], [s, { evalSet: "test" }, "evaluation set: test"]];
const EXTRA: Record<string, Array<[Setup, Record<string, unknown>?, string?]>> = {
  pred_vs_actual: evalSets(TVT_REG),
  residuals_vs_fitted: evalSets(TVT_REG),
  residual_qq: evalSets(TVT_REG),
  residual_hist: [...evalSets(TVT_REG).map(([s, o, n]) => [s, { ...o, bins: 10 }, n] as [Setup, Record<string, unknown>, string]), [S("diabetes", "ridge", "target", HO()), { bins: 200 }, "200 bins (the maximum)"]],
  confusion: evalSets(TVT_BIN),
  roc: evalSets(TVT_BIN),
  pr: evalSets(TVT_BIN),
  reliability: evalSets(TVT_BIN).map(([s, o, n]) => [s, { ...o, bins: 5, strategy: "uniform" }, n]),
  proba_hist: [...evalSets(TVT_BIN).map(([s, o, n]) => [s, { ...o, bins: 10 }, n] as [Setup, Record<string, unknown>, string]), [S("breast_cancer", "logistic_regression", "target", HO(), LOG), { bins: 100 }, "100 bins (the maximum)"]],
  threshold: evalSets(TVT_BIN),
  importances: [[S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { top: 1 }, "top 1 (the minimum)"], [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { top: 500 }, "top 500 (the maximum: every feature)"]],
  cv_folds: [[S("diabetes", "ridge", "target", KF(5), { alpha: 0.3 }), { metric: "mae" }, "metric MAE"], [S("iris", "logistic_regression", "target", SKF(5), LOG), { metric: "balanced_accuracy" }, "metric balanced accuracy"]],
  learning_curve: [[S("diabetes", "ridge", "target", KF(4), { alpha: 0.3 }), { metric: "mae" }, "metric MAE"]],
  validation_curve: [[S("diabetes", "ridge", "target", KF(4), { alpha: 0.3 }), { param: "alpha", values: "0.1, 1", metric: "mae" }, "metric MAE"]],
  biplot: [[S("wine", "pca", undefined, NONE), { maxArrows: 1 }, "1 arrow (the minimum)"], [S("wine", "pca", undefined, NONE), { maxArrows: 100 }, "100 arrows (the maximum: every feature)"]],
  regularization_path: [[S("reg_small", "ridge", "y", NONE, { alpha: 1 }), { points: 100, decades: 12 }, "100 points over 12 decades (the maximums)"]],
};

// Regression runs (evaluation rows: the hold-out test set, or out-of-fold predictions of a cross-validation).
const REG: Setup[] = [
  S("diabetes", "linear_regression", "target", HO()), S("diabetes", "ridge", "target", KF(), { alpha: 0.3 }), S("reg_medium", "linear_regression", "y", HO(0.3, 5), {}, 300),
  S("reg_small", "ridge", "y", KF(3)), S("iris", "knn_regressor", "petal_width_cm", HO(), {}, undefined, ["sepal_length_cm", "sepal_width_cm", "petal_length_cm"]), S("wine", "linear_regression", "alcohol", KF(5), {}, undefined, ["malic_acid", "ash", "magnesium", "hue", "proline"]),
  S("diabetes", "decision_tree_regressor", "target", HO(0.2, 7), { maxDepth: 4 }), S("breast_cancer", "ridge", "mean_area", { kind: "train_val_test", seed: 4 }, { alpha: 10 }, undefined, ["mean_radius", "mean_texture", "mean_smoothness"]),
  S("reg_medium", "knn_regressor", "y", KF(5, 9), { nNeighbors: 7 }, 250), S("edge_collinear", "ridge", "y", HO(), { alpha: 1 }),
];
// Classification runs with probabilities.
const CLF: Setup[] = [
  S("breast_cancer", "logistic_regression", "target", HO(), LOG), S("iris", "logistic_regression", "target", SKF(), LOG), S("wine", "gaussian_nb", "target", HO(0.3, 2)),
  S("bin_medium", "logistic_regression", "y", SKF(5), LOG, 400), S("multi_medium", "knn_classifier", "y", HO(), { nNeighbors: 9 }, 400), S("bin_small", "gaussian_nb", "y", SKF(3)),
  S("edge_imbalance", "logistic_regression", "y", HO(0.3, 3), LOG, 500), S("multi_small", "logistic_regression", "y", SKF(3), LOG), S("iris", "decision_tree_classifier", "target", HO(), { maxDepth: 3 }), S("wine", "knn_classifier", "target", SKF(3, 5)),
];
const BIN = CLF.filter((s) => ["breast_cancer", "bin_medium", "bin_small", "edge_imbalance"].includes(s.src.corpus)).concat([S("bin_medium", "gaussian_nb", "y", HO(0.25, 11), {}, 600), S("breast_cancer", "knn_classifier", "target", SKF(4, 8), { nNeighbors: 11 }), S("edge_ties", "logistic_regression", "y", HO(0.3, 2), LOG), S("bin_small", "logistic_regression", "y", HO(0.4, 4), LOG), S("edge_imbalance", "gaussian_nb", "y", SKF(5, 1), {}, 800), S("breast_cancer", "decision_tree_classifier", "target", HO(0.3, 5), { maxDepth: 3 })]);
const OLS: Setup[] = [
  S("diabetes", "linear_regression", "target", HO()), S("diabetes", "linear_regression", "target", NONE), S("reg_medium", "linear_regression", "y", NONE, {}, 200), S("reg_small", "linear_regression", "y", NONE),
  S("wine", "linear_regression", "alcohol", NONE, {}, undefined, ["malic_acid", "ash", "magnesium", "hue"]), S("iris", "linear_regression", "petal_width_cm", NONE), S("breast_cancer", "linear_regression", "mean_area", HO(0.3, 3), {}, undefined, ["mean_radius", "mean_texture"]),
  S("diabetes", "linear_regression", "target", { kind: "train_val_test", seed: 6 }), S("reg_medium", "linear_regression", "y", HO(0.2, 8), {}, 500), S("edge_n_lt_p", "linear_regression", "y", NONE, {}, undefined, ["x1", "x2", "x3"]),
];
const regEval = (d: AnyD) => [...d.yTrue, ...d.predictions, ...d.residuals, ...(d.trend ? [...d.trend.x, ...d.trend.y] : []), 1];

// Session charts (Train page): a linear regression session on a few columns.
const sessions = new Map<string, Promise<{ s: SessionResult; ds: Awaited<ReturnType<typeof dataset>> }>>();
function session(ex: EngineExports, corpus: string, target: string, feats: string[], seed: number) {
  const key = `${corpus}|${target}|${feats}|${seed}`;
  if (!sessions.has(key)) sessions.set(key, (async () => { const ds = await dataset({ corpus }); return { ds, s: await runLeakSafeSession(ex, ds, { algorithmId: "linear_regression", featureRefs: feats.map((f) => column(ds, f).meta.id), targetRef: column(ds, target).meta.id, seed: BigInt(seed) } as never) }; })());
  return sessions.get(key)!;
}
const SESS: Array<[string, string, string[], number]> = [["diabetes", "target", ["bmi", "bp", "s5"], 1], ["diabetes", "target", ["age", "sex", "bmi", "s1", "s2"], 2], ["wine", "alcohol", ["malic_acid", "hue"], 3], ["reg_medium", "y", ["x1", "x2", "x3"], 4], ["reg_small", "y", ["x1", "x2", "x3", "x4"], 5], ["iris", "petal_width_cm", ["sepal_length_cm", "petal_length_cm"], 6], ["breast_cancer", "mean_area", ["mean_radius", "mean_texture"], 7], ["edge_collinear", "y", ["a", "b"], 8], ["clusters", "x3", ["x1", "x2"], 9], ["anomaly", "x5", ["x1", "x2", "x3"], 10]];
function sessionCase(kind: "residual_vs_feature" | "metric_bars", [corpus, target, feats, seed]: [string, string, string[], number]): AnnexCase {
  let inp: Record<string, unknown> = {};
  return {
    name: `linear regression session on ${corpus} (${feats.join(", ")} → ${target}, seed ${seed})`, corpus, tol: 1e-9,
    get input() { return inp; },
    spino: async (ex: EngineExports) => {
      const { s, ds } = await session(ex, corpus, target, feats, seed);
      const { computeChartAsync } = await import("../../../../src/charts/registry");
      const d = (await computeChartAsync(kind, { exports: ex, dataset: ds, session: s }, { columns: kind === "residual_vs_feature" ? [feats[0]!] : [] })).data as AnyD;
      const part = (n: string) => s.split.partitions.find((p) => p.name === n)!.rowIndices;
      inp = { X: ds.rowIds.map((_, i) => feats.map((f) => nn(values(column(ds, f))[i] as number))), y: values(column(ds, target)), features: feats, extra: { train: part("train"), test: part("test"), feature: feats[0] } };
      if (kind === "residual_vs_feature") return [...d.feature, ...d.residual, ...d.rowIndices];
      const v = (p: string, m: string) => (d.metrics as AnyD[]).find((x) => x.series === p && x.name === m)!.value as number;
      return ["train", "test"].flatMap((p) => ["mae", "mse", "rmse", "r2"].map((m) => v(p, m)));
    },
  } as AnnexCase;
}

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
    residual_qq: item("residual_qq", REG.map((s) => [s]), [[S("edge_constant", "ridge", "y", HO(), {}, undefined, ["x"])]], (d) => [...d.theoretical, ...d.sample, d.line?.slope ?? NaN, d.line?.intercept ?? NaN, 1], undefined, 1e-11),
    residual_hist: item("residual_hist", REG.map((s, i) => [s, { bins: [30, 5, 12, 50, 2, 8, 20, 3, 40, 10][i] }]), [[S("reg_small", "ridge", "y", HO(0.1, 2)), { bins: 100 }]], (d) => [...d.edges, ...d.counts[0], 1]),
    scale_location: item("scale_location", OLS.map((s) => [s]), [[S("reg_small", "linear_regression", "y", NONE, {}, 7)]], (d) => [...d.fitted, ...d.studentized, ...d.leverage, ...d.cooks, ...d.root, ...(d.trend ? [...d.trend.x, ...d.trend.y] : []), d.nParams], (_d, c) => xyRows(c), 1e-9),
    residuals_vs_leverage: item("residuals_vs_leverage", OLS.map((s) => [s]), [[S("reg_small", "linear_regression", "y", NONE, {}, 7)]], (d) => [...d.fitted, ...d.studentized, ...d.leverage, ...d.cooks, d.nParams, ...d.contours.flatMap((k: AnyD) => (k.upper as number[][]).flat())], (_d, c) => xyRows(c), 1e-9),
    coefficients: item("coefficients",
      [[OLS[1]!], [OLS[2]!, { includeIntercept: true }], [OLS[4]!], [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 })], [S("wine", "ridge", "proline", NONE, { alpha: 3 }, undefined, ["alcohol", "malic_acid", "magnesium"])], [S("diabetes", "lasso", "target", NONE, { alpha: 0.1, tol: 1e-12, maxIter: 1000000 })], [S("breast_cancer", "logistic_regression", "target", NONE, { ...LOG, C: 0.5 }, undefined, ["mean_radius", "mean_texture", "mean_smoothness"])], [S("iris", "logistic_regression", "target", NONE, LOG), { class: "1" }], [S("wine", "logistic_regression", "target", NONE, LOG, undefined, ["alcohol", "hue", "flavanoids"]), { class: "2" }], [S("reg_small", "ridge", "y", NONE, { alpha: 0.01 })]],
      [[S("edge_collinear", "ridge", "y", NONE, { alpha: 1 })]],
      (d) => [...d.values, ...(d.low ?? []), ...(d.high ?? []), 1], (d, c) => ({ names: d.names, ...xyRows(c) }), 1e-8),
    importances: item("importances",
      [[OLS[1]!], [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { top: 5 }], [S("wine", "ridge", "proline", NONE, { alpha: 3 }, undefined, ["alcohol", "malic_acid", "magnesium"])], [S("breast_cancer", "logistic_regression", "target", NONE, { ...LOG, C: 0.5 }, undefined, ["mean_radius", "mean_texture", "mean_smoothness"]), { source: "coefficients" }], [S("diabetes", "decision_tree_regressor", "target", NONE, { maxDepth: 3 }), { source: "model" }], [S("wine", "decision_tree_classifier", "target", NONE, { maxDepth: 4 }), { source: "model" }], [S("reg_medium", "decision_tree_regressor", "y", NONE, { maxDepth: 5 }, 300), { source: "model", top: 4 }], [S("breast_cancer", "decision_tree_classifier", "target", NONE, { maxDepth: 2 }), { source: "model" }], [S("reg_small", "linear_regression", "y", NONE)], [S("iris", "decision_tree_classifier", "target", NONE, { maxDepth: 3 }), { source: "model" }]],
      [[S("edge_constant", "ridge", "y", NONE, { alpha: 1 }, undefined, ["const", "x"])]],
      (d) => [...d.values, 1], (d, c) => ({ names: d.names, state: c.run.final.state, ...xyRows(c) }), 1e-8),
    confusion: item("confusion", CLF.map((s, i) => [s, { normalize: ["none", "true", "pred", "all"][i % 4] }]), [[S("bin_small", "gaussian_nb", "y", HO(0.1, 3))]], (d) => [...flat(d.counts), ...flat(d.shown), 1]),
    roc: item("roc", CLF.map((s) => [s]), [[S("bin_small", "svc", "y", HO(0.4, 1))]], (d) => rocPick(d), undefined, 1e-12),
    pr: item("pr", CLF.map((s) => [s]), [[S("bin_small", "svc", "y", HO(0.4, 1))]], (d) => [...d.curves.flatMap((k: AnyD) => [...k.curve.precision, ...k.curve.recall, ...k.curve.thresholds, ...k.curve.f1, k.curve.averagePrecision, k.prevalence]), 1]),
    reliability: item("reliability", CLF.filter((s) => !["knn_classifier", "decision_tree_classifier"].includes(s.algo)).map((s, i) => [s, { bins: [10, 5, 8, 20, 4, 10, 6][i], strategy: i % 2 ? "quantile" : "uniform" }] as [Setup, Record<string, unknown>]).concat([[S("bin_medium", "gaussian_nb", "y", HO(0.25, 11), {}, 600), { bins: 12 }], [S("breast_cancer", "logistic_regression", "target", SKF(4, 8), LOG), { strategy: "quantile" }], [S("iris", "gaussian_nb", "target", HO()), {}]] as Array<[Setup, Record<string, unknown>]>), [[S("bin_small", "logistic_regression", "y", HO(0.4, 4), LOG), { bins: 2 }]],
      (d) => [...d.curves.flatMap((k: AnyD) => [...k.probPred, ...k.probTrue, ...k.counts, ...k.edges]), ...d.hist, 1]),
    proba_hist: item("proba_hist", CLF.filter((s) => s.algo !== "decision_tree_classifier").map((s, i) => [s, { bins: [20, 10, 5, 30, 15, 8, 20, 12, 25][i] }] as [Setup, Record<string, unknown>]).concat([[CLF[1]!, { class: "2" }]]), [[S("bin_small", "gaussian_nb", "y", HO(0.4, 4)), { bins: 2 }]],
      (d) => [...flat(d.counts), 1], (d, c) => ({ cls: d.title.match(/^P\((.*)\) by/) ? c.run.labels!.indexOf(d.title.match(/^P\((.*)\) by/)![1]) : 1 })),
    threshold: item("threshold", BIN.slice(0, 10).map((s) => [s]), [[S("bin_small", "svc", "y", HO(0.4, 1))]], (d) => [...d.curve.precision, ...d.curve.recall, ...d.curve.thresholds, ...d.curve.f1, d.curve.averagePrecision, d.youden, d.bestF1.threshold, d.bestF1.f1, 1]),
    cv_folds: item("cv_folds",
      [[S("diabetes", "ridge", "target", KF(5), { alpha: 0.3 })], [S("iris", "logistic_regression", "target", SKF(5), LOG)], [S("wine", "gaussian_nb", "target", SKF(3))], [S("reg_medium", "knn_regressor", "y", KF(4, 7), { nNeighbors: 5 }, 300)], [S("breast_cancer", "knn_classifier", "target", SKF(6, 2), { nNeighbors: 7 })], [S("reg_small", "linear_regression", "y", KF(3))], [S("bin_medium", "logistic_regression", "y", SKF(4), LOG, 300)], [S("multi_medium", "gaussian_nb", "y", SKF(5), {}, 400)], [S("diabetes", "lasso", "target", KF(4), { alpha: 0.2, tol: 1e-12, maxIter: 1000000 })], [S("wine", "knn_classifier", "target", { kind: "repeated_kfold", nFolds: 3, nRepeats: 2, seed: 4 })]],
      [[S("reg_small", "ridge", "y", KF(2))]],
      (d) => [...d.values.flat(), ...d.boxes.flatMap((b: AnyD) => [b.q1, b.q2, b.q3, b.low, b.high, ...b.outliers])], (d) => ({ metric: d.metric }), 1e-9),
    loss_curve: { cases: () => mlpCases(MLP), edge: () => mlpCases([["reg_small", "y", ["x1"], { hiddenLayers: [2], epochs: 3, optimizer: "adam", learningRate: 0.1 }]]) },
    scree: item("scree",
      [[S("wine", "pca", undefined, NONE)], [S("iris", "pca", undefined, NONE, {}, undefined, ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"])], [S("diabetes", "pca", undefined, NONE, { nComponents: "integer", k: 4 })], [S("breast_cancer", "pca", undefined, NONE)], [S("reg_medium", "pca", undefined, NONE, {}, 300)], [S("digits", "pca", undefined, NONE, { nComponents: "integer", k: 10 }, 400)], [S("clusters", "pca", undefined, NONE, {}, undefined, ["x1", "x2", "x3"])], [S("anomaly", "pca", undefined, NONE, {}, undefined, ["x1", "x2", "x3", "x4", "x5"])], [S("multi_medium", "pca", undefined, NONE, { nComponents: "integer", k: 3 }, 500)], [S("edge_collinear", "pca", undefined, NONE)]],
      [[S("edge_constant", "pca", undefined, NONE, {}, undefined, ["const", "x", "y"])]],
      (d) => [...d.ratio, ...d.cumulative], (d) => ({ k: d.ratio.length }), 1e-10),
    biplot: item("biplot",
      [[S("wine", "pca", undefined, NONE)], [S("iris", "pca", undefined, NONE, {}, undefined, ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"])], [S("diabetes", "pca", undefined, NONE, { nComponents: "integer", k: 4 }), { maxArrows: 5 }], [S("breast_cancer", "pca", undefined, NONE, { nComponents: "integer", k: 3 })], [S("reg_medium", "pca", undefined, NONE, {}, 300)], [S("clusters", "pca", undefined, NONE, {}, undefined, ["x1", "x2", "x3"])], [S("anomaly", "pca", undefined, NONE, {}, 300, ["x1", "x2", "x3", "x4", "x5"]), { maxArrows: 2 }], [S("multi_medium", "pca", undefined, NONE, { nComponents: "integer", k: 3 }, 500)], [S("bin_medium", "pca", undefined, NONE, {}, 300, ["x1", "x2", "x3", "x4"])], [S("multi_small", "pca", undefined, NONE, {}, undefined, ["x1", "x2", "x3", "x4"])]],
      [[S("reg_small", "pca", undefined, NONE, {}, 3, ["x1", "x2"])]],
      (d) => [...d.scores.flat(), ...d.arrows.flatMap((a: AnyD) => [a.x, a.y]), ...(d.ratio ?? []), 1], (d, c) => ({ names: d.arrows.map((a: AnyD) => a.name), k: (c.run.final.introspection as AnyD).explainedVarianceRatio.length }), 1e-9),
    cluster_scatter: item("cluster_scatter", [
      [S("iris", "kmeans", undefined, NONE, { nClusters: 3 }, undefined, ["sepal_length_cm", "petal_length_cm"])], [S("clusters", "kmeans", undefined, NONE, { nClusters: 4 }, undefined, ["x1", "x2", "x3"])], [S("wine", "gaussian_mixture", undefined, NONE, { nComponents: 3 }, undefined, ["alcohol", "hue"])], [S("anomaly", "dbscan", undefined, NONE, { eps: 0.5, minSamples: 5 }, 300, ["x1", "x2"])], [S("clusters", "agglomerative", undefined, NONE, { nClusters: 4 }, 200, ["x1", "x2"])], [S("diabetes", "kmeans", undefined, NONE, { nClusters: 5 }, undefined, ["bmi", "s5"])], [S("reg_medium", "kmeans", undefined, HO(0.3, 2), { nClusters: 2 }, 300, ["x1", "x2"])], [S("breast_cancer", "gaussian_mixture", undefined, NONE, { nComponents: 2 }, undefined, ["mean_radius", "mean_texture"])], [S("multi_medium", "dbscan", undefined, NONE, { eps: 0.8, minSamples: 4 }, 300, ["x1", "x2"])], [S("iris", "agglomerative", undefined, NONE, { nClusters: 3, linkage: "average" }, undefined, ["sepal_width_cm", "petal_width_cm"])]],
      [[S("edge_duplicates", "kmeans", undefined, NONE, { nClusters: 2 }, undefined, ["a", "b"])]],
      (d) => d.points.flat(), (_d, c) => ({ x: values(c.ds.columns.find((k) => k.meta.name === c.run.featureNames[0])!), y: values(c.ds.columns.find((k) => k.meta.name === c.run.featureNames[1])!) }), 0, (s) => s.features!.slice(0, 2)),
    silhouette: item("silhouette", [
      [S("iris", "kmeans", undefined, NONE, { nClusters: 3 }, undefined, ["sepal_length_cm", "petal_length_cm"])], [S("clusters", "kmeans", undefined, NONE, { nClusters: 4 }, undefined, ["x1", "x2", "x3"])], [S("wine", "gaussian_mixture", undefined, NONE, { nComponents: 3 }, undefined, ["alcohol", "hue"])], [S("anomaly", "kmeans", undefined, NONE, { nClusters: 3 }, 300, ["x1", "x2"])], [S("clusters", "agglomerative", undefined, NONE, { nClusters: 4 }, 200, ["x1", "x2"])], [S("diabetes", "kmeans", undefined, NONE, { nClusters: 5 }, undefined, ["bmi", "s5"])], [S("reg_medium", "kmeans", undefined, NONE, { nClusters: 2 }, 300, ["x1", "x2"])], [S("breast_cancer", "gaussian_mixture", undefined, NONE, { nComponents: 2 }, undefined, ["mean_radius", "mean_texture"])], [S("multi_medium", "agglomerative", undefined, NONE, { nClusters: 6, linkage: "complete" }, 300, ["x1", "x2"])], [S("iris", "agglomerative", undefined, NONE, { nClusters: 3, linkage: "average" }, undefined, ["sepal_width_cm", "petal_width_cm"])]],
      [[S("edge_duplicates", "kmeans", undefined, NONE, { nClusters: 2 }, undefined, ["a", "b"])]],
      (d) => [...d.clusters.flatMap((k: AnyD) => k.values), d.mean, d.n], (_d, c) => ({ labels: c.run.final.diagnostics!.silhouette!.labels }), 1e-12),
    anomaly_scores: item("anomaly_scores", [
      [S("anomaly", "isolation_forest", undefined, NONE, {}, 500, ["x1", "x2", "x3", "x4", "x5"])], [S("iris", "isolation_forest", undefined, NONE, { nEstimators: 50 }, undefined, ["sepal_length_cm", "petal_length_cm"]), { bins: 10 }], [S("wine", "isolation_forest", undefined, NONE, { contamination: 0.1 }, undefined, ["alcohol", "hue", "proline"])], [S("diabetes", "isolation_forest", undefined, NONE, { nEstimators: 30 }), { bins: 25 }], [S("breast_cancer", "isolation_forest", undefined, HO(0.3, 1), {}, undefined, ["mean_radius", "mean_texture"])], [S("clusters", "isolation_forest", undefined, NONE, {}, undefined, ["x1", "x2", "x3"]), { bins: 60 }], [S("reg_medium", "isolation_forest", undefined, NONE, { maxSamples: 64 }, 400, ["x1", "x2"])], [S("multi_medium", "isolation_forest", undefined, NONE, { bootstrap: true }, 300, ["x1", "x2", "x3"])], [S("anomaly", "isolation_forest", undefined, HO(0.25, 3), { contamination: 0.05 }, 800, ["x1", "x2"]), { bins: 15 }], [S("reg_small", "isolation_forest", undefined, NONE, {}, undefined, ["x1", "x2", "x3", "x4"]), { bins: 5 }]],
      [[S("edge_duplicates", "isolation_forest", undefined, NONE, {}, undefined, ["a", "b"]), { bins: 2 }]],
      (d) => [...d.edges, ...d.counts[0], ...(d.marks.length ? [d.marks[0].x] : [])], (_d, c) => ({ offset: (c.run.final.introspection as AnyD).offset })),
    staged_curve: item("staged_curve", [
      [S("diabetes", "gradient_boosting_regressor", "target", HO(), { nEstimators: 20 })], [S("reg_medium", "gradient_boosting_regressor", "y", HO(0.3, 2), { nEstimators: 15, learningRate: 0.3, maxDepth: 2 }, 300)], [S("reg_small", "gradient_boosting_regressor", "y", HO(0.3, 3), { nEstimators: 10, maxDepth: 1 })], [S("wine", "gradient_boosting_regressor", "alcohol", HO(0.2, 4), { nEstimators: 25 }, undefined, ["malic_acid", "hue", "proline"])], [S("breast_cancer", "gradient_boosting_classifier", "target", HO(0.25, 5), { nEstimators: 15 }, undefined, ["mean_radius", "mean_texture", "mean_smoothness"])], [S("bin_small", "gradient_boosting_classifier", "y", HO(0.4, 6), { nEstimators: 8, maxDepth: 2 })], [S("iris", "gradient_boosting_classifier", "target", HO(0.3, 7), { nEstimators: 10 })], [S("bin_medium", "gradient_boosting_classifier", "y", HO(0.25, 8), { nEstimators: 12, learningRate: 0.2 }, 400)], [S("diabetes", "gradient_boosting_regressor", "target", HO(0.4, 9), { nEstimators: 30, learningRate: 0.05, maxDepth: 4 })], [S("wine", "gradient_boosting_classifier", "target", HO(0.3, 10), { nEstimators: 10, maxDepth: 2 }, undefined, ["alcohol", "hue", "flavanoids"])]],
      [[S("reg_small", "gradient_boosting_regressor", "y", HO(0.1, 1), { nEstimators: 1 })]],
      (d) => [...d.sets.find((s: AnyD) => s.name !== "train").values, d.best.stage, d.best.value], (_d, c) => ({ state: c.run.final.state }), 1e-12),
    learning_curve: item("learning_curve", [
      [S("diabetes", "ridge", "target", KF(4), { alpha: 0.3 })], [S("iris", "logistic_regression", "target", SKF(5), LOG)], [S("wine", "gaussian_nb", "target", SKF(3)), { sizes: "0.2, 0.5, 1" }], [S("reg_medium", "knn_regressor", "y", KF(3, 7), { nNeighbors: 5 }, 300)], [S("breast_cancer", "knn_classifier", "target", SKF(4, 2), { nNeighbors: 7 }), { sizes: "0.3, 0.6, 0.9" }], [S("reg_small", "linear_regression", "y", KF(3))], [S("bin_medium", "logistic_regression", "y", SKF(4), LOG, 300)], [S("multi_medium", "gaussian_nb", "y", SKF(5), {}, 400), { sizes: "0.05, 0.5" }], [S("diabetes", "linear_regression", "target", HO(0.3, 2))], [S("wine", "knn_classifier", "target", SKF(3, 4)), { sizes: "1" }]],
      [[S("reg_small", "ridge", "y", KF(2)), { sizes: "0.01, 1" }]],
      (d) => d.lines.flatMap((l: AnyD) => [l.test?.mean ?? NaN, l.test?.std ?? NaN, l.test?.n ?? NaN, l.train?.mean ?? NaN, l.train?.std ?? NaN, l.train?.n ?? NaN]), (d) => ({ sizes: d.lines.map((l: AnyD) => l.x) }), 1e-9),
    validation_curve: item("validation_curve", [
      [S("diabetes", "ridge", "target", KF(4), { alpha: 0.3 }), { param: "alpha", values: "0.01, 0.1, 1, 10" }], [S("iris", "logistic_regression", "target", SKF(5), LOG), { param: "C", values: "0.01, 1, 100" }], [S("wine", "gaussian_nb", "target", SKF(3)), { param: "varSmoothing", values: "1e-9, 1e-3, 0.1" }], [S("reg_medium", "knn_regressor", "y", KF(3, 7), {}, 300), { param: "nNeighbors", values: "1, 3, 9, 27" }], [S("breast_cancer", "knn_classifier", "target", SKF(4, 2)), { param: "nNeighbors", values: "1, 5, 15" }], [S("reg_small", "ridge", "y", KF(3)), { param: "alpha" }], [S("bin_medium", "logistic_regression", "y", SKF(4), LOG, 300), { param: "C", values: "0.001, 0.1" }], [S("multi_medium", "knn_classifier", "y", SKF(5), {}, 400), { param: "nNeighbors", values: "2, 4" }], [S("diabetes", "lasso", "target", KF(3), { alpha: 0.1, tol: 1e-12, maxIter: 1000000 }), { param: "alpha", values: "0.01, 0.1, 1" }], [S("wine", "ridge", "proline", HO(0.3, 2), { alpha: 1 }, undefined, ["alcohol", "magnesium"]), { param: "alpha", values: "0.1, 10, 1000" }]],
      [[S("reg_small", "ridge", "y", KF(2)), { param: "alpha", values: "1" }]],
      (d) => d.lines.flatMap((l: AnyD) => [l.test?.mean ?? NaN, l.test?.std ?? NaN, l.test?.n ?? NaN, l.train?.mean ?? NaN, l.train?.std ?? NaN, l.train?.n ?? NaN]), (d, c) => ({ values: d.lines.map((l: AnyD) => l.x) }), 1e-9),
    regularization_path: item("regularization_path", [
      [S("diabetes", "ridge", "target", KF(3), { alpha: 1 }), { points: 9 }], [S("diabetes", "lasso", "target", NONE, { alpha: 0.1, tol: 1e-12, maxIter: 1000000 }), { points: 7 }], [S("wine", "ridge", "proline", NONE, { alpha: 3 }, undefined, ["alcohol", "malic_acid", "magnesium"]), { points: 5, decades: 8 }], [S("reg_medium", "lasso", "y", NONE, { alpha: 0.05, tol: 1e-12, maxIter: 1000000 }, 300), { points: 6 }], [S("breast_cancer", "logistic_regression", "target", NONE, { ...LOG, C: 1 }, undefined, ["mean_radius", "mean_texture"]), { points: 5 }], [S("iris", "logistic_regression", "target", NONE, LOG, undefined, ["sepal_length_cm", "petal_length_cm"]), { points: 4, class: "1" }], [S("reg_small", "ridge", "y", NONE, { alpha: 0.1 }), { points: 11, decades: 6 }], [S("diabetes", "elastic_net", "target", NONE, { alpha: 0.1, l1Ratio: 0.3, tol: 1e-12, maxIter: 1000000 }), { points: 5 }], [S("edge_collinear", "ridge", "y", NONE, { alpha: 1 }), { points: 5 }], [S("bin_small", "logistic_regression", "y", NONE, { ...LOG, C: 0.3 }), { points: 6 }]],
      [[S("reg_small", "ridge", "y", NONE, { alpha: 1 }), { points: 3, decades: 1 }]],
      (d) => [...d.grid, ...d.coef.flat().map((v: number | null) => (v === null ? NaN : v))], undefined, 1e-7),
    pdp_ice: (() => {
      const P: Array<[Setup, Record<string, unknown>, string]> = [
      [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { gridResolution: 10, iceLines: 5 }, "bmi"], [S("diabetes", "linear_regression", "target", NONE), { gridResolution: 7 }, "s5"], [S("wine", "knn_regressor", "proline", NONE, {}, undefined, ["alcohol", "malic_acid", "magnesium"]), { gridResolution: 12, iceLines: 4 }, "alcohol"], [S("reg_medium", "ridge", "y", NONE, { alpha: 1 }, 200), { gridResolution: 20, centered: true }, "x2"], [S("breast_cancer", "logistic_regression", "target", NONE, LOG, undefined, ["mean_radius", "mean_texture"]), { gridResolution: 8, iceLines: 3 }, "mean_texture"], [S("iris", "logistic_regression", "target", NONE, LOG, undefined, ["sepal_length_cm", "petal_length_cm"]), { gridResolution: 6, class: "2" }, "petal_length_cm"], [S("iris", "gaussian_nb", "target", NONE), { gridResolution: 5, class: "0" }, "sepal_width_cm"], [S("reg_small", "knn_regressor", "y", NONE, { nNeighbors: 3 }), { gridResolution: 100 }, "x3"], [S("bin_small", "knn_classifier", "y", NONE, { nNeighbors: 5 }), { gridResolution: 9, lowerPercentile: 0.1, upperPercentile: 0.8 }, "x1"], [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { gridResolution: 5, lowerPercentile: 0, upperPercentile: 1 }, "age"]];
      const E: Array<[Setup, Record<string, unknown>, string]> = [[S("reg_small", "linear_regression", "y", NONE), { gridResolution: 2 }, "x1"],
        [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { gridResolution: 500, iceLines: 0 }, "bmi"], [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { gridResolution: 10, iceLines: 300 }, "bmi"],
        [S("diabetes", "ridge", "target", NONE, { alpha: 0.5 }), { gridResolution: 10, lowerPercentile: 0.5, upperPercentile: 0.6 }, "bp"]];
      const mk = ([st, o, col]: [Setup, Record<string, unknown>, string]) => modelCase<AnyD>("pdp_ice", `${col} ${JSON.stringify(o)}`, st, { columns: [col], options: o }, (d) => [...d.grid, ...d.average, ...d.ice.flat()], undefined, 1e-8);
      return { cases: () => P.map(mk), edge: () => E.map(mk) };
    })(),
    // Many starts on both sides (nInit 30, scikit-learn n_init 30): each k reaches the same best partition.
    elbow: item("elbow", [
      [S("clusters", "kmeans", undefined, NONE, { nClusters: 4, nInit: 30 }, undefined, ["x1", "x2", "x3"]), { kMax: 4 }], [S("clusters", "kmeans", undefined, NONE, { nClusters: 2, nInit: 30 }, 300, ["x1", "x2"]), { kMax: 3 }], [S("clusters", "kmeans", undefined, NONE, { nClusters: 3, nInit: 30 }, 200, ["x2", "x3"]), { kMax: 2 }], [S("iris", "kmeans", undefined, NONE, { nClusters: 2, nInit: 30 }, undefined, ["petal_length_cm", "petal_width_cm"]), { kMax: 3 }], [S("clusters", "kmeans", undefined, NONE, { nClusters: 3, nInit: 30 }, 400, ["x1", "x3"]), { kMax: 4 }], [S("wine", "kmeans", undefined, NONE, { nClusters: 2, nInit: 30 }, undefined, ["proline"]), { kMax: 2 }], [S("clusters", "gaussian_mixture", undefined, NONE, { nComponents: 2, nInit: 30, tol: 1e-12, maxIter: 10000 }, 300, ["x1", "x2"]), { kMax: 2 }], [S("iris", "gaussian_mixture", undefined, NONE, { nComponents: 2, nInit: 30, tol: 1e-12, maxIter: 10000 }, undefined, ["petal_width_cm"]), { kMax: 2 }], [S("iris", "gaussian_mixture", undefined, NONE, { nComponents: 1, nInit: 30, tol: 1e-12, maxIter: 10000 }, undefined, ["petal_length_cm"]), { kMax: 2 }], [S("diabetes", "kmeans", undefined, NONE, { nClusters: 2, nInit: 30 }, undefined, ["bmi"]), { kMax: 2 }]],
      [[S("edge_duplicates", "kmeans", undefined, NONE, { nClusters: 1, nInit: 30 }, undefined, ["a"]), { kMax: 2 }]],
      (d) => d.series.flatMap((s: AnyD) => s.values.map((v: number | null) => (v === null ? NaN : v))), undefined, 1e-9),
    model_dendrogram: item("model_dendrogram", [
      [S("anomaly", "agglomerative", undefined, NONE, { nClusters: 3 }, 150, ["x1", "x2"])], [S("wine", "agglomerative", undefined, NONE, { nClusters: 3, linkage: "average" }, undefined, ["alcohol", "malic_acid", "hue"])], [S("reg_medium", "agglomerative", undefined, NONE, { nClusters: 2, linkage: "complete" }, 150, ["x1", "x2", "x3"])], [S("multi_medium", "agglomerative", undefined, NONE, { nClusters: 5, linkage: "single" }, 120, ["x1", "x2", "x3"])], [S("breast_cancer", "agglomerative", undefined, NONE, { nClusters: 2 }, 180, ["mean_radius", "mean_texture"])], [S("clusters", "agglomerative", undefined, NONE, { nClusters: 4, linkage: "average" }, 200, ["x1", "x2"])], [S("diabetes", "agglomerative", undefined, NONE, { nClusters: 6 }, 150, ["bmi", "bp", "s5"])], [S("reg_small", "agglomerative", undefined, NONE, { nClusters: 3, linkage: "complete" }, undefined, ["x1", "x2", "x3", "x4"])], [S("anomaly", "agglomerative", undefined, NONE, { nClusters: 8, linkage: "average" }, 100, ["x3", "x4", "x5"])], [S("wine", "agglomerative", undefined, NONE, { nClusters: 4 }, undefined, ["ash", "hue"])]],
      [[S("reg_small", "agglomerative", undefined, NONE, { nClusters: 1 }, 2, ["x1"])]],
      (d) => {
        const m: number[][] = [];
        for (let k = 0; k < d.segments.length; k += 3) { const l = d.segments[k] as number[], r = d.segments[k + 2] as number[]; const [p, q] = l[0]! <= r[0]! ? [l, r] : [r, l]; m.push([l[3]!, p[0]!, q[0]!, p[1]!, q[1]!]); }
        m.sort((a, b) => Math.round(a[0]! * 1e9) / 1e9 - Math.round(b[0]! * 1e9) / 1e9 || a[1]! - b[1]! || a[2]! - b[2]!);
        return [...m.flat(), d.cut ?? NaN];
      }, (d) => ({ leafOrder: d.leafOrder }), 1e-10),
    residual_vs_feature: { cases: () => SESS.map((x) => sessionCase("residual_vs_feature", x)), edge: () => [sessionCase("residual_vs_feature", ["edge_constant", "y", ["x", "near_const"], 1])] },
    metric_bars: { cases: () => SESS.map((x) => sessionCase("metric_bars", x)), edge: () => [sessionCase("metric_bars", ["edge_collinear", "y", ["a", "b", "a_plus_b"], 2])] },
  },
});

function rocPick(d: AnyD): number[] { return [...d.curves.flatMap((k: AnyD) => [...k.curve.fpr, ...k.curve.tpr, ...k.curve.thresholds, k.curve.auc, k.prevalence]), 1]; }
/** The final model's training rows (X, y) for OLS influence and coefficients. */
function xyRows(c: RunCtx): Record<string, unknown> { const ids = c.run.final.diagnostics?.rowIds; return ids ? { rows: ids.map((id) => c.ds.rowIds.indexOf(id)) } : {}; }
