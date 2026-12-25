/** k-nearest neighbours and Gaussian naive Bayes. */
import { FACTORY_KNN, knnClassifyPredict, knnRegressPredict, type KnnAlgorithm, type KnnMetric } from "../../engine/knn-api";
import { FACTORY_GNB, fitGaussianNb, predictGaussianNb, type GnbFitResult } from "../../engine/gnb-api";
import type { ParamSpec, ParamValues } from "../../core/params";
import type { AlgorithmSpec } from "../registry";
import { registerAlgorithm } from "../registry";

const KNN_PARAMS: ParamSpec[] = [
  { name: "nNeighbors", type: "int", default: FACTORY_KNN.nNeighbors, min: 1, basic: true },
  { name: "weights", type: "enum", default: FACTORY_KNN.weights, choices: ["uniform", "distance"], basic: true, doc: "distance: closer neighbours count more (1/d)." },
  { name: "metric", type: "enum", default: "minkowski", choices: ["minkowski", "euclidean", "manhattan", "chebyshev", "cosine"], doc: "cosine: 1 − cosine similarity (brute-force search)." },
  { name: "p", type: "number", default: FACTORY_KNN.p, min: 1, dependsOn: { name: "metric", values: ["minkowski"] }, doc: "1 = Manhattan, 2 = Euclidean." },
  { name: "algorithm", type: "enum", default: FACTORY_KNN.algorithm, choices: ["brute", "kd_tree", "ball_tree", "auto"], doc: "Search structure; results are identical, only speed differs." },
  { name: "leafSize", type: "int", default: FACTORY_KNN.leafSize, min: 1, dependsOn: { name: "algorithm", values: ["kd_tree", "ball_tree", "auto"] } },
];

const knnOpts = (p: ParamValues) => ({
  nNeighbors: p.nNeighbors as number,
  weights: p.weights as "uniform" | "distance",
  metric: p.metric as KnnMetric,
  p: p.p as number,
  algorithm: p.algorithm as KnnAlgorithm,
  leafSize: p.leafSize as number,
});

interface KnnState {
  kind: "knn_regressor" | "knn_clf";
  Xtrain: number[];
  yTrain: number[];
  nFeatures: number;
  nClasses?: number;
  labels?: number[];
  options?: ReturnType<typeof knnOpts>;
}

const tooFew = (k: number, n: number) => {
  if (k > n) throw new Error(`nNeighbors (${k}) exceeds the number of training rows (${n}).`);
};

const knnReg: AlgorithmSpec<KnnState> = {
  id: "knn_regressor",
  version: 1,
  label: "k-nearest neighbours regression",
  family: "regression",
  needsTarget: true,
  doc: { summary: "Predict the (weighted) mean target of the k closest training rows. Stores the training data.", reference: "sklearn.neighbors.KNeighborsRegressor" },
  params: KNN_PARAMS,
  supports: { sampleWeight: false, classWeight: false, proba: false, decision: false, predictsNewData: true },
  scaleSensitive: true,
  stateKinds: ["knn_regressor"],
  fit(_ex, d, p) {
    tooFew(p.nNeighbors as number, d.nRows);
    return { state: { kind: "knn_regressor", Xtrain: d.X, yTrain: d.y!, nFeatures: d.nFeatures, options: knnOpts(p) }, converged: null };
  },
  predict: (ex, s, X) => ({ predictions: knnRegressPredict(ex, s.Xtrain, s.yTrain, s.nFeatures, X, s.options ?? {}) }),
};

const knnClf: AlgorithmSpec<KnnState> = {
  id: "knn_classifier",
  version: 1,
  label: "k-nearest neighbours classification",
  family: "classification",
  needsTarget: true,
  doc: { summary: "Majority (or distance-weighted) vote of the k closest training rows; probabilities are the vote fractions.", reference: "sklearn.neighbors.KNeighborsClassifier" },
  params: KNN_PARAMS,
  supports: { sampleWeight: false, classWeight: false, proba: true, decision: false, predictsNewData: true },
  scaleSensitive: true,
  stateKinds: ["knn_clf"],
  fit(_ex, d, p) {
    tooFew(p.nNeighbors as number, d.nRows);
    return { state: { kind: "knn_clf", Xtrain: d.X, yTrain: d.y!, nFeatures: d.nFeatures, nClasses: d.nClasses!, options: knnOpts(p) }, converged: null };
  },
  predict(ex, s, X) {
    const r = knnClassifyPredict(ex, s.Xtrain, s.yTrain, s.nFeatures, s.nClasses!, X, s.options ?? {});
    return { predictions: r.pred, proba: r.probabilities, width: s.nClasses! };
  },
};

type GnbState = GnbFitResult & { kind: "gnb"; labels?: number[] };

const gnb: AlgorithmSpec<GnbState> = {
  id: "gaussian_nb",
  version: 1,
  label: "Gaussian naive Bayes",
  family: "classification",
  needsTarget: true,
  doc: { summary: "Each feature is normal within each class and features are independent given the class; variances get var_smoothing × the largest feature variance added.", reference: "sklearn.naive_bayes.GaussianNB" },
  params: [
    { name: "varSmoothing", type: "number", default: FACTORY_GNB.varSmoothing, min: 0 },
    { name: "priors", type: "list", items: "number", default: null, nullable: true, doc: "Class priors in class order (empty = class frequencies)." },
  ],
  supports: { sampleWeight: true, classWeight: false, proba: true, decision: false, predictsNewData: true },
  scaleSensitive: false,
  stateKinds: ["gnb"],
  fit(ex, d, p) {
    if (p.priors !== null && p.priors !== undefined && (p.priors as number[]).length !== d.nClasses) throw new Error(`priors: one prior per class is needed (${d.nClasses} classes, ${(p.priors as number[]).length} given).`);
    const fit = fitGaussianNb(ex, d.X, d.y!, d.nFeatures, d.nClasses!, {
      varSmoothing: p.varSmoothing as number,
      priors: (p.priors as number[] | null) ?? null,
      ...(d.sampleWeights ? { sampleWeights: d.sampleWeights } : {}),
    });
    // A variance of 0 (a feature constant within a class, with no smoothing) makes the likelihood undefined.
    if (fit.variance.some((v) => !(v > 0))) throw new Error("A feature is constant within a class and the smoothing adds nothing: its variance is 0. Use var_smoothing > 0, or remove the constant feature.");
    return { state: { kind: "gnb", ...fit }, converged: null };
  },
  predict(ex, s, X) {
    const r = predictGaussianNb(ex, X, s);
    return { predictions: r.pred, proba: r.probabilities, width: s.nClasses };
  },
  introspect: (_ex, s, names) => ({
    classMeans: Array.from({ length: s.nClasses }, (_, c) => Object.fromEntries(names.map((n, j) => [n, s.theta[c * s.nFeatures + j]]))),
    classVariances: Array.from({ length: s.nClasses }, (_, c) => Object.fromEntries(names.map((n, j) => [n, s.variance[c * s.nFeatures + j]]))),
    priors: s.priors,
    classCount: s.classCount,
  }),
};

registerAlgorithm(knnReg);
registerAlgorithm(knnClf);
registerAlgorithm(gnb);
