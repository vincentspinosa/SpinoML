/** Clustering and anomaly detection. */
import { FACTORY_KMEANS, fitKMeans, predictKMeans, type KMeansFitResult } from "../../engine/kmeans-api";
import { FACTORY_IFOREST, fitIsolationForest, scoreIsolationForest, type IForestFitResult } from "../../engine/iforest-api";
import type { EngineExports } from "../../engine/types";
import type { AlgorithmSpec } from "../registry";
import { registerAlgorithm } from "../registry";
import { SEED, seed } from "./common";

type KMeansState = KMeansFitResult & { kind: "kmeans" };

const kmeans: AlgorithmSpec<KMeansState> = {
  id: "kmeans",
  version: 1,
  label: "K-Means",
  family: "clustering",
  needsTarget: false,
  doc: { summary: "Partition rows into k clusters minimizing within-cluster squared distances (Lloyd iterations, k-means++ seeding, best of n_init runs).", reference: "sklearn.cluster.KMeans(algorithm='lloyd')" },
  params: [
    { name: "nClusters", type: "int", default: FACTORY_KMEANS.nClusters, min: 1, basic: true },
    { name: "init", type: "enum", default: FACTORY_KMEANS.init, choices: ["k-means++", "random"] },
    { name: "nInit", type: "int", default: null, nullable: true, min: 1, doc: "Number of starts: the best result is kept. By default 1 (10 with init: \"random\"), as in scikit-learn. 10 is slower, and finds better groups on some data." },
    { name: "maxIter", type: "int", default: FACTORY_KMEANS.maxIter, min: 1 },
    { name: "tol", type: "number", default: FACTORY_KMEANS.tol, min: 0 },
    SEED,
  ],
  supports: { sampleWeight: false, classWeight: false, proba: false, decision: false },
  scaleSensitive: true,
  stateKinds: ["kmeans"],
  fit(ex, d, p) {
    const k = p.nClusters as number;
    if (k > d.nRows) throw new Error(`nClusters (${k}) exceeds the number of rows (${d.nRows}).`);
    const fit = fitKMeans(ex, d.X, d.nFeatures, {
      nClusters: k,
      init: p.init as "k-means++" | "random",
      nInit: (p.nInit as number | null) ?? "auto",
      maxIter: p.maxIter as number,
      tol: p.tol as number,
      seed: seed(p),
    });
    const converged = fit.nIter < (p.maxIter as number);
    return { state: { kind: "kmeans", ...fit }, converged, nIter: fit.nIter, trainOutput: { predictions: fit.labels }, ...(converged ? {} : { warnings: ["K-Means reached maxIter."] }) };
  },
  predict: (ex, s, X) => ({ predictions: predictKMeans(ex, X, s) }),
  introspect: (_ex, s, names) => ({
    centers: Array.from({ length: s.nClusters }, (_, c) => Object.fromEntries(names.map((n, j) => [n, s.centers[c * s.nFeatures + j]]))),
    inertia: s.inertia,
    nIter: s.nIter,
  }),
};

type IForestState = IForestFitResult & { kind: "iforest" };

const iforest: AlgorithmSpec<IForestState> = {
  id: "isolation_forest",
  version: 1,
  label: "Isolation Forest",
  family: "anomaly",
  needsTarget: false,
  doc: { summary: "Random trees isolate rows; rows isolated in few splits are anomalies. Scores: higher = more abnormal (−score_samples); label −1 = outlier.", reference: "sklearn.ensemble.IsolationForest" },
  params: [
    { name: "nEstimators", type: "int", default: FACTORY_IFOREST.nEstimators, min: 1, basic: true },
    { name: "maxSamples", type: "number", default: null, nullable: true, min: 0, exclusiveMin: true, doc: "Rows drawn for each tree: a share up to 1, a number above 1. null: 256, or all of them when there are fewer." },
    { name: "contamination", type: "number", default: null, nullable: true, min: 0, exclusiveMin: true, max: 0.5, basic: true, doc: "The share of unusual rows you expect: it sets the limit. null: the limit of the original method (a score of 0.5)." },
    { name: "bootstrap", type: "bool", default: FACTORY_IFOREST.bootstrap },
    { name: "maxFeatures", type: "number", default: 1, min: 0, exclusiveMin: true, doc: "The columns drawn for each tree: a share up to 1, a number above 1. 1: all of them." },
    SEED,
  ],
  supports: { sampleWeight: false, classWeight: false, proba: false, decision: true },
  scaleSensitive: false,
  stateKinds: ["iforest"],
  fit(ex, d, p) {
    const fit = fitIsolationForest(ex, d.X, d.nFeatures, {
      nEstimators: p.nEstimators as number,
      maxSamples: (p.maxSamples as number | null) ?? "auto",
      contamination: (p.contamination as number | null) ?? "auto",
      bootstrap: p.bootstrap as boolean,
      seed: seed(p),
      ...((p.maxFeatures as number) !== 1 ? { maxFeatures: p.maxFeatures as number } : {}),
    });
    const { scores: _s, predictions: _p, ...rest } = fit;
    return { state: { kind: "iforest", ...rest, scores: [], predictions: [] }, converged: null };
  },
  predict(ex, s, X) {
    const r = scoreIsolationForest(ex, X, s);
    return { predictions: r.predictions, scores: r.scores.map((v) => -v), decision: r.decision };
  },
  introspect: (_ex, s) => ({ offset: s.offset, maxSamples: s.maxSamples, nEstimators: s.nEstimators, note: "Outlier when score_samples < offset, i.e. anomaly score > −offset." }),
};

registerAlgorithm(kmeans);
registerAlgorithm(iforest);
