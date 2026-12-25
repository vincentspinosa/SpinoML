/** Clustering, anomaly detection and decomposition. */
import { FACTORY_KMEANS, fitKMeans, predictKMeans, type KMeansFitResult } from "../../engine/kmeans-api";
import { FACTORY_DBSCAN, fitDbscan } from "../../engine/dbscan-api";
import { FACTORY_AGGLOMERATIVE, fitAgglomerative } from "../../engine/agglomerative-api";
import { FACTORY_GMM, fitGmm, predictGmm, type GmmFitResult } from "../../engine/gmm-api";
import { FACTORY_IFOREST, fitIsolationForest, scoreIsolationForest, type IForestFitResult } from "../../engine/iforest-api";
import { fitPca, transformPca, type PcaComponentsSpec, type PcaFitResult } from "../../engine/pca-api";
import { informationCriteria } from "../../engine/introspect-api";
import { fitStandard, transformCenterScale } from "../../engine/preprocess-api";
import { cophenetCorrelation, type AgglomerativeMetric } from "../../engine/agglomerative-api";
import type { EngineExports } from "../../engine/types";
import { apiMean } from "../../preprocessing/ops/agg-wasm";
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
    { name: "nInit", type: "int", default: null, nullable: true, min: 1, doc: "Runs with different seeds (empty = auto: 1 with k-means++, 10 with random)." },
    { name: "maxIter", type: "int", default: FACTORY_KMEANS.maxIter, min: 1 },
    { name: "tol", type: "number", default: FACTORY_KMEANS.tol, min: 0 },
    SEED,
  ],
  supports: { sampleWeight: false, classWeight: false, proba: false, decision: false, predictsNewData: true },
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

interface LabelState {
  kind: "dbscan" | "agglomerative";
  labels: number[];
  nFeatures: number;
  nTrain: number;
  coreSampleMask?: boolean[];
  nCoreSamples?: number;
  distances?: number[];
  /** Absorb-merges (survivor, absorbed), for the dendrogram chart. */
  children?: number[];
  cophenetic?: number;
}

const noNewRows = (name: string) => () => {
  throw new Error(`${name} has no prediction for new rows (as in scikit-learn): evaluate it on the rows it was fitted on.`);
};

const dbscan: AlgorithmSpec<LabelState> = {
  id: "dbscan",
  version: 1,
  label: "DBSCAN",
  family: "clustering",
  needsTarget: false,
  doc: { summary: "Density-based clusters: core rows have at least minSamples neighbours within eps; rows reachable from no core row are noise (label −1).", reference: "sklearn.cluster.DBSCAN" },
  params: [
    { name: "eps", type: "number", default: FACTORY_DBSCAN.eps, min: 0, exclusiveMin: true, basic: true },
    { name: "minSamples", type: "int", default: FACTORY_DBSCAN.minSamples, min: 1, basic: true },
    { name: "metric", type: "enum", default: FACTORY_DBSCAN.metric, choices: ["euclidean", "manhattan", "minkowski"] },
    { name: "p", type: "number", default: FACTORY_DBSCAN.p, min: 1, dependsOn: { name: "metric", values: ["minkowski"] } },
  ],
  supports: { sampleWeight: false, classWeight: false, proba: false, decision: false, predictsNewData: false },
  scaleSensitive: true,
  stateKinds: ["dbscan"],
  fit(ex, d, p) {
    const fit = fitDbscan(ex, d.X, d.nFeatures, { eps: p.eps as number, minSamples: p.minSamples as number, metric: p.metric as "euclidean" | "manhattan" | "minkowski", p: p.p as number });
    const labels = fit.labels.map(Number);
    return { state: { kind: "dbscan", labels, nFeatures: d.nFeatures, nTrain: d.nRows, coreSampleMask: fit.coreSampleMask, nCoreSamples: fit.nCoreSamples }, converged: null, trainOutput: { predictions: labels } };
  },
  predict: noNewRows("DBSCAN"),
  introspect(ex, s) {
    const noise = s.labels.map((l) => (l < 0 ? 1 : 0));
    return {
      nClusters: new Set(s.labels.filter((l) => l >= 0)).size,
      nCoreSamples: s.nCoreSamples ?? null,
      noiseCount: noise.reduce((a: number, b) => a + b, 0),
      noiseShare: s.labels.length ? apiMean(ex, noise) : null,
    };
  },
};

const agglomerative: AlgorithmSpec<LabelState> = {
  id: "agglomerative",
  version: 1,
  label: "Agglomerative clustering",
  family: "clustering",
  needsTarget: false,
  doc: { summary: "Bottom-up merging of the two closest clusters (Ward, complete, average or single linkage) until nClusters remain or the distance threshold is reached.", reference: "sklearn.cluster.AgglomerativeClustering" },
  params: [
    { name: "nClusters", type: "int", default: FACTORY_AGGLOMERATIVE.nClusters, min: 1, nullable: true, basic: true, doc: "Empty when a distance threshold is given." },
    { name: "linkage", type: "enum", default: FACTORY_AGGLOMERATIVE.linkage, choices: ["ward", "complete", "average", "single"], basic: true },
    { name: "metric", type: "enum", default: "euclidean", choices: ["euclidean", "manhattan", "cosine"], dependsOn: { name: "linkage", values: ["complete", "average", "single"] }, doc: "Ward always uses Euclidean distances." },
    { name: "cophenetic", type: "bool", default: false, doc: "Report the cophenetic correlation of the full hierarchy (refits the whole tree; O(n²) memory)." },
    { name: "distanceThreshold", type: "number", default: null, nullable: true, min: 0 },
    { name: "connectivity", type: "enum", default: FACTORY_AGGLOMERATIVE.connectivity, choices: ["none", "kneighbors"] },
    { name: "nNeighbors", type: "int", default: FACTORY_AGGLOMERATIVE.nNeighbors, min: 1, dependsOn: { name: "connectivity", values: ["kneighbors"] } },
  ],
  supports: { sampleWeight: false, classWeight: false, proba: false, decision: false, predictsNewData: false },
  scaleSensitive: true,
  stateKinds: ["agglomerative"],
  fit(ex, d, p) {
    const thr = p.distanceThreshold as number | null;
    const nc = p.nClusters as number | null;
    if ((thr === null) === (nc === null)) throw new Error("Give exactly one of nClusters and distanceThreshold.");
    if (nc !== null && nc > d.nRows) throw new Error(`nClusters (${nc}) exceeds the number of rows (${d.nRows}).`);
    const fit = fitAgglomerative(ex, d.X, d.nFeatures, {
      nClusters: nc,
      linkage: p.linkage as "ward" | "complete" | "average" | "single",
      distanceThreshold: thr,
      connectivity: p.connectivity as "none" | "kneighbors",
      nNeighbors: p.nNeighbors as number,
      returnTree: true,
      metric: (p.linkage === "ward" ? "euclidean" : p.metric) as AgglomerativeMetric,
    });
    const labels = fit.labels.map(Number);
    // The dendrogram needs the whole tree: a fit stopped at nClusters only has the first n − k merges.
    const tree = nc !== null && p.connectivity === "none" && d.nRows >= 2 ? fitAgglomerative(ex, d.X, d.nFeatures, { nClusters: null, distanceThreshold: Infinity, linkage: p.linkage as "ward" | "complete" | "average" | "single", connectivity: "none", returnTree: true, metric: (p.linkage === "ward" ? "euclidean" : p.metric) as AgglomerativeMetric }) : fit;
    const coph = p.cophenetic && p.connectivity === "none" && d.nRows >= 3 ? cophenetCorrelation(ex, d.X, d.nFeatures, { linkage: p.linkage as "ward", metric: (p.linkage === "ward" ? "euclidean" : p.metric) as AgglomerativeMetric }) : undefined;
    return { state: { kind: "agglomerative", labels, nFeatures: d.nFeatures, nTrain: d.nRows, distances: tree.distances, ...(tree.children?.length ? { children: tree.children } : {}), ...(coph !== undefined ? { cophenetic: coph } : {}) }, converged: null, trainOutput: { predictions: labels } };
  },
  predict: noNewRows("Agglomerative clustering"),
  introspect: (_ex, s) => ({ nClusters: new Set(s.labels).size, mergeDistances: s.distances ?? null, copheneticCorrelation: s.cophenetic ?? null }),
};

type GmmState = GmmFitResult & { kind: "gmm" };

function gmmParamCount(s: GmmFitResult): number {
  const k = s.nComponents;
  const d = s.nFeatures;
  const cov = s.covarianceType === "full" ? (k * d * (d + 1)) / 2 : s.covarianceType === "tied" ? (d * (d + 1)) / 2 : s.covarianceType === "diag" ? k * d : k;
  return cov + k * d + k - 1;
}

const gmm: AlgorithmSpec<GmmState & { nTrain?: number }> = {
  id: "gaussian_mixture",
  version: 1,
  label: "Gaussian mixture",
  family: "clustering",
  needsTarget: false,
  doc: { summary: "Mixture of k Gaussians fitted by expectation–maximization; each row gets membership probabilities.", reference: "sklearn.mixture.GaussianMixture" },
  params: [
    { name: "nComponents", type: "int", default: 2, min: 1, basic: true, doc: "scikit-learn's default is 1; SpinoML starts at 2 components." },
    { name: "covarianceType", type: "enum", default: FACTORY_GMM.covarianceType, choices: ["full", "tied", "diag", "spherical"], basic: true },
    { name: "tol", type: "number", default: FACTORY_GMM.tol, min: 0, exclusiveMin: true },
    { name: "regCovar", type: "number", default: FACTORY_GMM.regCovar, min: 0 },
    { name: "maxIter", type: "int", default: FACTORY_GMM.maxIter, min: 1 },
    { name: "nInit", type: "int", default: FACTORY_GMM.nInit, min: 1 },
    { name: "initParams", type: "enum", default: FACTORY_GMM.initParams, choices: ["kmeans", "random"] },
    SEED,
  ],
  supports: { sampleWeight: false, classWeight: false, proba: true, decision: false, predictsNewData: true },
  scaleSensitive: true,
  stateKinds: ["gmm"],
  fit(ex, d, p) {
    const k = p.nComponents as number;
    if (k > d.nRows) throw new Error(`nComponents (${k}) exceeds the number of rows (${d.nRows}).`);
    const fit = fitGmm(ex, d.X, d.nFeatures, {
      nComponents: k,
      covarianceType: p.covarianceType as "full" | "tied" | "diag" | "spherical",
      tol: p.tol as number,
      regCovar: p.regCovar as number,
      maxIter: p.maxIter as number,
      nInit: p.nInit as number,
      initParams: p.initParams as "kmeans" | "random",
      seed: seed(p),
    });
    const { responsibilities: _r, ...rest } = fit;
    return {
      state: { kind: "gmm", ...rest, responsibilities: [], nTrain: d.nRows },
      converged: fit.converged,
      nIter: fit.nIter,
      ...(fit.converged ? {} : { warnings: ["EM reached maxIter before the lower bound converged."] }),
    };
  },
  predict(ex, s, X) {
    const r = predictGmm(ex, X, s);
    return { predictions: r.labels, proba: r.proba, width: s.nComponents };
  },
  introspect(ex, s, names) {
    const k = gmmParamCount(s);
    const ic = s.nTrain ? informationCriteria(ex, s.lowerBound, s.nTrain, k) : null;
    return {
      weights: s.weights,
      means: Array.from({ length: s.nComponents }, (_, c) => Object.fromEntries(names.map((n, j) => [n, s.means[c * s.nFeatures + j]]))),
      covariances: s.covariances,
      covarianceType: s.covarianceType,
      lowerBound: s.lowerBound,
      nParameters: k,
      aic: ic?.aic ?? null,
      bic: ic?.bic ?? null,
      icNote: "AIC / BIC from the lower bound at the last EM step (scikit-learn's aic(X) / bic(X) re-score X, which differs slightly).",
      nIter: s.nIter,
      converged: s.converged,
    };
  },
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
    { name: "maxSamples", type: "number", default: null, nullable: true, min: 0, exclusiveMin: true, doc: "Rows per tree: ≤ 1 fraction, > 1 count; empty = auto (min(256, n))." },
    { name: "contamination", type: "number", default: null, nullable: true, min: 0, exclusiveMin: true, max: 0.5, basic: true, doc: "Expected share of outliers (sets the threshold); empty = auto (offset −0.5)." },
    { name: "bootstrap", type: "bool", default: FACTORY_IFOREST.bootstrap },
    { name: "maxFeatures", type: "number", default: 1, min: 0, exclusiveMin: true, doc: "Features drawn per tree: ≤ 1 fraction, > 1 count (1 = all)." },
    SEED,
  ],
  supports: { sampleWeight: false, classWeight: false, proba: false, decision: true, predictsNewData: true },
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

type PcaState = PcaFitResult & { kind: "pca"; whiten?: boolean; scaling?: { mean: number[]; scale: number[] } };

/** Column standardization (population std, constant columns scale 1 — sklearn StandardScaler). */
function standardize(ex: EngineExports, X: number[], p: number, scaling?: { mean: number[]; scale: number[] }): { X: number[]; scaling: { mean: number[]; scale: number[] } } {
  const m = X.length / p;
  const out = new Array<number>(X.length);
  const mean: number[] = [];
  const scale: number[] = [];
  for (let j = 0; j < p; j++) {
    const col = Array.from({ length: m }, (_, i) => X[i * p + j]!);
    const ok = col.map(() => true);
    let mu: number;
    let sd: number;
    if (scaling) {
      mu = scaling.mean[j]!;
      sd = scaling.scale[j]!;
    } else {
      const f = fitStandard(ex, col, ok);
      mu = f.params[0]!;
      sd = f.constant || !(f.params[1]! > 0) ? 1 : f.params[1]!;
    }
    mean.push(mu);
    scale.push(sd);
    const t = transformCenterScale(ex, col, ok, mu, sd).values;
    for (let i = 0; i < m; i++) out[i * p + j] = t[i]!;
  }
  return { X: out, scaling: { mean, scale } };
}

const pca: AlgorithmSpec<PcaState> = {
  id: "pca",
  version: 1,
  label: "Principal component analysis",
  family: "decomposition",
  needsTarget: false,
  doc: { summary: "Orthogonal directions of maximal variance (centred data, full SVD with scikit-learn's sign convention).", reference: "sklearn.decomposition.PCA(svd_solver='full')" },
  params: [
    { name: "nComponents", type: "enum", default: "all", choices: ["all", "integer", "variance_fraction", "mle"], basic: true },
    { name: "k", type: "int", default: 2, min: 1, dependsOn: { name: "nComponents", values: ["integer"] }, basic: true },
    { name: "fraction", type: "number", default: 0.95, min: 0, exclusiveMin: true, max: 1, exclusiveMax: true, dependsOn: { name: "nComponents", values: ["variance_fraction"] } },
    { name: "standardize", type: "bool", default: false, basic: true, doc: "Divide each feature by its standard deviation first (PCA on the correlation matrix): use when units differ." },
    { name: "whiten", type: "bool", default: false, doc: "Scale component scores to unit variance." },
  ],
  supports: { sampleWeight: false, classWeight: false, proba: false, decision: false, predictsNewData: true },
  scaleSensitive: false,
  stateKinds: ["pca"],
  fit(ex, d, p) {
    const spec: PcaComponentsSpec =
      p.nComponents === "integer" ? { mode: "integer", k: Math.min(p.k as number, d.nFeatures, d.nRows) } : p.nComponents === "variance_fraction" ? { mode: "variance_fraction", fraction: p.fraction as number } : p.nComponents === "mle" ? { mode: "mle" } : { mode: "all" };
    const st = p.standardize ? standardize(ex, d.X, d.nFeatures) : null;
    return { state: { kind: "pca", ...fitPca(ex, st ? st.X : d.X, d.nFeatures, spec), whiten: p.whiten as boolean, ...(st ? { scaling: st.scaling } : {}) }, converged: null };
  },
  predict(ex, s, X) {
    const Xs = s.scaling ? standardize(ex, X, s.nFeatures, s.scaling).X : X;
    const z = transformPca(ex, Xs, s, s.whiten ?? false);
    const k = s.nComponents;
    const m = X.length / s.nFeatures;
    return { predictions: Array.from({ length: m }, (_, i) => (k ? z[i * k]! : 0)), components: z, width: k };
  },
  introspect: (_ex, s, names) => ({
    nComponents: s.nComponents,
    loadings: Array.from({ length: s.nComponents }, (_, c) => Object.fromEntries(names.map((n, j) => [n, s.components[c * s.nFeatures + j]]))),
    explainedVariance: s.explainedVariance,
    explainedVarianceRatio: s.explainedVarianceRatio,
    singularValues: s.singularValues,
    noiseVariance: s.noiseVariance,
    mean: s.mean,
  }),
};

registerAlgorithm(kmeans);
registerAlgorithm(dbscan);
registerAlgorithm(agglomerative);
registerAlgorithm(gmm);
registerAlgorithm(iforest);
registerAlgorithm(pca);
