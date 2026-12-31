/** Random forests and gradient boosting. */
import type { ParamSpec, ParamValues } from "../../core/params";
import {
  FACTORY_RF_CLF,
  FACTORY_RF_REG,
  fitRandomForest,
  predictRandomForest,
  type ForestFitResult,
  type TreeCriterion,
} from "../../engine/cart-api";
import { FACTORY_GB_CLF, FACTORY_GB_REG, fitGbmClassifier, fitGbmRegressor, gbmDecision, predictGbmClassifier, predictGbmRegressor, type GbmClfFitResult, type GbmRegFitResult, type GbmRegLoss } from "../../engine/gbm-api";
import { treeImportances } from "../../engine/introspect-api";
import type { AlgorithmSpec } from "../registry";
import { registerAlgorithm } from "../registry";
import { CLASS_WEIGHT, MAX_FEATURES, SEED, classWeightOf, maxFeaturesOf, seed } from "./common";

const named = (names: string[], v: number[] | null) => (v ? Object.fromEntries(names.map((n, j) => [n, v[j]])) : null);
const IMPORTANCE_NOTE = "Mean decrease in impurity on the training data (biased toward high-cardinality features; prefer permutation importance on held-out data). When two features split a node identically, the first one gets the credit (scikit-learn picks one at random).";

function forestParams(clf: boolean): ParamSpec[] {
  const F = clf ? FACTORY_RF_CLF : FACTORY_RF_REG;
  return [
    { name: "nEstimators", type: "int", default: F.nEstimators, min: 1, basic: true },
    { name: "criterion", type: "enum", default: F.criterion, choices: clf ? ["gini", "entropy"] : ["squared_error", "absolute_error", "poisson"], basic: true },
    { name: "maxDepth", type: "int", default: null, nullable: true, min: 1, basic: true, doc: "Largest number of successive splits in a tree. null: no limit." },
    { name: "minSamplesSplit", type: "int", default: F.minSamplesSplit, min: 2 },
    { name: "minSamplesLeaf", type: "int", default: F.minSamplesLeaf, min: 1, basic: true },
    { name: "minImpurityDecrease", type: "number", default: F.minImpurityDecrease, min: 0 },
    { name: "maxLeafNodes", type: "int", default: null, nullable: true, min: 2, doc: "Largest number of final groups in a tree: the best splits are made first. null: no limit." },
    { name: "minWeightFractionLeaf", type: "number", default: 0, min: 0, max: 0.5, doc: "Each final group holds at least this share of the total weight of the rows." },
    ...MAX_FEATURES(clf ? "sqrt" : "all"),
    { name: "splitter", type: "enum", default: "best", choices: ["best", "random"] },
    { name: "ccpAlpha", type: "number", default: F.ccpAlpha, min: 0, doc: "How much a tree is cut after its growth: larger values give smaller trees. 0: not cut." },
    { name: "bootstrap", type: "bool", default: true },
    { name: "oobScore", type: "bool", default: false, dependsOn: { name: "bootstrap", values: [true] }, doc: "Also measure each row with the trees that did not see it (R² or accuracy)." },
    { name: "maxSamples", type: "number", default: null, nullable: true, min: 0, exclusiveMin: true, dependsOn: { name: "bootstrap", values: [true] }, doc: "Rows drawn for each tree: a share up to 1, a number above 1. null: as many as there are." },
    ...(clf ? [{ ...CLASS_WEIGHT, choices: ["none", "balanced", "balanced_subsample"], doc: "balanced_subsample: class weights recomputed on each tree's bootstrap sample." }] : []),
    SEED,
  ];
}

function treeOpts(p: ParamValues) {
  return {
    criterion: p.criterion as TreeCriterion,
    splitter: p.splitter as "best" | "random",
    maxDepth: (p.maxDepth as number | null) ?? null,
    minSamplesSplit: p.minSamplesSplit as number,
    minSamplesLeaf: p.minSamplesLeaf as number,
    minImpurityDecrease: p.minImpurityDecrease as number,
    maxFeatures: maxFeaturesOf(p),
    ccpAlpha: p.ccpAlpha as number,
    seed: seed(p),
    maxLeafNodes: (p.maxLeafNodes as number | null) ?? null,
    minWeightFractionLeaf: p.minWeightFractionLeaf as number,
  };
}

type ForestState = ForestFitResult & { kind: "rf_reg" | "rf_clf"; weighted?: boolean };

function forestSpec(clf: boolean): AlgorithmSpec<ForestState> {
  return {
    id: clf ? "random_forest_classifier" : "random_forest_regressor",
    version: 1,
    label: clf ? "Random forest (classification)" : "Random forest (regression)",
    family: clf ? "classification" : "regression",
    needsTarget: true,
    doc: { summary: "Many trees on bootstrap samples with random feature subsets; predictions are averaged (probabilities for classification).", reference: clf ? "sklearn.ensemble.RandomForestClassifier" : "sklearn.ensemble.RandomForestRegressor" },
    params: forestParams(clf),
    supports: { sampleWeight: true, classWeight: clf, proba: clf, decision: false },
    scaleSensitive: false,
    stateKinds: [clf ? "rf_clf" : "rf_reg"],
    fit(ex, d, p) {
      const cw = clf ? (p.classWeight === "balanced_subsample" ? "balanced_subsample" : classWeightOf(p)) : undefined;
      const fit = fitRandomForest(ex, d.X, d.y!, d.nFeatures, {
        ...((p.maxSamples as number | null) != null ? { maxSamples: p.maxSamples as number } : {}),
        ...(d.progress ? { progress: d.progress } : {}),
        task: clf ? "classifier" : "regressor",
        nEstimators: p.nEstimators as number,
        bootstrap: p.bootstrap as boolean,
        oobScore: (p.bootstrap as boolean) && (p.oobScore as boolean),
        ...treeOpts(p),
        ...(clf ? { nClasses: d.nClasses! } : {}),
        ...(d.sampleWeights ? { sampleWeights: d.sampleWeights } : {}),
        ...(cw ? { classWeight: cw } : {}),
      });
      return { state: { kind: clf ? "rf_clf" : "rf_reg", ...fit, weighted: !!(d.sampleWeights || cw) }, converged: null };
    },
    predict(ex, s, X) {
      const r = predictRandomForest(ex, X, s);
      return r.proba ? { predictions: r.predictions, proba: r.proba, width: s.nClasses } : { predictions: r.predictions };
    },
    introspect: (ex, s, names) => ({
      nEstimators: s.nEstimators,
      oobScore: s.oobScore ?? null,
      importances: named(names, treeImportances(ex, s, s.treeRoots)),
      importanceNote: IMPORTANCE_NOTE,
    }),
  };
}

function gbmParams(clf: boolean): ParamSpec[] {
  const F = clf ? FACTORY_GB_CLF : FACTORY_GB_REG;
  return [
    ...(clf ? [] : [{ name: "loss", type: "enum" as const, default: FACTORY_GB_REG.loss, choices: ["squared_error", "absolute_error", "huber", "quantile"], basic: true }]),
    { name: "nEstimators", type: "int", default: F.nEstimators, min: 1, basic: true, doc: "Number of trees, added one after the other." },
    { name: "learningRate", type: "number", default: F.learningRate, min: 0, exclusiveMin: true, basic: true, doc: "How much each tree corrects the ones before. Smaller is often better, and needs more trees." },
    { name: "maxDepth", type: "int", default: F.maxDepth, min: 1, basic: true },
    { name: "minSamplesSplit", type: "int", default: F.minSamplesSplit, min: 2 },
    { name: "minSamplesLeaf", type: "int", default: F.minSamplesLeaf, min: 1 },
    { name: "subsample", type: "number", default: F.subsample, min: 0, exclusiveMin: true, max: 1, doc: "Share of the rows drawn for each tree. Below 1, the trees differ more." },
    ...(clf ? [] : [{ name: "alpha", type: "number" as const, default: FACTORY_GB_REG.alpha, min: 0, max: 1, exclusiveMin: true, exclusiveMax: true, dependsOn: { name: "loss", values: ["huber", "quantile"] }, doc: "With quantile: the quantile to predict. With huber: the quantile of the errors above which they count less." }]),
    ...(clf ? [{ name: "loss", type: "enum" as const, default: "log_loss", choices: ["log_loss", "exponential"], doc: "exponential: AdaBoost loss (two classes only)." }] : []),
    ...MAX_FEATURES("all"),
    { name: "minImpurityDecrease", type: "number", default: 0, min: 0 },
    { name: "nIterNoChange", type: "int", default: null, nullable: true, min: 1, doc: "Early stopping: stop when the loss of the rows kept aside has not improved by tol for this many trees. null: no early stopping." },
    { name: "validationFraction", type: "number", default: 0.1, min: 0, exclusiveMin: true, max: 1, exclusiveMax: true, doc: "Early stopping: the share of the training rows kept aside to watch the loss." },
    { name: "tol", type: "number", default: 1e-4, min: 0, doc: "Early stopping: a smaller improvement of the loss doesn't count." },
    SEED,
  ];
}

type GbmState = (GbmRegFitResult & { kind: "gbm_reg" }) | (GbmClfFitResult & { kind: "gbm_clf" });

function gbmSpec(clf: boolean): AlgorithmSpec<GbmState> {
  return {
    id: clf ? "gradient_boosting_classifier" : "gradient_boosting_regressor",
    version: 1,
    label: clf ? "Gradient boosting (classification)" : "Gradient boosting (regression)",
    family: clf ? "classification" : "regression",
    needsTarget: true,
    doc: { summary: "Shallow regression trees added one at a time, each fitted to the gradient of the loss (log-loss for classification).", reference: clf ? "sklearn.ensemble.GradientBoostingClassifier" : "sklearn.ensemble.GradientBoostingRegressor" },
    params: gbmParams(clf),
    supports: { sampleWeight: true, classWeight: false, proba: clf, decision: false },
    scaleSensitive: false,
    stateKinds: [clf ? "gbm_clf" : "gbm_reg"],
    fit(ex, d, p) {
      const common = {
        nEstimators: p.nEstimators as number,
        learningRate: p.learningRate as number,
        maxDepth: p.maxDepth as number,
        minSamplesSplit: p.minSamplesSplit as number,
        minSamplesLeaf: p.minSamplesLeaf as number,
        subsample: p.subsample as number,
        seed: seed(p),
        // Staged training predictions (rows × stages) are not kept in the model state.
        returnStaged: false,
        maxFeatures: maxFeaturesOf(p),
        minImpurityDecrease: p.minImpurityDecrease as number,
        ...((p.nIterNoChange as number | null) ? { nIterNoChange: p.nIterNoChange as number, validationFraction: p.validationFraction as number, tol: p.tol as number } : {}),
        ...(d.sampleWeights ? { sampleWeights: d.sampleWeights } : {}),
        ...(d.progress ? { progress: d.progress } : {}),
      };
      if (clf && p.loss === "exponential" && d.nClasses !== 2) throw new Error("The exponential loss needs exactly two classes.");
      if (!clf && d.sampleWeights && p.loss !== "squared_error") throw new Error("Sample weights are supported with the squared-error loss only.");
      if (clf) return { state: { kind: "gbm_clf", ...fitGbmClassifier(ex, d.X, d.y!, d.nFeatures, d.nClasses!, { ...common, loss: p.loss as "log_loss" | "exponential" }) }, converged: null };
      return { state: { kind: "gbm_reg", ...fitGbmRegressor(ex, d.X, d.y!, d.nFeatures, { ...common, loss: p.loss as GbmRegLoss, alpha: p.alpha as number }) }, converged: null };
    },
    predict(ex, s, X) {
      if (s.kind === "gbm_reg") return { predictions: predictGbmRegressor(ex, X, s) };
      const r = predictGbmClassifier(ex, X, s);
      return { predictions: r.predictions, proba: r.proba, width: s.nClasses };
    },
    ...(clf ? { decisionOf: (ex, s, X) => gbmDecision(ex, X, s as GbmClfFitResult) } : {}),
    introspect: (_ex, s, names) => ({ nEstimators: s.nEstimators, stagesKeptByEarlyStopping: s.nEstimatorsFitted ?? null, learningRate: s.learningRate, init: s.init, importances: named(names, s.importances ?? null), importanceNote: IMPORTANCE_NOTE }),
  };
}

registerAlgorithm(forestSpec(false));
registerAlgorithm(forestSpec(true));
registerAlgorithm(gbmSpec(false));
registerAlgorithm(gbmSpec(true));
