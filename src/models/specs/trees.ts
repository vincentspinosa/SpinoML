/** Decision trees, random forests, gradient boosting. */
import type { ParamSpec, ParamValues } from "../../core/params";
import {
  FACTORY_RF_CLF,
  FACTORY_RF_REG,
  FACTORY_TREE_CLF,
  FACTORY_TREE_REG,
  fitDecisionTree,
  fitRandomForest,
  predictDecisionTree,
  predictRandomForest,
  type ForestFitResult,
  type TreeCriterion,
  type TreeFitResult,
} from "../../engine/cart-api";
import { FACTORY_GB_CLF, FACTORY_GB_REG, fitGbmClassifier, fitGbmRegressor, predictGbmClassifier, predictGbmRegressor, type GbmClfFitResult, type GbmRegFitResult, type GbmRegLoss } from "../../engine/gbm-api";
import { treeImportances } from "../../engine/introspect-api";
import { exportTreeRules, pruningPath } from "../../engine/tree-tools";
import type { AlgorithmSpec } from "../registry";
import { registerAlgorithm } from "../registry";
import { CLASS_WEIGHT, MAX_FEATURES, SEED, classWeightOf, maxFeaturesOf, seed } from "./common";

const named = (names: string[], v: number[] | null) => (v ? Object.fromEntries(names.map((n, j) => [n, v[j]])) : null);
const IMPORTANCE_NOTE = "Mean decrease in impurity on the training data (biased toward high-cardinality features; prefer permutation importance on held-out data). When two features split a node identically, the first one gets the credit (scikit-learn picks one at random).";

function treeParams(clf: boolean, forest: boolean): ParamSpec[] {
  const F = forest ? (clf ? FACTORY_RF_CLF : FACTORY_RF_REG) : clf ? FACTORY_TREE_CLF : FACTORY_TREE_REG;
  return [
    ...(forest ? [{ name: "nEstimators", type: "int" as const, default: (F as typeof FACTORY_RF_REG).nEstimators, min: 1, basic: true }] : []),
    { name: "criterion", type: "enum", default: F.criterion, choices: clf ? ["gini", "entropy"] : ["squared_error", "absolute_error", "poisson"], basic: true },
    { name: "maxDepth", type: "int", default: null, nullable: true, min: 1, basic: true, doc: "Empty = grow until leaves are pure or too small." },
    { name: "minSamplesSplit", type: "int", default: F.minSamplesSplit, min: 2 },
    { name: "minSamplesLeaf", type: "int", default: F.minSamplesLeaf, min: 1, basic: true },
    { name: "minImpurityDecrease", type: "number", default: F.minImpurityDecrease, min: 0 },
    { name: "maxLeafNodes", type: "int", default: null, nullable: true, min: 2, doc: "Grow best-first and stop at this many leaves (empty = unlimited)." },
    { name: "minWeightFractionLeaf", type: "number", default: 0, min: 0, max: 0.5, doc: "Each leaf holds at least this fraction of the total sample weight." },
    ...MAX_FEATURES(forest && clf ? "sqrt" : "all"),
    { name: "splitter", type: "enum", default: "best", choices: ["best", "random"] },
    { name: "ccpAlpha", type: "number", default: F.ccpAlpha, min: 0, doc: "Cost-complexity pruning strength (0 = no pruning)." },
    ...(forest
      ? [
          { name: "bootstrap", type: "bool" as const, default: true },
          { name: "oobScore", type: "bool" as const, default: false, dependsOn: { name: "bootstrap", values: [true] }, doc: "Score each row with the trees that did not see it (R² or accuracy)." },
          { name: "maxSamples", type: "number" as const, default: null, nullable: true, min: 0, exclusiveMin: true, dependsOn: { name: "bootstrap", values: [true] }, doc: "Rows drawn per tree: ≤ 1 fraction, > 1 count (empty = all)." },
        ]
      : []),
    ...(clf ? [forest ? { ...CLASS_WEIGHT, choices: ["none", "balanced", "balanced_subsample"], doc: "balanced_subsample: class weights recomputed on each tree's bootstrap sample." } : CLASS_WEIGHT] : []),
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

const PRUNING_PATH_MAX_NODES = 20001;

type TreeState = TreeFitResult & { kind: "tree_reg" | "tree_clf"; labels?: number[]; weighted?: boolean };

function treeSpec(clf: boolean): AlgorithmSpec<TreeState> {
  return {
    id: clf ? "decision_tree_classifier" : "decision_tree_regressor",
    version: 1,
    label: clf ? "Decision tree (classification)" : "Decision tree (regression)",
    family: clf ? "classification" : "regression",
    needsTarget: true,
    doc: { summary: "CART: binary splits chosen to reduce impurity the most; leaves predict the mean (regression) or class frequencies (classification).", reference: clf ? "sklearn.tree.DecisionTreeClassifier" : "sklearn.tree.DecisionTreeRegressor" },
    params: treeParams(clf, false),
    supports: { sampleWeight: true, classWeight: clf, proba: clf, decision: false, predictsNewData: true },
    scaleSensitive: false,
    stateKinds: [clf ? "tree_clf" : "tree_reg"],
    fit(ex, d, p) {
      const cw = clf ? classWeightOf(p, d.classWeightMap) : undefined;
      const fit = fitDecisionTree(ex, d.X, d.y!, d.nFeatures, {
        task: clf ? "classifier" : "regressor",
        ...treeOpts(p),
        ...(clf ? { nClasses: d.nClasses! } : {}),
        ...(d.sampleWeights ? { sampleWeights: d.sampleWeights } : {}),
        ...(cw ? { classWeight: cw } : {}),
      });
      return { state: { kind: clf ? "tree_clf" : "tree_reg", ...fit, weighted: !!(d.sampleWeights || cw) }, converged: null };
    },
    predict(ex, s, X) {
      const predictions = predictDecisionTree(ex, X, s);
      if (!clf || s.nClasses < 2) return { predictions };
      // Leaf class distributions through the forest kernel with one tree.
      const one: ForestFitResult = { nodes: s.nodes, nodeCount: s.nodeCount, treeRoots: [s.root], nEstimators: 1, nFeatures: s.nFeatures, nClasses: s.nClasses, criterion: s.criterion, classProbs: s.classProbs };
      return { predictions, proba: predictRandomForest(ex, X, one).proba!, width: s.nClasses };
    },
    introspect: (ex, s, names) => {
      // The pruning path costs O(leaves²): skipped for very large trees (refit with ccpAlpha or maxLeafNodes instead).
      const path = (s.weighted && !s.nodeWeights) || s.nodeCount > PRUNING_PATH_MAX_NODES ? null : pruningPath(ex, s);
      const rules = s.nodeCount <= 1023 ? exportTreeRules(s, names, s.labels ? { classLabels: s.labels.map(String) } : {}) : null;
      return {
        nodeCount: s.nodeCount,
        leaves: rules ? rules.rules.length : null,
        importances: named(names, treeImportances(ex, s, [s.root])),
        importanceNote: IMPORTANCE_NOTE,
        pruningPath: path,
        ...(s.nodeCount > PRUNING_PATH_MAX_NODES ? { pruningPathNote: `Not computed for trees with more than ${PRUNING_PATH_MAX_NODES} nodes (it grows with the square of the number of leaves).` } : {}),
        rules: rules?.rules ?? null,
        rulesText: rules?.text ?? null,
      };
    },
  };
}

type ForestState = ForestFitResult & { kind: "rf_reg" | "rf_clf"; labels?: number[]; weighted?: boolean };

function forestSpec(clf: boolean): AlgorithmSpec<ForestState> {
  return {
    id: clf ? "random_forest_classifier" : "random_forest_regressor",
    version: 1,
    label: clf ? "Random forest (classification)" : "Random forest (regression)",
    family: clf ? "classification" : "regression",
    needsTarget: true,
    doc: { summary: "Many trees on bootstrap samples with random feature subsets; predictions are averaged (probabilities for classification).", reference: clf ? "sklearn.ensemble.RandomForestClassifier" : "sklearn.ensemble.RandomForestRegressor" },
    params: treeParams(clf, true),
    supports: { sampleWeight: true, classWeight: clf, proba: clf, decision: false, predictsNewData: true },
    scaleSensitive: false,
    stateKinds: [clf ? "rf_clf" : "rf_reg"],
    fit(ex, d, p) {
      const cw = clf ? (p.classWeight === "balanced_subsample" && !d.classWeightMap ? "balanced_subsample" : classWeightOf(p, d.classWeightMap)) : undefined;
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
    { name: "nEstimators", type: "int", default: F.nEstimators, min: 1, basic: true, doc: "Boosting stages." },
    { name: "learningRate", type: "number", default: F.learningRate, min: 0, exclusiveMin: true, basic: true, doc: "Shrinks each tree's contribution (smaller needs more stages)." },
    { name: "maxDepth", type: "int", default: F.maxDepth, min: 1, basic: true },
    { name: "minSamplesSplit", type: "int", default: F.minSamplesSplit, min: 2 },
    { name: "minSamplesLeaf", type: "int", default: F.minSamplesLeaf, min: 1 },
    { name: "subsample", type: "number", default: F.subsample, min: 0, exclusiveMin: true, max: 1, doc: "< 1: stochastic gradient boosting." },
    ...(clf ? [] : [{ name: "alpha", type: "number" as const, default: FACTORY_GB_REG.alpha, min: 0, max: 1, exclusiveMin: true, exclusiveMax: true, dependsOn: { name: "loss", values: ["huber", "quantile"] }, doc: "Quantile (quantile loss) or the Huber transition quantile." }]),
    ...(clf ? [{ name: "loss", type: "enum" as const, default: "log_loss", choices: ["log_loss", "exponential"], doc: "exponential: AdaBoost loss (two classes only)." }] : []),
    ...MAX_FEATURES("all"),
    { name: "minImpurityDecrease", type: "number", default: 0, min: 0 },
    { name: "nIterNoChange", type: "int", default: null, nullable: true, min: 1, doc: "Early stopping: stop when the held-out loss has not improved by tol for this many stages (empty = off)." },
    { name: "validationFraction", type: "number", default: 0.1, min: 0, exclusiveMin: true, max: 1, exclusiveMax: true, doc: "Early stopping: training rows held out to watch the loss." },
    { name: "tol", type: "number", default: 1e-4, min: 0, doc: "Early stopping: minimum improvement of the held-out loss." },
    SEED,
  ];
}

type GbmState = (GbmRegFitResult & { kind: "gbm_reg" }) | (GbmClfFitResult & { kind: "gbm_clf"; labels?: number[] });

function gbmSpec(clf: boolean): AlgorithmSpec<GbmState> {
  return {
    id: clf ? "gradient_boosting_classifier" : "gradient_boosting_regressor",
    version: 1,
    label: clf ? "Gradient boosting (classification)" : "Gradient boosting (regression)",
    family: clf ? "classification" : "regression",
    needsTarget: true,
    doc: { summary: "Shallow regression trees added one at a time, each fitted to the gradient of the loss (log-loss for classification).", reference: clf ? "sklearn.ensemble.GradientBoostingClassifier" : "sklearn.ensemble.GradientBoostingRegressor" },
    params: gbmParams(clf),
    supports: { sampleWeight: true, classWeight: false, proba: clf, decision: false, predictsNewData: true },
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
    introspect: (_ex, s, names) => ({ nEstimators: s.nEstimators, stagesKeptByEarlyStopping: s.nEstimatorsFitted ?? null, learningRate: s.learningRate, init: s.init, importances: named(names, s.importances ?? null), importanceNote: IMPORTANCE_NOTE }),
  };
}

registerAlgorithm(treeSpec(false));
registerAlgorithm(treeSpec(true));
registerAlgorithm(forestSpec(false));
registerAlgorithm(forestSpec(true));
registerAlgorithm(gbmSpec(false));
registerAlgorithm(gbmSpec(true));
