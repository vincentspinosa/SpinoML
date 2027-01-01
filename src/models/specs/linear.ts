/** Linear models: OLS, Ridge, Lasso, logistic regression. */
import { FACTORY_LINEAR_REGRESSION, FACTORY_RIDGE, fitLinearSvd, predictLinear, type LinearFitResult } from "../../engine/linear-api";
import { FACTORY_LASSO, enetCv, fitElasticNet, predictEnet, type EnetFitResult } from "../../engine/enet-api";
import { olsInference, ridgeDiagnostics, type OlsInference } from "../../engine/linear-inference-api";
import { FACTORY_LOGISTIC, fitLogistic, predictLogistic, type LogisticFitResult } from "../../engine/logistic-api";
import { vecExp } from "../../engine/introspect-api";
import { freeAfter } from "../../engine/memory";
import { logisticWaldInference, type WaldInference } from "../../engine/linear-inference-api";
import { expandTreeSampleWeights } from "../../engine/cart-api";
import type { AlgorithmSpec } from "../registry";
import { registerAlgorithm } from "../registry";
import { SEED, classWeightOf, seed } from "./common";

type LinearState = LinearFitResult & {
  kind: "linear" | "ridge";
  fitIntercept: boolean;
  alpha: number;
  inference?: OlsInference | null;
  inferenceNote?: string;
  ridge?: { df: number; gcv: number; looMse: number; path?: Array<{ alpha: number; df: number; gcv: number; looMse: number }> };
};

const FIT_INTERCEPT = { name: "fitIntercept", type: "bool" as const, default: true, doc: "Fit an intercept (otherwise the model passes through the origin)." };

function linearSpec(id: "linear_regression" | "ridge"): AlgorithmSpec<LinearState> {
  const ridge = id === "ridge";
  return {
    id,
    version: 1,
    label: ridge ? "Ridge regression" : "Linear regression (OLS)",
    family: "regression",
    needsTarget: true,
    doc: ridge
      ? { summary: "Least squares with an L2 penalty α‖w‖², solved by SVD.", reference: "sklearn.linear_model.Ridge(solver='svd')" }
      : { summary: "Ordinary least squares, solved by SVD (rank-revealing).", reference: "sklearn.linear_model.LinearRegression" },
    params: ridge
      ? [
          { name: "alphaSelection", type: "enum", default: "fixed", choices: ["fixed", "loo"], basic: true, doc: "loo: pick α from the list by exact leave-one-out error (sklearn RidgeCV)." },
          { name: "alpha", type: "number", default: FACTORY_RIDGE.alpha, min: 0, basic: true, dependsOn: { name: "alphaSelection", values: ["fixed"] }, doc: "Strength of the penalty: larger values make the coefficients smaller." },
          { name: "alphas", type: "list", items: "number", default: [0.1, 1, 10], dependsOn: { name: "alphaSelection", values: ["loo"] } },
          { ...FIT_INTERCEPT, basic: true },
        ]
      : [
          { ...FIT_INTERCEPT, basic: true },
          { name: "inference", type: "bool", default: true, reportOnly: true, doc: "Also give the statistics of the model: standard errors, p-values, confidence intervals, F test, AIC and BIC." },
          { name: "confidenceLevel", type: "number", default: 0.95, min: 0.5, max: 1, exclusiveMax: true, reportOnly: true, dependsOn: { name: "inference", values: [true] } },
        ],
    supports: { sampleWeight: true, classWeight: false, proba: false, decision: false },
    scaleSensitive: ridge,
    stateKinds: [ridge ? "ridge" : "linear"],
    fit(ex, d, p) {
      const fi = p.fitIntercept as boolean;
      let alpha = 0;
      let ridgeInfo: LinearState["ridge"];
      if (ridge) {
        const grid = p.alphaSelection === "loo" ? (p.alphas as number[]) : [p.alpha as number];
        if (!grid.length || grid.some((a) => !(a >= 0))) throw new Error("Give at least one alpha ≥ 0.");
        let diag: ReturnType<typeof ridgeDiagnostics> | null = null;
        if (d.nRows >= d.nFeatures && d.nRows >= 2 && !d.sampleWeights) diag = freeAfter(ex, () => ridgeDiagnostics(ex, d.X, d.y!, d.nFeatures, grid, fi));
        if (p.alphaSelection === "loo") {
          if (!diag) throw new Error("Leave-one-out α selection needs at least as many rows as features and no sample weights.");
          let best = 0;
          for (let t = 1; t < diag.length; t++) if (diag[t]!.looMse < diag[best]!.looMse) best = t;
          alpha = grid[best]!;
          ridgeInfo = { ...diag[best]!, path: diag };
        } else {
          alpha = grid[0]!;
          if (diag) ridgeInfo = { df: diag[0]!.df, gcv: diag[0]!.gcv, looMse: diag[0]!.looMse };
        }
      }
      const fit = freeAfter(ex, () => fitLinearSvd(ex, d.X, d.y!, d.nFeatures, {
        fitIntercept: fi,
        alpha,
        // Read without a penalty only (Ridge with alpha 0 too): the singular values that count as zero.
        tol: FACTORY_LINEAR_REGRESSION.tol,
        ...(d.sampleWeights ? { sampleWeights: d.sampleWeights } : {}),
      }));
      let inference: OlsInference | null = null;
      let inferenceNote: string | undefined;
      if (!ridge && p.inference) {
        try {
          inference = olsInference(ex, d.X, d.y!, d.nFeatures, d.featureNames ?? Array.from({ length: d.nFeatures }, (_, j) => `x${j}`), {
            intercept: fi,
            alpha: 1 - (p.confidenceLevel as number),
            ...(d.sampleWeights ? { weights: d.sampleWeights } : {}),
          });
        } catch (e) {
          inferenceNote = e instanceof Error ? e.message : String(e);
        }
      }
      return {
        state: { kind: ridge ? "ridge" : "linear", ...fit, fitIntercept: fi, alpha, ...(inference ? { inference } : {}), ...(inferenceNote ? { inferenceNote } : {}), ...(ridgeInfo ? { ridge: ridgeInfo } : {}) },
        converged: null,
        ...(inferenceNote ? { warnings: [`Inference unavailable: ${inferenceNote}`] } : {}),
      };
    },
    predict: (ex, s, X) => ({ predictions: predictLinear(ex, X, s.coef, s.intercept) }),
    introspect: (_ex, s, names) => ({
      coefficients: Object.fromEntries(names.map((n, j) => [n, s.coef[j]])),
      intercept: s.intercept,
      rank: s.rank,
      ...(s.inference ? { inference: { ...s.inference, terms: [...(s.fitIntercept ? ["const"] : []), ...names] } } : {}),
      ...(s.inferenceNote ? { inferenceNote: s.inferenceNote } : {}),
      ...(s.ridge ? { alpha: s.alpha, effectiveDf: s.ridge.df, gcv: s.ridge.gcv, looMse: s.ridge.looMse, ...(s.ridge.path ? { alphaPath: s.ridge.path } : {}) } : {}),
    }),
  };
}

type EnetState = EnetFitResult & { kind: "lasso"; cv?: { alphas: number[]; mseMean: number[]; folds: number } };

const lasso: AlgorithmSpec<EnetState> = {
  id: "lasso",
  version: 1,
  label: "Lasso",
  family: "regression",
  needsTarget: true,
  doc: {
    summary: "Least squares with an L1 penalty (sparse coefficients), coordinate descent with a duality-gap stop.",
    reference: "sklearn.linear_model.Lasso",
  },
  params: [
    { name: "alphaSelection", type: "enum", default: "fixed", choices: ["fixed", "cv"], basic: true, doc: "cv: choose α on a log grid by K-fold cross-validation inside the training rows (sklearn LassoCV)." },
    { name: "alpha", type: "number", default: FACTORY_LASSO.alpha, min: 0, basic: true, dependsOn: { name: "alphaSelection", values: ["fixed"] }, doc: "Strength of the penalty: larger values put more coefficients at 0." },
    { name: "nAlphas", type: "int", default: 100, min: 2, dependsOn: { name: "alphaSelection", values: ["cv"] } },
    { name: "eps", type: "number", default: 1e-3, min: 0, exclusiveMin: true, max: 1, exclusiveMax: true, dependsOn: { name: "alphaSelection", values: ["cv"] }, doc: "The smallest strength tried, as a share of the largest." },
    { name: "cvFolds", type: "int", default: 5, min: 2, dependsOn: { name: "alphaSelection", values: ["cv"] } },
    { ...FIT_INTERCEPT },
    { name: "tol", type: "number", default: FACTORY_LASSO.tol, min: 0, exclusiveMin: true },
    { name: "maxIter", type: "int", default: FACTORY_LASSO.maxIter, min: 1 },
    { name: "selection", type: "enum", default: FACTORY_LASSO.selection, choices: ["cyclic", "random"] },
    { name: "positive", type: "bool", default: false, doc: "Allow no negative coefficient." },
    SEED,
  ],
  supports: { sampleWeight: false, classWeight: false, proba: false, decision: false },
  scaleSensitive: true,
  stateKinds: ["lasso"],
  fit(ex, d, p) {
    const o = {
      l1Ratio: 1,
      fitIntercept: p.fitIntercept as boolean,
      tol: p.tol as number,
      maxIter: p.maxIter as number,
      selection: p.selection as "cyclic" | "random",
      positive: p.positive as boolean,
      seed: seed(p),
    };
    let cv: EnetState["cv"];
    let fit: EnetFitResult;
    if (p.alphaSelection === "cv") {
      const r = enetCv(ex, d.X, d.y!, d.nFeatures, { ...o, nAlphas: p.nAlphas as number, eps: p.eps as number, folds: p.cvFolds as number });
      fit = r.fit;
      cv = { alphas: r.alphas, mseMean: r.mseMean, folds: p.cvFolds as number };
    } else if (p.alpha === 0) {
      // Without a penalty, the duality gap says nothing: least squares, or, with positive coefficients, descent until none moves.
      if (o.positive) fit = fitElasticNet(ex, d.X, d.y!, d.nFeatures, { ...o, alpha: 0, selection: "cyclic", tol: 1e-14 });
      else fit = { ...fitLinearSvd(ex, d.X, d.y!, d.nFeatures, { fitIntercept: o.fitIntercept }), converged: true, dualGap: 0, nIter: 0, nFeatures: d.nFeatures, alpha: 0, l1Ratio: 1, selection: o.selection, positive: false };
    } else fit = fitElasticNet(ex, d.X, d.y!, d.nFeatures, { ...o, alpha: p.alpha as number });
    return {
      state: { kind: "lasso", ...fit, ...(cv ? { cv } : {}) },
      converged: fit.converged,
      nIter: fit.nIter,
      ...(fit.converged ? {} : { warnings: [`Lasso reached maxIter (${p.maxIter}) before the duality gap fell below tol: increase maxIter or scale the features.`] }),
    };
  },
  predict: (ex, s, X) => ({ predictions: predictEnet(ex, X, s) }),
  introspect: (_ex, s, names) => ({
    coefficients: Object.fromEntries(names.map((n, j) => [n, s.coef[j]])),
    intercept: s.intercept,
    nonZero: s.coef.filter((c) => c !== 0).length,
    dualGap: s.dualGap,
    nIter: s.nIter,
    converged: s.converged,
    alpha: s.alpha,
    ...(s.cv ? { alphaPath: s.cv.alphas.map((a, t) => ({ alpha: a, cvMse: s.cv!.mseMean[t] })) } : {}),
  }),
};

type LogisticState = LogisticFitResult & { kind: "logistic"; threshold?: number; inference?: WaldInference | null; inferenceNote?: string; penalty?: string };

const NOT_NONE = { name: "penalty", values: ["l2", "l1", "elasticnet"] };

const logistic: AlgorithmSpec<LogisticState> = {
  id: "logistic_regression",
  version: 1,
  label: "Logistic regression",
  family: "classification",
  needsTarget: true,
  doc: {
    summary: "Linear classifier on the log-odds; multinomial (softmax) loss for more than two classes, or one-vs-rest. Penalty L2 or none (L-BFGS), L1 or Elastic Net (accelerated proximal gradient, same objective as scikit-learn's saga). Without a penalty, binary models get Wald standard errors, p-values and odds-ratio intervals.",
    reference: "sklearn.linear_model.LogisticRegression; statsmodels Logit (inference)",
  },
  params: [
    { name: "penalty", type: "enum", default: "l2", choices: ["l2", "none", "l1", "elasticnet"], basic: true },
    { name: "C", type: "number", default: FACTORY_LOGISTIC.C, min: 0, exclusiveMin: true, basic: true, dependsOn: NOT_NONE, doc: "How free the coefficients are: a smaller value is a stronger penalty." },
    { name: "l1Ratio", type: "number", default: 0.5, min: 0, max: 1, dependsOn: { name: "penalty", values: ["elasticnet"] } },
    { ...FIT_INTERCEPT },
    { name: "classWeight", type: "enum", default: "none", choices: ["none", "balanced"], doc: "balanced: weights inversely proportional to class frequencies." },
    { name: "multiClass", type: "enum", default: FACTORY_LOGISTIC.multiClass, choices: ["multinomial", "ovr"], doc: "More than two classes: one softmax model or one binary model per class." },
    { name: "threshold", type: "number", default: 0.5, min: 0, max: 1, doc: "Two classes: the probability above which the second class is predicted." },
    { name: "tol", type: "number", default: FACTORY_LOGISTIC.tol, min: 0, exclusiveMin: true },
    { name: "maxIter", type: "int", default: FACTORY_LOGISTIC.maxIter, min: 1, dependsOn: { name: "penalty", values: ["l2", "none"] } },
    { name: "maxIterProx", type: "int", default: 10000, min: 1, dependsOn: { name: "penalty", values: ["l1", "elasticnet"] }, doc: "Largest number of iterations with the penalties l1 and elasticnet." },
    { name: "confidenceLevel", type: "number", default: 0.95, min: 0.5, max: 1, exclusiveMax: true, reportOnly: true, dependsOn: { name: "penalty", values: ["none"] } },
  ],
  supports: { sampleWeight: true, classWeight: true, proba: true, decision: true },
  scaleSensitive: true,
  stateKinds: ["logistic"],
  fit(ex, d, p) {
    const penalty = p.penalty as "l2" | "none" | "l1" | "elasticnet";
    const cw = classWeightOf(p);
    const fit = fitLogistic(ex, d.X, d.y!, d.nFeatures, d.nClasses!, {
      C: p.C as number,
      penalty,
      l1Ratio: p.l1Ratio as number,
      fitIntercept: p.fitIntercept as boolean,
      tol: p.tol as number,
      maxIter: p.maxIter as number,
      maxIterProx: p.maxIterProx as number,
      multiClass: p.multiClass as "multinomial" | "ovr",
      ...(d.sampleWeights ? { sampleWeights: d.sampleWeights } : {}),
      ...(cw ? { classWeight: cw } : {}),
    });
    let inference: WaldInference | null = null;
    let inferenceNote: string | undefined;
    if (penalty !== "none") inferenceNote = "Standard errors are given for unpenalized models only (penalty none): a penalty biases the coefficients.";
    else if (!fit.binary) inferenceNote = "Standard errors are computed for binary models.";
    else {
      try {
        const w = d.sampleWeights || cw ? expandTreeSampleWeights(d.y!, 2, d.sampleWeights, cw) : undefined;
        inference = logisticWaldInference(ex, d.X, d.nFeatures, fit.coef, fit.intercept[0]!, d.featureNames ?? Array.from({ length: d.nFeatures }, (_, j) => `x${j}`), {
          fitIntercept: p.fitIntercept as boolean,
          alpha: 1 - (p.confidenceLevel as number),
          ...(w ? { weights: w } : {}),
        });
      } catch (e) {
        inferenceNote = `Inference unavailable: ${e instanceof Error ? e.message : String(e)} (perfect separation makes the coefficients infinite).`;
      }
    }
    const warn = fit.converged ? [] : [`Logistic regression stopped before convergence: increase ${penalty === "l1" || penalty === "elasticnet" ? "maxIterProx" : "maxIter"} or scale the features.`];
    return {
      state: { kind: "logistic", ...fit, threshold: p.threshold as number, penalty, ...(inference ? { inference } : {}), ...(inferenceNote ? { inferenceNote } : {}) },
      converged: fit.converged,
      nIter: fit.nIter,
      ...(warn.length ? { warnings: warn } : {}),
    };
  },
  predict(ex, s, X) {
    const r = freeAfter(ex, () => predictLogistic(ex, X, s));
    // decision_function: X·w + b (binary: one column for class 1; multiclass: n × k)
    const p = s.nFeatures;
    const rows = s.binary ? 1 : s.nClasses;
    const per = Array.from({ length: rows }, (_, c) => freeAfter(ex, () => predictLinear(ex, X, s.coef.slice(c * p, (c + 1) * p), s.intercept[c]!)));
    const n = r.predictions.length;
    const decision = rows === 1 ? per[0]! : Array.from({ length: n * rows }, (_, t) => per[t % rows]![Math.floor(t / rows)]!);
    if (s.binary && s.threshold !== undefined && s.threshold !== 0.5) {
      return { predictions: r.predictions.map((_, i) => (r.proba[2 * i + 1]! >= s.threshold! ? 1 : 0)), proba: r.proba, decision, width: 2 };
    }
    return { predictions: r.predictions, proba: r.proba, decision, width: s.nClasses };
  },
  introspect(ex, s, names) {
    const k = s.binary ? 1 : s.nClasses;
    const rows = Array.from({ length: k }, (_, c) => s.coef.slice(c * s.nFeatures, (c + 1) * s.nFeatures));
    const odds = rows.map((r) => vecExp(ex, r));
    const named = (r: number[]) => Object.fromEntries(names.map((n, j) => [n, r[j]]));
    const inf = s.inference
      ? {
          ...s.inference,
          terms: [...(s.inference.terms[0] === "const" ? ["const"] : []), ...names],
          oddsRatioCiLow: vecExp(ex, s.inference.ciLow),
          oddsRatioCiHigh: vecExp(ex, s.inference.ciHigh),
        }
      : null;
    return {
      penalty: s.penalty ?? "l2",
      coefficients: s.binary ? named(rows[0]!) : rows.map(named),
      intercept: s.binary ? s.intercept[0] : s.intercept,
      oddsRatios: s.binary ? named(odds[0]!) : odds.map(named),
      nonZero: s.coef.filter((c) => c !== 0).length,
      nIter: s.nIter,
      converged: s.converged,
      ...(inf ? { inference: inf } : {}),
      ...(s.inferenceNote ? { inferenceNote: s.inferenceNote } : {}),
      note: s.binary ? "Odds ratios: multiplicative change in the odds of the second class per unit of the feature." : "Multinomial: one coefficient row per class (softmax, identifiable only up to a shift).",
    };
  },
};

registerAlgorithm(linearSpec("linear_regression"));
registerAlgorithm(linearSpec("ridge"));
registerAlgorithm(lasso);
registerAlgorithm(logistic);
