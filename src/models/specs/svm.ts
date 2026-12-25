/** Support vector machines: SMO (libsvm, any kernel) or LIBLINEAR (linear, dual CD). */
import type { ParamSpec, ParamValues } from "../../core/params";
import { FACTORY_SVC, FACTORY_SVR, fitSvc, fitSvr, predictSvc, predictSvr, type SvcFitResult, type SvrFitResult } from "../../engine/svm-api";
import {
  FACTORY_KERNEL_SVC,
  FACTORY_KERNEL_SVR,
  SKLEARN_LIBSVM_SEED_RANDOM_STATE_0,
  decisionKernelSvcModel,
  fitKernelSvc,
  fitKernelSvr,
  isKernelSvcOvo,
  predictKernelSvc,
  predictKernelSvr,
  predictProbaKernelSvc,
  type KernelName,
  type KernelSvcModel,
  type KernelSvrFitResult,
} from "../../engine/kernel-svm-api";
import type { AlgorithmSpec, PredictOutput } from "../registry";
import { registerAlgorithm } from "../registry";
import { CLASS_WEIGHT, SEED, classWeightOf, seed } from "./common";

const SMO = { name: "solver", values: ["smo"] } as const;
const LIB = { name: "solver", values: ["liblinear"] } as const;

function kernelParams(isSvr: boolean): ParamSpec[] {
  const F = isSvr ? FACTORY_KERNEL_SVR : FACTORY_KERNEL_SVC;
  return [
    { name: "solver", type: "enum", default: "smo", choices: ["smo", "liblinear"], basic: true, doc: "smo: libsvm with any kernel (exact SVM). liblinear: linear kernel only, dual coordinate descent (fast on many rows; squared-hinge loss by default)." },
    { name: "kernel", type: "enum", default: F.kernel, choices: ["rbf", "linear", "poly", "sigmoid"], dependsOn: SMO, basic: true },
    { name: "C", type: "number", default: F.C, min: 0, exclusiveMin: true, basic: true, doc: "Inverse regularization (larger = fewer margin violations allowed)." },
    ...(isSvr ? [{ name: "epsilon", type: "number" as const, default: null, nullable: true, min: 0, basic: true, doc: "Width of the no-penalty tube. Empty = solver default (SMO 0.1, LIBLINEAR 0)." }] : []),
    { name: "gamma", type: "enum", default: "scale", choices: ["scale", "auto", "value"], dependsOn: { name: "kernel", values: ["rbf", "poly", "sigmoid"] }, doc: "scale: 1/(n_features·Var(X)); auto: 1/n_features." },
    { name: "gammaValue", type: "number", default: 0.1, min: 0, exclusiveMin: true, dependsOn: { name: "gamma", values: ["value"] } },
    { name: "degree", type: "int", default: F.degree, min: 1, dependsOn: { name: "kernel", values: ["poly"] } },
    { name: "coef0", type: "number", default: F.coef0, dependsOn: { name: "kernel", values: ["poly", "sigmoid"] } },
    { name: "shrinking", type: "bool", default: F.shrinking, dependsOn: SMO },
    { name: "tol", type: "number", default: null, nullable: true, min: 0, exclusiveMin: true, doc: "Empty = solver default (SMO 1e-3, LIBLINEAR 1e-4)." },
    { name: "maxIter", type: "int", default: null, nullable: true, min: 1, doc: "Empty = solver default (SMO unlimited, LIBLINEAR 1000)." },
    { name: "fitIntercept", type: "bool", default: true, dependsOn: LIB },
  ];
}

const gammaOf = (p: ParamValues): number | "scale" | "auto" => (p.gamma === "value" ? (p.gammaValue as number) : (p.gamma as "scale" | "auto"));
const opt = <T,>(v: unknown): T | undefined => (v === null || v === undefined ? undefined : (v as T));

type SvcState = (SvcFitResult & { kind: "svc" }) | (KernelSvcModel & { kind: "kernel_svc" | "kernel_svc_ovo" });

const svc: AlgorithmSpec<SvcState> = {
  id: "svc",
  version: 1,
  label: "Support vector classifier",
  family: "classification",
  needsTarget: true,
  doc: {
    summary: "Maximum-margin classifier. SMO (libsvm) trains one-vs-one models with any kernel; LIBLINEAR fits linear one-vs-rest models. Probabilities need Platt scaling (probability on), else decision scores are given for ROC / PR curves.",
    reference: "sklearn.svm.SVC / sklearn.svm.LinearSVC",
  },
  params: [
    ...kernelParams(false),
    { name: "probability", type: "bool", default: FACTORY_KERNEL_SVC.probability, dependsOn: SMO, doc: "Platt scaling by internal 5-fold CV (slower; probabilities may disagree slightly with predictions, as in libsvm)." },
    { name: "decisionFunctionShape", type: "enum", default: FACTORY_KERNEL_SVC.decisionFunctionShape, choices: ["ovr", "ovo"], dependsOn: SMO },
    { ...CLASS_WEIGHT, dependsOn: SMO },
    { name: "loss", type: "enum", default: FACTORY_SVC.loss, choices: ["squared_hinge", "hinge"], dependsOn: LIB },
    { name: "plattSeed", type: "int", default: SKLEARN_LIBSVM_SEED_RANDOM_STATE_0, min: 0, dependsOn: { name: "probability", values: [true] }, doc: "libsvm random seed of the Platt CV shuffle (default = sklearn random_state 0)." },
    SEED,
  ],
  supports: { sampleWeight: true, classWeight: true, proba: "option", decision: true, predictsNewData: true },
  scaleSensitive: true,
  stateKinds: ["svc", "kernel_svc", "kernel_svc_ovo"],
  fit(ex, d, p) {
    if (p.solver === "liblinear") {
      const fit = fitSvc(ex, d.X, d.y!, d.nFeatures, {
        C: p.C as number,
        loss: p.loss as "hinge" | "squared_hinge",
        fitIntercept: p.fitIntercept as boolean,
        tol: opt<number>(p.tol) ?? FACTORY_SVC.tol,
        maxIter: opt<number>(p.maxIter) ?? FACTORY_SVC.maxIter,
        seed: seed(p),
      });
      return { state: { kind: "svc", ...fit }, converged: fit.converged, nIter: fit.nIter, ...(fit.converged ? {} : { warnings: ["LIBLINEAR reached maxIter before convergence."] }) };
    }
    const cw = classWeightOf(p, d.classWeightMap);
    const fit = fitKernelSvc(ex, d.X, d.y!, d.nFeatures, {
      kernel: p.kernel as KernelName,
      C: p.C as number,
      gamma: gammaOf(p),
      degree: p.degree as number,
      coef0: p.coef0 as number,
      shrinking: p.shrinking as boolean,
      tol: opt<number>(p.tol) ?? FACTORY_KERNEL_SVC.tol,
      maxIter: opt<number>(p.maxIter) ?? FACTORY_KERNEL_SVC.maxIter,
      decisionFunctionShape: p.decisionFunctionShape as "ovr" | "ovo",
      probability: p.probability as boolean,
      randomSeed: p.plattSeed as number,
      ...(cw ? { classWeight: cw } : {}),
      ...(d.sampleWeights ? { sampleWeights: d.sampleWeights } : {}),
    });
    const kind = isKernelSvcOvo(fit) ? "kernel_svc_ovo" : "kernel_svc";
    return { state: { kind, ...fit } as SvcState, converged: fit.converged, ...(fit.converged ? {} : { warnings: ["SMO reached maxIter before convergence."] }) };
  },
  predict(ex, s, X): PredictOutput {
    if (s.kind === "svc") {
      const r = predictSvc(ex, X, s);
      return { predictions: r.predictions, decision: r.scores, width: s.binary ? 1 : s.nClasses };
    }
    const model = s as KernelSvcModel;
    const predictions = predictKernelSvc(ex, X, model);
    let decision = decisionKernelSvcModel(ex, X, model);
    const ovo = isKernelSvcOvo(model);
    if (!ovo && model.label1 !== 1) decision = decision.map((v) => -v);
    const out: PredictOutput = { predictions, decision, width: ovo ? (model.decisionFunctionShape === "ovr" ? model.classes.length : model.pairs.length) : 1 };
    const hasPlatt = ovo ? model.probability : model.probA != null && model.probB != null;
    if (hasPlatt) {
      const pr = predictProbaKernelSvc(ex, X, model);
      out.proba = pr.proba;
      out.classes = pr.labels;
    }
    return out;
  },
  introspect(_ex, s) {
    if (s.kind === "svc") return { solver: "liblinear", coefficients: s.coef, intercept: s.intercept, nIter: s.nIter, converged: s.converged };
    const model = s as KernelSvcModel;
    const sv = (f: { dual: number[] }) => f.dual.filter((a) => a !== 0).length;
    return isKernelSvcOvo(model)
      ? { solver: "smo", kernel: model.kernel, gamma: model.gamma, supportVectorsPerPair: model.pairs.map(sv), converged: model.converged }
      : { solver: "smo", kernel: model.kernel, gamma: model.gamma, supportVectors: sv(model), nIter: model.nIter, converged: model.converged };
  },
};

type SvrState = (SvrFitResult & { kind: "svr" }) | (KernelSvrFitResult & { kind: "kernel_svr" });

const svr: AlgorithmSpec<SvrState> = {
  id: "svr",
  version: 1,
  label: "Support vector regression",
  family: "regression",
  needsTarget: true,
  doc: { summary: "ε-insensitive regression: errors smaller than ε are not penalized. SMO with any kernel, or LIBLINEAR (linear).", reference: "sklearn.svm.SVR / sklearn.svm.LinearSVR" },
  params: [...kernelParams(true), SEED],
  supports: { sampleWeight: false, classWeight: false, proba: false, decision: false, predictsNewData: true },
  scaleSensitive: true,
  stateKinds: ["svr", "kernel_svr"],
  fit(ex, d, p) {
    if (p.solver === "liblinear") {
      const fit = fitSvr(ex, d.X, d.y!, d.nFeatures, {
        C: p.C as number,
        epsilon: opt<number>(p.epsilon) ?? FACTORY_SVR.epsilon,
        fitIntercept: p.fitIntercept as boolean,
        tol: opt<number>(p.tol) ?? FACTORY_SVR.tol,
        maxIter: opt<number>(p.maxIter) ?? FACTORY_SVR.maxIter,
        seed: seed(p),
      });
      return { state: { kind: "svr", ...fit }, converged: fit.converged, nIter: fit.nIter, ...(fit.converged ? {} : { warnings: ["LIBLINEAR reached maxIter before convergence."] }) };
    }
    const fit = fitKernelSvr(ex, d.X, d.y!, d.nFeatures, {
      kernel: p.kernel as KernelName,
      C: p.C as number,
      epsilon: opt<number>(p.epsilon) ?? FACTORY_KERNEL_SVR.epsilon,
      gamma: gammaOf(p),
      degree: p.degree as number,
      coef0: p.coef0 as number,
      shrinking: p.shrinking as boolean,
      tol: opt<number>(p.tol) ?? FACTORY_KERNEL_SVR.tol,
      maxIter: opt<number>(p.maxIter) ?? FACTORY_KERNEL_SVR.maxIter,
    });
    return { state: { kind: "kernel_svr", ...fit }, converged: fit.converged, nIter: fit.nIter, ...(fit.converged ? {} : { warnings: ["SMO reached maxIter before convergence."] }) };
  },
  predict: (ex, s, X) => ({ predictions: s.kind === "svr" ? predictSvr(ex, X, s) : predictKernelSvr(ex, X, s) }),
  introspect: (_ex, s) =>
    s.kind === "svr"
      ? { solver: "liblinear", coefficients: s.coef, intercept: s.intercept, nIter: s.nIter, converged: s.converged }
      : { solver: "smo", kernel: s.kernel, gamma: s.gamma, supportVectors: s.dual.filter((a) => a !== 0).length, nIter: s.nIter, converged: s.converged },
};

registerAlgorithm(svc);
registerAlgorithm(svr);
