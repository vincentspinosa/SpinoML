/** Multilayer perceptron: one algorithm, task (regression / binary / multiclass) from the target. */
import type { ParamSpec, ParamValues } from "../../core/params";
import { FACTORY_MLP, MLP_ACT, fitMlp, predictMlp, type MlpClassificationLoss, type MlpFitOptions, type MlpFitResult, type MlpHiddenAct, type MlpInit, type MlpLrSchedule, type MlpOptimizer, type MlpRegressionLoss, type MlpTask } from "../../engine/mlp-api";
import { loadPrng, savePrng, type MlpChunkState } from "../../engine/mlp-checkpoint";
import type { AlgorithmSpec } from "../registry";
import { registerAlgorithm } from "../registry";
import { CLASS_WEIGHT, SEED, classWeightOf, seed, twoColumn } from "./common";

const ACTS = ["relu", "leaky_relu", "elu", "gelu", "selu", "silu", "mish", "softplus", "hardswish", "hardtanh", "softsign", "tanh", "sigmoid", "linear"];
const ADAM_LIKE = ["adam", "adamw", "nadam", "radam", "adamax"];

const opt = (o: string[]) => ({ name: "optimizer", values: o });
const sched = (o: string[]) => ({ name: "lrSchedule", values: o });

const PARAMS: ParamSpec[] = [
  { name: "hiddenLayers", type: "list", items: "number", default: [...FACTORY_MLP.hiddenLayers], basic: true, doc: "The number of neurons of each hidden layer: [32, 16, 8] is three layers. At most 7 layers." },
  { name: "hiddenActivation", type: "enum", default: FACTORY_MLP.hiddenActivation, choices: ACTS, basic: true, doc: "SELU uses LeCun-normal initialisation and AlphaDropout by default (self-normalising network)." },
  { name: "layerActivations", type: "list", items: "string", default: [], doc: "The activation of each hidden layer, one for each. An empty list: hiddenActivation everywhere." },
  { name: "layerDropout", type: "list", items: "number", default: [], doc: "The dropout of each hidden layer, one for each. An empty list: dropout everywhere." },
  { name: "alphaDropout", type: "bool", default: true, doc: "On the selu layers, use the dropout made for them (it keeps the mean and the variance)." },
  { name: "init", type: "enum", default: "auto", choices: ["auto", "he_normal", "he_uniform", "glorot_normal", "glorot_uniform", "lecun_normal", "lecun_uniform", "torch_default"], doc: "auto: He normal hidden + Glorot uniform output (LeCun normal for all-SELU networks)." },
  { name: "leakySlope", type: "number", default: FACTORY_MLP.leakySlope, min: 0, dependsOn: { name: "hiddenActivation", values: ["leaky_relu"] } },
  { name: "eluAlpha", type: "number", default: FACTORY_MLP.eluAlpha, min: 0, exclusiveMin: true, dependsOn: { name: "hiddenActivation", values: ["elu"] } },
  { name: "epochs", type: "int", default: FACTORY_MLP.epochs, min: 1, basic: true },
  { name: "batchSize", type: "int", default: FACTORY_MLP.batchSize, min: 1, basic: true },
  { name: "learningRate", type: "number", default: FACTORY_MLP.learningRate, min: 0, exclusiveMin: true, basic: true },
  { name: "optimizer", type: "enum", default: FACTORY_MLP.optimizer, choices: ["adam", "adamw", "nadam", "radam", "adamax", "sgd", "rmsprop", "adagrad", "adadelta", "lbfgs"], basic: true, doc: "lbfgs: full-batch quasi-Newton (torch.optim.LBFGS); epochs = iterations, learning rate 1 is usual; no dropout, BatchNorm, early stopping or schedule." },
  { name: "beta1", type: "number", default: FACTORY_MLP.beta1, min: 0, max: 1, exclusiveMax: true, dependsOn: opt(ADAM_LIKE) },
  { name: "beta2", type: "number", default: FACTORY_MLP.beta2, min: 0, max: 1, exclusiveMax: true, dependsOn: opt([...ADAM_LIKE, "rmsprop", "adadelta"]), doc: "How much of the past size of the gradients is kept." },
  { name: "nadamMomentumDecay", type: "number", default: 0.004, min: 0, dependsOn: opt(["nadam"]) },
  { name: "lbfgsHistorySize", type: "int", default: 100, min: 1, dependsOn: opt(["lbfgs"]) },
  { name: "lbfgsLineSearch", type: "enum", default: "backtracking", choices: ["backtracking", "none"], dependsOn: opt(["lbfgs"]), doc: "none = PyTorch default fixed step; backtracking = Armijo halving (safer)." },
  { name: "eps", type: "number", default: FACTORY_MLP.eps, min: 0, exclusiveMin: true },
  { name: "weightDecay", type: "number", default: FACTORY_MLP.weightDecay, min: 0, doc: "At each correction, the weights are made smaller by this share." },
  { name: "momentum", type: "number", default: FACTORY_MLP.momentum, min: 0, dependsOn: opt(["sgd", "rmsprop"]) },
  { name: "dampening", type: "number", default: FACTORY_MLP.dampening, min: 0, dependsOn: opt(["sgd"]) },
  { name: "nesterov", type: "bool", default: FACTORY_MLP.nesterov, dependsOn: opt(["sgd"]) },
  { name: "amsgrad", type: "bool", default: false, dependsOn: opt(["adam", "adamw"]), doc: "The AMSGrad variant: keeps the largest of the past gradients, for a steadier end of the training." },
  { name: "rmsCentered", type: "bool", default: false, dependsOn: opt(["rmsprop"]) },
  { name: "lrDecay", type: "number", default: 0, min: 0, dependsOn: opt(["adagrad"]) },
  { name: "shuffle", type: "bool", default: FACTORY_MLP.shuffle },
  { name: "loss", type: "enum", default: FACTORY_MLP.loss, choices: ["mse", "mae", "huber", "poisson", "pinball", "log_cosh"], doc: "Regression only. poisson: the network predicts the log-rate (non-negative counts); pinball: the quantile below." },
  { name: "quantile", type: "number", default: 0.5, min: 0, max: 1, exclusiveMin: true, exclusiveMax: true, dependsOn: { name: "loss", values: ["pinball"] } },
  { name: "classificationLoss", type: "enum", default: "cross_entropy", choices: ["cross_entropy", "focal"], doc: "Classification only. focal down-weights easy examples (γ below)." },
  { name: "focalGamma", type: "number", default: 2, min: 0, dependsOn: { name: "classificationLoss", values: ["focal"] } },
  { name: "labelSmoothing", type: "number", default: 0, min: 0, max: 1, doc: "Classification: how much the true answers are softened (0.1: the network aims for 90 % instead of 100 %)." },
  CLASS_WEIGHT,
  { name: "huberDelta", type: "number", default: FACTORY_MLP.huberDelta, min: 0, exclusiveMin: true, dependsOn: { name: "loss", values: ["huber"] } },
  { name: "dropout", type: "number", default: FACTORY_MLP.dropout, min: 0, max: 1, exclusiveMax: true, basic: true },
  { name: "l1Penalty", type: "number", default: FACTORY_MLP.l1Penalty, min: 0 },
  { name: "l2Penalty", type: "number", default: FACTORY_MLP.l2Penalty, min: 0 },
  { name: "gradClip", type: "bool", default: FACTORY_MLP.gradClip },
  { name: "gradClipMaxNorm", type: "number", default: FACTORY_MLP.gradClipMaxNorm, min: 0, exclusiveMin: true, dependsOn: { name: "gradClip", values: [true] } },
  { name: "batchNorm", type: "bool", default: FACTORY_MLP.batchNorm },
  { name: "bnMomentum", type: "number", default: FACTORY_MLP.bnMomentum, min: 0, max: 1, dependsOn: { name: "batchNorm", values: [true] } },
  { name: "bnEps", type: "number", default: FACTORY_MLP.bnEps, min: 0, exclusiveMin: true, dependsOn: { name: "batchNorm", values: [true] } },
  { name: "lrSchedule", type: "enum", default: FACTORY_MLP.lrSchedule, choices: ["none", "step", "exponential", "plateau", "cosine", "cosine_restarts", "linear", "one_cycle"] },
  { name: "scheduleStep", type: "int", default: FACTORY_MLP.scheduleStep, min: 1, dependsOn: sched(["step", "cosine", "cosine_restarts", "linear"]), doc: "A number of epochs: between two changes (step), or for the whole descent (cosine, cosine_restarts, linear)." },
  { name: "scheduleGamma", type: "number", default: FACTORY_MLP.scheduleGamma, min: 0, exclusiveMin: true, dependsOn: sched(["step", "plateau"]), doc: "What the learning rate is multiplied by, at each change." },
  { name: "scheduleExpGamma", type: "number", default: FACTORY_MLP.scheduleExpGamma, min: 0, exclusiveMin: true, dependsOn: sched(["exponential"]) },
  { name: "schedulePlateauPatience", type: "int", default: FACTORY_MLP.schedulePlateauPatience, min: 1, dependsOn: sched(["plateau"]) },
  { name: "scheduleCosineEtaMin", type: "number", default: 0, min: 0, dependsOn: sched(["cosine", "cosine_restarts"]) },
  { name: "scheduleTMult", type: "int", default: 1, min: 1, dependsOn: sched(["cosine_restarts"]), doc: "Each restart period is this many times longer." },
  { name: "scheduleLinearEndFactor", type: "number", default: 0, min: 0, dependsOn: sched(["linear"]), doc: "The last learning rate, as a share of the first one." },
  { name: "oneCyclePctStart", type: "number", default: 0.3, min: 0, max: 1, exclusiveMin: true, exclusiveMax: true, dependsOn: sched(["one_cycle"]) },
  { name: "oneCycleDivFactor", type: "number", default: 25, min: 0, exclusiveMin: true, dependsOn: sched(["one_cycle"]) },
  { name: "oneCycleFinalDivFactor", type: "number", default: 1e4, min: 0, exclusiveMin: true, dependsOn: sched(["one_cycle"]) },
  { name: "oneCycleCycleMomentum", type: "bool", default: true, dependsOn: sched(["one_cycle"]), doc: "Also change the momentum (beta1 for the adam family), between 0.85 and 0.95." },
  { name: "warmupEpochs", type: "int", default: 0, min: 0, doc: "During the first epochs, the learning rate goes up from a small value. 0: no warm-up." },
  { name: "warmupStartFactor", type: "number", default: 1 / 3, min: 0, max: 1, exclusiveMin: true },
  { name: "earlyStopping", type: "bool", default: FACTORY_MLP.earlyStopping, basic: true },
  { name: "patience", type: "int", default: FACTORY_MLP.patience, min: 1, dependsOn: { name: "earlyStopping", values: [true] }, basic: true },
  { name: "minImprovement", type: "number", default: FACTORY_MLP.minImprovement, min: 0, dependsOn: { name: "earlyStopping", values: [true] }, basic: true },
  { name: "validationFraction", type: "number", default: 0.1, min: 0, exclusiveMin: true, max: 1, exclusiveMax: true, dependsOn: { name: "earlyStopping", values: [true] }, basic: true, doc: "The share of the training rows kept aside to decide when to stop." },
  { name: "threshold", type: "number", default: FACTORY_MLP.threshold, min: 0, max: 1, doc: "Two classes: the probability above which the second class is predicted." },
  SEED,
];

function actList(v: unknown): MlpHiddenAct[] {
  const a = (v as string[] | undefined) ?? [];
  for (const x of a) if (!(x in MLP_ACT)) throw new Error(`Unknown activation "${x}" in layer activations.`);
  return a as MlpHiddenAct[];
}

function options(p: ParamValues, nClasses: number | undefined): MlpFitOptions {
  const cw = nClasses !== undefined ? classWeightOf(p) : undefined;
  if ((p.hiddenLayers as number[]).length > 7) throw new Error(`"hiddenLayers" holds at most 7 layers (${(p.hiddenLayers as number[]).length} here).`);
  return {
    layerActivations: actList(p.layerActivations),
    layerDropout: (p.layerDropout as number[] | undefined) ?? [],
    alphaDropout: p.alphaDropout as boolean,
    init: p.init as MlpInit,
    nadamMomentumDecay: p.nadamMomentumDecay as number,
    lbfgsHistorySize: p.lbfgsHistorySize as number,
    lbfgsLineSearch: p.lbfgsLineSearch as "none" | "backtracking",
    quantile: p.quantile as number,
    classificationLoss: p.classificationLoss as MlpClassificationLoss,
    focalGamma: p.focalGamma as number,
    labelSmoothing: p.labelSmoothing as number,
    ...(cw !== undefined ? { classWeight: cw } : {}),
    scheduleTMult: p.scheduleTMult as number,
    scheduleLinearEndFactor: p.scheduleLinearEndFactor as number,
    oneCyclePctStart: p.oneCyclePctStart as number,
    oneCycleDivFactor: p.oneCycleDivFactor as number,
    oneCycleFinalDivFactor: p.oneCycleFinalDivFactor as number,
    oneCycleCycleMomentum: p.oneCycleCycleMomentum as boolean,
    warmupEpochs: p.warmupEpochs as number,
    warmupStartFactor: p.warmupStartFactor as number,
    hiddenLayers: p.hiddenLayers as number[],
    hiddenActivation: p.hiddenActivation as MlpHiddenAct,
    leakySlope: p.leakySlope as number,
    eluAlpha: p.eluAlpha as number,
    epochs: p.epochs as number,
    batchSize: p.batchSize as number,
    learningRate: p.learningRate as number,
    optimizer: p.optimizer as MlpOptimizer,
    beta1: p.beta1 as number,
    beta2: p.beta2 as number,
    eps: p.eps as number,
    weightDecay: p.weightDecay as number,
    momentum: p.momentum as number,
    dampening: p.dampening as number,
    nesterov: p.nesterov as boolean,
    amsgrad: p.amsgrad as boolean,
    rmsCentered: p.rmsCentered as boolean,
    lrDecay: p.lrDecay as number,
    shuffle: p.shuffle as boolean,
    loss: p.loss as MlpRegressionLoss,
    huberDelta: p.huberDelta as number,
    dropout: p.dropout as number,
    l1Penalty: p.l1Penalty as number,
    l2Penalty: p.l2Penalty as number,
    gradClip: p.gradClip as boolean,
    gradClipMaxNorm: p.gradClipMaxNorm as number,
    batchNorm: p.batchNorm as boolean,
    bnMomentum: p.bnMomentum as number,
    bnEps: p.bnEps as number,
    lrSchedule: p.lrSchedule as MlpLrSchedule,
    scheduleStep: p.scheduleStep as number,
    scheduleGamma: p.scheduleGamma as number,
    scheduleExpGamma: p.scheduleExpGamma as number,
    schedulePlateauPatience: p.schedulePlateauPatience as number,
    scheduleCosineEtaMin: p.scheduleCosineEtaMin as number,
    earlyStopping: p.earlyStopping as boolean,
    patience: p.patience as number,
    minImprovement: p.minImprovement as number,
    validationFraction: p.earlyStopping ? (p.validationFraction as number) : 0,
    seed: seed(p),
    ...(nClasses !== undefined ? { nClasses } : {}),
  };
}

type MlpState = MlpFitResult & { kind: "mlp"; threshold?: number };

const mlp: AlgorithmSpec<MlpState> = {
  id: "mlp",
  version: 1,
  label: "Neural network (MLP)",
  family: "regression",
  needsTarget: true,
  doc: {
    summary: "Fully connected network trained by mini-batch gradient descent (or full-batch L-BFGS). The task follows the target: regression (MSE / MAE / Huber / Poisson / pinball / log-cosh) for a numeric target, softmax cross-entropy or focal loss for categories (sigmoid for two), with optional class weights and label smoothing.",
    reference: "PyTorch nn.Linear stack + torch.optim (parity tests)",
  },
  params: PARAMS,
  supports: { sampleWeight: false, classWeight: true, proba: true, decision: false },
  scaleSensitive: true,
  stateKinds: ["mlp"],
  resolveTask: (kind, nClasses) => (kind === "categorical" ? (nClasses <= 2 ? "binary" : "multiclass") : "regression"),
  fit(ex, d, p) {
    const task: MlpTask = d.task === "binary" || d.task === "multiclass" ? d.task : "regression";
    // Pause / resume: a fit that finished before the pause is replayed from the checkpoint;
    // the one in progress continues from its last chunk boundary.
    const rs = d.progress?.resume;
    const idx = rs ? rs.begin() : -1;
    const kept = rs?.finished(idx) as { result: MlpFitResult; prng: Uint8Array } | undefined;
    let fit: MlpFitResult;
    if (kept) {
      fit = kept.result;
      loadPrng(ex, kept.prng);
      d.progress?.onProgress?.(fit.history.length, fit.history.length, { loss: fit.history });
    } else {
      const partial = rs?.partial(idx) as MlpChunkState | undefined;
      fit = fitMlp(ex, d.X, d.y!, d.nFeatures, task, {
        ...options(p, task === "regression" ? undefined : d.nClasses),
        ...(d.progress ? { progress: d.progress } : {}),
        ...(rs ? { onChunkState: (st: MlpChunkState) => rs.onChunk(idx, st), resumeFrom: partial ?? null, chunkEvery: rs.every ?? 0 } : {}),
      });
      rs?.onFinished(idx, { result: fit, prng: savePrng(ex) });
    }
    const warnings: string[] = [];
    if (!Number.isFinite(fit.finalLoss)) warnings.push("Training loss is not finite (diverged): lower the learning rate or scale the features.");
    return { state: { kind: "mlp", ...fit, threshold: p.threshold as number }, converged: null, nIter: fit.history.length, warnings };
  },
  predict(ex, s, X) {
    const r = predictMlp(ex, X, s, s.threshold ?? FACTORY_MLP.threshold);
    if (s.task === "regression" || !r.proba) return { predictions: r.predictions };
    if (s.task === "binary") return { predictions: r.predictions, proba: twoColumn(r.proba), width: 2 };
    return { predictions: r.predictions, proba: r.proba, width: s.nOutputs };
  },
  introspect: (_ex, s) => ({ task: s.task, widths: s.widths, lossHistory: s.history, finalLoss: s.finalLoss, earlyStoppedEpoch: s.earlyStoppedEpoch, layerActivations: s.layerActivations ?? null, ...(s.lbfgsIterations !== undefined ? { lbfgsIterations: s.lbfgsIterations } : {}) }),
};

registerAlgorithm(mlp);
