/**
 * Host wrappers for Wasm dense MLP (PyTorch 2.15.0 locks).
 * M-10 dropout + BatchNorm, M-12 early stopping, M-13 LR schedules,
 * M-14 multi-output regression, F-50 pause/resume helpers.
 * Optimizers: SGD, Adam, AdamW, RMSprop, Adagrad, Adadelta (M-08/M-09).
 * Regression losses MSE/MAE/Huber; L1/L2 weight penalties; grad-clip (M-07/M-10).
 * No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64, writeI32, readI32 } from "./memory";
import { seedPrng, selectStream } from "./api";
import { hashNumbers, loadPrng, savePrng, type MlpChunkState } from "./mlp-checkpoint";
import { computeClassWeightMultipliers } from "./kernel-svm-api";
import { checkpoint, chunkEnds, type FitProgress } from "../core/progress";

export class MlpError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm MLP ${label} failed with code ${code}`);
    this.name = "MlpError";
  }
}

export const MLP_TASK = {
  regression: 0,
  binary: 1,
  multiclass: 2,
} as const;

export const MLP_ACT = {
  linear: 0,
  relu: 1,
  leaky_relu: 2,
  sigmoid: 3,
  tanh: 4,
  elu: 5,
  gelu: 6,
  selu: 7,
  silu: 8,
  mish: 9,
  softplus: 10,
  hardswish: 11,
  hardtanh: 12,
  softsign: 13,
} as const;

/** Weight initialisation schemes (Wasm ids). "auto": factory, or LeCun normal when every hidden layer is SELU. */
export const MLP_INIT = {
  default: 0,
  he_normal: 1,
  he_uniform: 2,
  glorot_normal: 3,
  glorot_uniform: 4,
  lecun_normal: 5,
  lecun_uniform: 6,
  torch_default: 7,
} as const;

export const MLP_OPT = {
  sgd: 0,
  adam: 1,
  adamw: 2,
  rmsprop: 3,
  adagrad: 4,
  adadelta: 5,
  nadam: 6,
  radam: 7,
  adamax: 8,
  /** Full-batch torch.optim.LBFGS (mlpFitLbfgs); epochs = max_iter. */
  lbfgs: 9,
} as const;

export const MLP_LOSS = {
  mse: 0,
  mae: 1,
  huber: 2,
  poisson: 3,
  pinball: 4,
  log_cosh: 5,
} as const;

export const MLP_SCHED = {
  none: 0,
  step: 1,
  exponential: 2,
  plateau: 3,
  /** CosineAnnealingLR: T_max=scheduleStep, eta_min=scheduleGamma. */
  cosine: 4,
  /** CosineAnnealingWarmRestarts: T_0 = scheduleStep, T_mult, eta_min = scheduleCosineEtaMin. */
  cosine_restarts: 5,
  /** LinearLR: factor 1 → scheduleLinearEndFactor over scheduleStep epochs. */
  linear: 6,
  /** OneCycleLR per batch; max_lr = learningRate. */
  one_cycle: 7,
} as const;

export const FACTORY_MLP = {
  hiddenLayers: [32, 16, 8] as const,
  hiddenActivation: "relu" as const,
  optimizer: "adam" as const,
  learningRate: 0.001,
  batchSize: 32,
  epochs: 100,
  shuffle: true,
  beta1: 0.9,
  beta2: 0.999,
  eps: 1e-8,
  weightDecay: 0,
  momentum: 0,
  dampening: 0,
  nesterov: false,
  leakySlope: 0.01,
  eluAlpha: 1.0,
  threshold: 0.5,
  seed: 0n,
  /** M-07 regression loss (classification ignores) */
  loss: "mse" as const,
  huberDelta: 1.0,
  /** M-10 factory */
  dropout: 0,
  l1Penalty: 0,
  l2Penalty: 0,
  gradClip: false,
  gradClipMaxNorm: 1.0,
  batchNorm: false,
  bnMomentum: 0.1,
  bnEps: 1e-5,
  /** M-13 factory */
  lrSchedule: "none" as const,
  scheduleStep: 10,
  scheduleGamma: 0.1,
  scheduleExpGamma: 0.99,
  schedulePlateauFactor: 0.1,
  schedulePlateauPatience: 5,
  /** M-14 */
  nOutputs: 1,
  /** M-12 factory */
  earlyStopping: false,
  patience: 5,
  minImprovement: 0,
  validationFraction: 0,
} as const;

/** Per-optimizer factory defaults when the user switches optimizer (M-08/M-09). */
export const MLP_OPT_DEFAULTS = {
  sgd: { learningRate: 0.001, eps: 1e-8, weightDecay: 0, beta1: 0.9, beta2: 0.999, momentum: 0 },
  adam: { learningRate: 0.001, eps: 1e-8, weightDecay: 0, beta1: 0.9, beta2: 0.999, momentum: 0 },
  adamw: {
    learningRate: 0.001,
    eps: 1e-8,
    weightDecay: 0.01,
    beta1: 0.9,
    beta2: 0.999,
    momentum: 0,
  },
  rmsprop: {
    learningRate: 0.01,
    eps: 1e-8,
    weightDecay: 0,
    beta1: 0.9,
    beta2: 0.99, // α
    momentum: 0,
  },
  adagrad: {
    learningRate: 0.01,
    eps: 1e-10,
    weightDecay: 0,
    beta1: 0.9,
    beta2: 0.999,
    momentum: 0,
  },
  adadelta: {
    learningRate: 1.0,
    eps: 1e-6,
    weightDecay: 0,
    beta1: 0.9,
    beta2: 0.9, // ρ
    momentum: 0,
  },
  nadam: { learningRate: 0.002, eps: 1e-8, weightDecay: 0, beta1: 0.9, beta2: 0.999, momentum: 0 },
  radam: { learningRate: 0.001, eps: 1e-8, weightDecay: 0, beta1: 0.9, beta2: 0.999, momentum: 0 },
  adamax: { learningRate: 0.002, eps: 1e-8, weightDecay: 0, beta1: 0.9, beta2: 0.999, momentum: 0 },
  lbfgs: { learningRate: 1.0, eps: 1e-8, weightDecay: 0, beta1: 0.9, beta2: 0.999, momentum: 0 },
} as const;

export type MlpTask = "regression" | "binary" | "multiclass";
export type MlpHiddenAct =
  | "linear"
  | "relu"
  | "leaky_relu"
  | "sigmoid"
  | "tanh"
  | "elu"
  | "gelu"
  | "selu"
  | "silu"
  | "mish"
  | "softplus"
  | "hardswish"
  | "hardtanh"
  | "softsign";
export type MlpInit = "auto" | keyof typeof MLP_INIT;
export type MlpOptimizer =
  | "sgd"
  | "adam"
  | "adamw"
  | "rmsprop"
  | "adagrad"
  | "adadelta"
  | "nadam"
  | "radam"
  | "adamax"
  | "lbfgs";
export type MlpRegressionLoss = "mse" | "mae" | "huber" | "poisson" | "pinball" | "log_cosh";
export type MlpClassificationLoss = "cross_entropy" | "focal";
export type MlpLrSchedule =
  | "none"
  | "step"
  | "exponential"
  | "plateau"
  | "cosine"
  | "cosine_restarts"
  | "linear"
  | "one_cycle";

export interface MlpFitResult {
  params: number[];
  widths: number[];
  nLayers: number;
  task: MlpTask;
  nFeatures: number;
  nOutputs: number;
  classes: number[] | null;
  history: number[];
  finalLoss: number;
  hiddenActivation: MlpHiddenAct;
  dropout: number;
  earlyStoppedEpoch: number | null;
  adamT: number;
  batchNorm: boolean;
  bnEps: number;
  bnRunning: number[] | null;
  bnSkippedBatches: number;
  /** Activation shape parameters used in training (predict must use the same). */
  leakySlope?: number;
  eluAlpha?: number;
  /** Per-hidden-layer activations when they differ from hiddenActivation (predict needs them). */
  layerActivations?: MlpHiddenAct[] | null;
  /** Regression loss used in training ("poisson" ⇒ predictions are exp(output)). */
  loss?: MlpRegressionLoss;
  optimizer?: MlpOptimizer;
  /** L-BFGS: iterations run. */
  lbfgsIterations?: number;
}

export interface MlpFitOptions {
  hiddenLayers?: number[];
  hiddenActivation?: MlpHiddenAct;
  optimizer?: MlpOptimizer;
  learningRate?: number;
  batchSize?: number;
  epochs?: number;
  shuffle?: boolean;
  beta1?: number;
  beta2?: number;
  eps?: number;
  weightDecay?: number;
  momentum?: number;
  /**
   * Adagrad only: PyTorch `lr_decay` (ABI reuses the momentum slot; Adagrad
   * has no momentum). Ignored for other optimizers.
   */
  lrDecay?: number;
  /** Adam and AdamW: PyTorch `amsgrad` (uses the third state buffer). */
  amsgrad?: boolean;
  /** RMSprop only: PyTorch `centered` (uses third state buffer). */
  rmsCentered?: boolean;
  dampening?: number;
  nesterov?: boolean;
  leakySlope?: number;
  eluAlpha?: number;
  seed?: bigint;
  nClasses?: number;
  /** M-14 multi-output regression target count (y length = m * nOutputs). */
  nOutputs?: number;
  dropout?: number;
  /** Regression loss (M-07); ignored for classification. */
  loss?: MlpRegressionLoss;
  huberDelta?: number;
  /** L1/L2 on weights not biases (M-10); distinct from optimizer weightDecay. */
  l1Penalty?: number;
  l2Penalty?: number;
  /** Global L2 grad clip (M-10); factory off. */
  gradClip?: boolean;
  gradClipMaxNorm?: number;
  /** M-10 BatchNorm on hidden layers; factory off. */
  batchNorm?: boolean;
  bnMomentum?: number;
  bnEps?: number;
  /** M-13 LR schedule; factory none. */
  lrSchedule?: MlpLrSchedule;
  scheduleStep?: number;
  /** Step decay gamma (factory 0.1) or plateau factor. */
  scheduleGamma?: number;
  /** CosineAnnealingLR eta_min (factory 0); only when lrSchedule=cosine. */
  scheduleCosineEtaMin?: number;
  /** Exponential decay gamma (factory 0.99). */
  scheduleExpGamma?: number;
  schedulePlateauPatience?: number;
  earlyStopping?: boolean;
  patience?: number;
  minImprovement?: number;
  /** Fraction of training rows held out for early stopping (seeded random holdout). */
  validationFraction?: number;
  /** Classification only: stratify the early-stopping holdout by class (default true, as sklearn). */
  validationStratify?: boolean;
  /** Explicit validation matrices override validationFraction. */
  Xval?: number[];
  yval?: number[];
  /** Per-hidden-layer activation (length = hidden layers); null entries use hiddenActivation. */
  layerActivations?: (MlpHiddenAct | null)[];
  /** Per-hidden-layer dropout rate; null entries use dropout. */
  layerDropout?: (number | null)[];
  /** Dropout on SELU layers is AlphaDropout (default true). */
  alphaDropout?: boolean;
  /** Weight initialisation (default "auto"). */
  init?: MlpInit;
  /** Classification: per-class weights (by class label) or "balanced"; weighted mean over the batch (PyTorch CrossEntropyLoss weight). */
  classWeight?: Record<number, number> | "balanced" | null;
  /** Classification: label smoothing ε (PyTorch CrossEntropyLoss; binary targets y(1−ε)+ε/2). */
  labelSmoothing?: number;
  classificationLoss?: MlpClassificationLoss;
  focalGamma?: number;
  /** Pinball loss quantile τ. */
  quantile?: number;
  /** NAdam momentum_decay (PyTorch 4e-3). */
  nadamMomentumDecay?: number;
  /** Linear warm-up epochs before the schedule (LinearLR start factor → 1). */
  warmupEpochs?: number;
  warmupStartFactor?: number;
  /** CosineAnnealingWarmRestarts T_mult (integer ≥ 1). */
  scheduleTMult?: number;
  /** LinearLR end factor (start factor 1). */
  scheduleLinearEndFactor?: number;
  oneCyclePctStart?: number;
  oneCycleDivFactor?: number;
  oneCycleFinalDivFactor?: number;
  oneCycleCycleMomentum?: boolean;
  oneCycleBaseMomentum?: number;
  oneCycleMaxMomentum?: number;
  /** Epochs run in chunks with progress / cancel between them (not L-BFGS). */
  progress?: FitProgress;
  /** Pause / resume: full training state at each chunk boundary (not L-BFGS). */
  onChunkState?: (state: MlpChunkState) => void;
  /** Continue from a chunk-boundary state of this same fit (same data, settings and seed). */
  resumeFrom?: MlpChunkState | null;
  /** Also a chunk boundary at every multiple of this many epochs (the result does not change). */
  chunkEvery?: number;
  /** L-BFGS (torch.optim.LBFGS): history_size, tolerances, line search. */
  lbfgsHistorySize?: number;
  lbfgsTolGrad?: number;
  lbfgsTolChange?: number;
  lbfgsLineSearch?: "none" | "backtracking";
}

function actId(a: MlpHiddenAct): number {
  const id = MLP_ACT[a];
  if (id === undefined) throw new Error(`unknown activation ${a}`);
  return id;
}

/** Set per-layer activations / dropout in Wasm (call mlpResetOptions after). */
function setLayerOptions(
  exports: EngineExports,
  nHidden: number,
  acts: (MlpHiddenAct | null)[] | null | undefined,
  drops: (number | null)[] | null | undefined,
  alphaDropout: boolean,
): void {
  if (acts && acts.length === 0) acts = null;
  if (drops && drops.length === 0) drops = null;
  if (acts == null && drops == null && !alphaDropout) return;
  if ((acts && acts.length !== nHidden) || (drops && drops.length !== nHidden)) {
    throw new Error(`per-layer settings need one entry per hidden layer (${nHidden})`);
  }
  const ap = alloc(exports, Math.max(nHidden, 1) * 4);
  const dp = alloc(exports, Math.max(nHidden, 1) * 8);
  writeI32(exports, ap, Array.from({ length: nHidden }, (_, i) => (acts?.[i] != null ? actId(acts[i]!) : -1)));
  writeF64(exports, dp, Array.from({ length: nHidden }, (_, i) => drops?.[i] ?? -1));
  const rc = exports.mlpSetLayerOptions(ap, dp, nHidden, alphaDropout ? 1 : 0);
  if (rc !== 0) throw new MlpError(rc, "mlpSetLayerOptions");
}
function optId(o: MlpOptimizer): number {
  return MLP_OPT[o];
}
function taskId(t: MlpTask): number {
  return MLP_TASK[t];
}
function lossId(l: MlpRegressionLoss): number {
  return MLP_LOSS[l];
}

function buildWidths(
  nFeatures: number,
  hidden: number[],
  nOut: number,
): number[] {
  return [nFeatures, ...hidden, nOut];
}

function scratchFitBytes(
  m: number,
  nLayers: number,
  maxW: number,
  batchSize: number,
  useBn: boolean,
): number {
  // indices[m i32] + pre + post + out + probs + delta + mask
  let n =
    m * 4 +
    (2 * nLayers * maxW + 2 * maxW + nLayers * maxW + nLayers * maxW) * 8;
  if (useBn) {
    // bnMean + bnInvStd + bnLin + bnXhat + saveLin/Xhat/Post/Mask + saveMean/InvStd
    n +=
      (2 * maxW +
        2 * batchSize * maxW +
        4 * batchSize * nLayers * maxW +
        2 * nLayers * maxW) *
      8;
  }
  return n;
}

function scratchPredictBytes(nLayers: number, maxW: number): number {
  return (2 * nLayers * maxW + 2 * maxW) * 8;
}

function asU64(v: number | bigint): bigint {
  return BigInt.asUintN(64, BigInt(v));
}

/**
 * Early-stopping holdout (sklearn MLP: train_test_split(random_state, stratify=y
 * for classifiers)). Rows are permuted with the seeded `mlp_shuffle` stream.
 * nVal = round(n · fraction) clipped to [1, n−1]. With `y` (class ids) the
 * holdout is stratified: each class gets its largest-remainder share of nVal,
 * taken in permuted order. Indices are returned sorted.
 */
export function splitValidationIndices(
  exports: EngineExports,
  n: number,
  fraction: number,
  seed: bigint,
  stratifyY: number[] | null = null,
): { trainIdx: number[]; valIdx: number[] } {
  if (!(fraction > 0) || !(fraction < 1) || n < 2) {
    return {
      trainIdx: Array.from({ length: n }, (_, i) => i),
      valIdx: [],
    };
  }
  const nVal = Math.max(1, Math.min(n - 1, Math.round(n * fraction)));
  seedPrng(exports, seed);
  selectStream(exports, "mlp_shuffle");
  const permPtr = alloc(exports, n * 4);
  writeI32(exports, permPtr, Array.from({ length: n }, (_, i) => i));
  const rcShuffle = exports.fisherYatesShuffleI32(permPtr, n);
  if (rcShuffle !== 0) throw new Error(`fisherYatesShuffleI32 failed with code ${rcShuffle}`);
  const perm = Array.from(readI32(exports, permPtr, n));
  let val: number[];
  if (stratifyY && stratifyY.length === n) {
    const byClass = new Map<number, number[]>();
    for (const i of perm) {
      const k = stratifyY[i]!;
      const list = byClass.get(k) ?? [];
      list.push(i);
      byClass.set(k, list);
    }
    const keys = [...byClass.keys()].sort((a, b) => a - b);
    const exact = keys.map((k) => (byClass.get(k)!.length * nVal) / n);
    const quota = exact.map((x) => Math.floor(x));
    let rem = nVal - quota.reduce((a, b) => a + b, 0);
    const order = exact
      .map((x, c) => ({ c, f: x - quota[c]! }))
      .sort((a, b) => b.f - a.f || a.c - b.c);
    for (const { c } of order) {
      if (rem <= 0) break;
      if (quota[c]! < byClass.get(keys[c]!)!.length) {
        quota[c]!++;
        rem--;
      }
    }
    val = keys.flatMap((k, c) => byClass.get(k)!.slice(0, quota[c]!));
  } else {
    val = perm.slice(0, nVal);
  }
  const valSet = new Set(val);
  const valIdx = [...valSet].sort((a, b) => a - b);
  const trainIdx = Array.from({ length: n }, (_, i) => i).filter((i) => !valSet.has(i));
  return { trainIdx, valIdx };
}

function gatherRows(
  X: number[],
  y: number[],
  nFeatures: number,
  idx: number[],
  yStride = 1,
): { X: number[]; y: number[] } {
  const Xo: number[] = [];
  const yo: number[] = [];
  for (const r of idx) {
    for (let c = 0; c < nFeatures; c++) Xo.push(X[r * nFeatures + c]!);
    for (let o = 0; o < yStride; o++) yo.push(y[r * yStride + o]!);
  }
  return { X: Xo, y: yo };
}

export function fitMlp(
  exports: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  task: MlpTask,
  options: MlpFitOptions = {},
): MlpFitResult {
  const m = X.length / nFeatures;
  if (!Number.isInteger(m)) throw new Error("X shape");

  const hidden = options.hiddenLayers
    ? [...options.hiddenLayers]
    : [...FACTORY_MLP.hiddenLayers];
  const hiddenActivation =
    options.hiddenActivation ?? FACTORY_MLP.hiddenActivation;
  const optimizer = options.optimizer ?? FACTORY_MLP.optimizer;
  const od = MLP_OPT_DEFAULTS[optimizer];
  const lr = options.learningRate ?? od.learningRate;
  const beta1 = options.beta1 ?? od.beta1;
  const beta2 = options.beta2 ?? od.beta2;
  const eps = options.eps ?? od.eps;
  const weightDecay = options.weightDecay ?? od.weightDecay;
  const momentum =
    optimizer === "adagrad"
      ? (options.lrDecay ?? 0)
      : (options.momentum ?? od.momentum);
  const batchSize = options.batchSize ?? FACTORY_MLP.batchSize;
  const epochs = options.epochs ?? FACTORY_MLP.epochs;
  const shuffle = options.shuffle ?? FACTORY_MLP.shuffle;
  const seed = options.seed ?? FACTORY_MLP.seed;
  const dropout = options.dropout ?? FACTORY_MLP.dropout;
  const earlyStopping = options.earlyStopping ?? FACTORY_MLP.earlyStopping;
  const patience = options.patience ?? FACTORY_MLP.patience;
  const minImprovement = options.minImprovement ?? FACTORY_MLP.minImprovement;
  const validationFraction =
    options.validationFraction ?? FACTORY_MLP.validationFraction;
  const batchNorm = options.batchNorm ?? FACTORY_MLP.batchNorm;
  const bnMomentum = options.bnMomentum ?? FACTORY_MLP.bnMomentum;
  const bnEps = options.bnEps ?? FACTORY_MLP.bnEps;
  const lrSchedule = options.lrSchedule ?? FACTORY_MLP.lrSchedule;

  let classes: number[] | null = null;
  let nOut = 1;
  let yTrainFull = y.slice();
  if (task === "multiclass") {
    if (y.length !== m) throw new Error("X/y shape");
    const set = new Set(y.map((v) => Math.trunc(v)));
    classes = Array.from(set).sort((a, b) => a - b);
    nOut = options.nClasses ?? classes.length;
    if (nOut < 2) throw new Error("multiclass needs >= 2 classes");
    const idx = new Map(classes.map((c, i) => [c, i]));
    yTrainFull = y.map((v) => idx.get(Math.trunc(v))!);
  } else if (task === "binary") {
    if (y.length !== m) throw new Error("X/y shape");
    classes = [0, 1];
  } else {
    nOut = options.nOutputs ?? FACTORY_MLP.nOutputs;
    if (nOut < 1) throw new Error("nOutputs >= 1");
    if (y.length !== m * nOut) throw new Error("X/y shape (multi-output)");
  }

  const yStride = task === "regression" ? nOut : 1;

  // ---- Engines plan 6.3 options ----
  const regLoss: MlpRegressionLoss = options.loss ?? FACTORY_MLP.loss;
  if (task === "regression" && regLoss === "poisson" && y.some((v) => !(v >= 0))) {
    throw new Error("Poisson loss needs a non-negative target");
  }
  let classWeightsArr: number[] | null = null;
  if (options.classWeight != null && task !== "regression") {
    const labs = classes!;
    const yLab = task === "multiclass" ? y.map((v) => Math.trunc(v)) : y;
    classWeightsArr = computeClassWeightMultipliers(labs, yLab, options.classWeight);
    while (classWeightsArr.length < Math.max(nOut, 2)) classWeightsArr.push(1);
  }
  const nHidden = hidden.length;
  const layerActs = options.layerActivations && options.layerActivations.length > 0 ? options.layerActivations : null;
  const resolvedActs: MlpHiddenAct[] = hidden.map((_, i) => layerActs?.[i] ?? hiddenActivation);
  const allSelu = nHidden > 0 && resolvedActs.every((a) => a === "selu");
  const initName: MlpInit = options.init ?? "auto";
  const initKind = initName === "auto" ? (allSelu ? MLP_INIT.lecun_normal : MLP_INIT.default) : MLP_INIT[initName];
  if (initKind === undefined) throw new Error(`unknown init ${initName}`);
  const isLbfgs = optimizer === "lbfgs";
  if (isLbfgs) {
    const anyLayerDrop = (options.layerDropout ?? []).some((v) => v != null && v > 0);
    if (batchNorm || dropout > 0 || anyLayerDrop || earlyStopping || lrSchedule !== "none" || (options.warmupEpochs ?? 0) > 0) {
      throw new Error("L-BFGS trains on the full batch: no BatchNorm, dropout, early stopping or learning-rate schedule");
    }
  }

  let Xfit = X;
  let yFit = yTrainFull;
  let Xval: number[] = options.Xval ?? [];
  let yVal: number[] = options.yval ?? [];

  if (earlyStopping) {
    if (Xval.length === 0) {
      const frac = validationFraction > 0 ? validationFraction : 0.1;
      const stratify =
        task !== "regression" && (options.validationStratify ?? true);
      const split = splitValidationIndices(
        exports,
        m,
        frac,
        seed,
        stratify ? yTrainFull : null,
      );
      if (split.valIdx.length < 1) {
        throw new Error(
          "Early stopping (M-12) requires a validation set or validationFraction > 0",
        );
      }
      const tr = gatherRows(X, yTrainFull, nFeatures, split.trainIdx, yStride);
      const va = gatherRows(X, yTrainFull, nFeatures, split.valIdx, yStride);
      Xfit = tr.X;
      yFit = tr.y;
      Xval = va.X;
      yVal = va.y;
    } else if (yVal.length !== (Xval.length / nFeatures) * yStride) {
      throw new Error("Xval/yval shape");
    }
  }

  const mFit = yFit.length / yStride;
  const mVal = yVal.length / Math.max(yStride, 1);
  if (!Number.isInteger(mFit) || (yVal.length > 0 && !Number.isInteger(mVal))) {
    throw new Error("y stride shape");
  }

  const widths = buildWidths(nFeatures, hidden, nOut);
  const nLayers = widths.length - 1;
  let maxW = 0;
  for (const w of widths) if (w > maxW) maxW = w;

  seedPrng(exports, seed);

  const widthsPtr = alloc(exports, widths.length * 4);
  writeI32(exports, widthsPtr, widths);
  const nParams = exports.mlpTotalParamCount(
    widthsPtr,
    nLayers,
    batchNorm ? 1 : 0,
  );
  const params = alloc(exports, nParams * 8);
  const grad = alloc(exports, nParams * 8);
  const mBuf = alloc(exports, nParams * 8);
  const vBuf = alloc(exports, nParams * 8);
  const sBuf = alloc(exports, nParams * 8);
  const amsgrad = options.amsgrad ? 1 : 0;
  const rmsCentered = options.rmsCentered ? 1 : 0;
  const bestParams = earlyStopping ? alloc(exports, nParams * 8) : 0;
  const scratch = alloc(
    exports,
    scratchFitBytes(mFit, nLayers, maxW, batchSize, batchNorm),
  );
  const history = alloc(exports, epochs * 8);
  const outLoss = alloc(exports, 8);
  const outAdamT = alloc(exports, 4);
  const outStopped = alloc(exports, 4);
  const outBnSkipped = alloc(exports, 4);

  const nRun = batchNorm
    ? exports.mlpBnRunningCount(widthsPtr, nLayers)
    : 0;
  const bnRunningPtr = batchNorm ? alloc(exports, Math.max(nRun, 1) * 8) : 0;

  const xPtr = alloc(exports, Math.max(Xfit.length, 1) * 8);
  const yPtr = alloc(exports, Math.max(yFit.length, 1) * 8);
  writeF64(exports, xPtr, Xfit);
  writeF64(exports, yPtr, yFit);

  let xValPtr = 0;
  let yValPtr = 0;
  if (mVal > 0) {
    xValPtr = alloc(exports, Xval.length * 8);
    yValPtr = alloc(exports, yVal.length * 8);
    writeF64(exports, xValPtr, Xval);
    writeF64(exports, yValPtr, yVal);
  }

  let schedKind: number = MLP_SCHED.none;
  let schedStep = options.scheduleStep ?? FACTORY_MLP.scheduleStep;
  let schedGamma = options.scheduleGamma ?? FACTORY_MLP.scheduleGamma;
  let schedPat =
    options.schedulePlateauPatience ?? FACTORY_MLP.schedulePlateauPatience;
  if (lrSchedule === "step") {
    schedKind = MLP_SCHED.step;
  } else if (lrSchedule === "exponential") {
    schedKind = MLP_SCHED.exponential;
    schedGamma = options.scheduleExpGamma ?? FACTORY_MLP.scheduleExpGamma;
  } else if (lrSchedule === "plateau") {
    schedKind = MLP_SCHED.plateau;
    schedGamma =
      options.scheduleGamma ?? FACTORY_MLP.schedulePlateauFactor;
  } else if (lrSchedule === "cosine") {
    schedKind = MLP_SCHED.cosine;
    schedGamma = options.scheduleCosineEtaMin ?? 0;
  } else if (lrSchedule === "cosine_restarts") {
    schedKind = MLP_SCHED.cosine_restarts;
    schedGamma = options.scheduleCosineEtaMin ?? 0;
  } else if (lrSchedule === "linear") {
    schedKind = MLP_SCHED.linear;
    schedGamma = options.scheduleLinearEndFactor ?? 0;
  } else if (lrSchedule === "one_cycle") {
    schedKind = MLP_SCHED.one_cycle;
  }

  let rc = 0;
  let lbfgsIter = 0;
  try {
    setLayerOptions(exports, nHidden, layerActs, options.layerDropout, options.alphaDropout ?? true);
    let cwPtr = 0;
    if (classWeightsArr) {
      cwPtr = alloc(exports, classWeightsArr.length * 8);
      writeF64(exports, cwPtr, classWeightsArr);
    }
    const focal = task !== "regression" && options.classificationLoss === "focal";
    const rcT = exports.mlpSetTrainingOptions(
      initKind,
      cwPtr,
      classWeightsArr?.length ?? 0,
      task !== "regression" ? (options.labelSmoothing ?? 0) : 0,
      focal ? 1 : 0,
      options.focalGamma ?? 2,
      options.quantile ?? 0.5,
      options.nadamMomentumDecay ?? 0.004,
    );
    if (rcT !== 0) throw new MlpError(rcT, "mlpSetTrainingOptions");
    const rcS = exports.mlpSetScheduleOptions(
      options.warmupEpochs ?? 0,
      options.warmupStartFactor ?? 1 / 3,
      options.scheduleTMult ?? 1,
      options.oneCyclePctStart ?? 0.3,
      options.oneCycleDivFactor ?? 25,
      options.oneCycleFinalDivFactor ?? 1e4,
      (options.oneCycleCycleMomentum ?? true) ? 1 : 0,
      options.oneCycleBaseMomentum ?? 0.85,
      options.oneCycleMaxMomentum ?? 0.95,
    );
    if (rcS !== 0) throw new MlpError(rcS, "mlpSetScheduleOptions");
    if (isLbfgs) {
      const H = options.lbfgsHistorySize ?? 100;
      const work = alloc(exports, ((2 * H + 4) * nParams + 2 * H) * 8);
      const outIter = alloc(exports, 4);
      rc = exports.mlpFitLbfgs(
        xPtr,
        yPtr,
        mFit,
        widthsPtr,
        nLayers,
        actId(hiddenActivation),
        taskId(task),
        options.leakySlope ?? FACTORY_MLP.leakySlope,
        options.eluAlpha ?? FACTORY_MLP.eluAlpha,
        params,
        grad,
        scratch,
        work,
        history,
        outLoss,
        outIter,
        epochs,
        H,
        lr,
        options.lbfgsTolGrad ?? 1e-7,
        options.lbfgsTolChange ?? 1e-9,
        (options.lbfgsLineSearch ?? "backtracking") === "backtracking" ? 1 : 0,
        lossId(regLoss),
        options.huberDelta ?? FACTORY_MLP.huberDelta,
        options.l1Penalty ?? FACTORY_MLP.l1Penalty,
        options.l2Penalty ?? FACTORY_MLP.l2Penalty,
        0,
      );
      lbfgsIter = readI32(exports, outIter, 1)[0]!;
    } else {
      const call = (sk: number, at: number, st: number) => exports.mlpFit(
        xPtr,
        yPtr,
        mFit,
        widthsPtr,
        nLayers,
        actId(hiddenActivation),
        taskId(task),
        options.leakySlope ?? FACTORY_MLP.leakySlope,
        options.eluAlpha ?? FACTORY_MLP.eluAlpha,
        optId(optimizer),
        lr,
        beta1,
        beta2,
        eps,
        weightDecay,
        momentum,
        options.dampening ?? FACTORY_MLP.dampening,
        (options.nesterov ?? FACTORY_MLP.nesterov) ? 1 : 0,
        batchSize,
        epochs,
        shuffle ? 1 : 0,
        params,
        grad,
        mBuf,
        vBuf,
        scratch,
        history,
        outLoss,
        dropout,
        earlyStopping ? 1 : 0,
        patience,
        minImprovement,
        xValPtr,
        yValPtr,
        mVal,
        bestParams,
        sk,
        at,
        st,
        outAdamT,
        outStopped,
        lossId(regLoss),
        options.huberDelta ?? FACTORY_MLP.huberDelta,
        options.l1Penalty ?? FACTORY_MLP.l1Penalty,
        options.l2Penalty ?? FACTORY_MLP.l2Penalty,
        (options.gradClip ?? FACTORY_MLP.gradClip) ? 1 : 0,
        options.gradClipMaxNorm ?? FACTORY_MLP.gradClipMaxNorm,
        batchNorm ? 1 : 0,
        bnMomentum,
        bnEps,
        bnRunningPtr,
        schedKind,
        schedStep,
        schedGamma,
        schedPat,
        outBnSkipped,
        sBuf,
        amsgrad,
        rmsCentered,
      );
      if ((options.progress || options.onChunkState || options.resumeFrom) && epochs > 1) {
        // Epochs in chunks with progress / cancel between them (identical to one call:
        // the kernel keeps early-stopping / schedule state and the row order between chunks).
        // Pause / resume: the full state is read out at each boundary and can be written back.
        const signature = [widths.join("x"), mFit, mVal, epochs, batchSize, optimizer, seed, nParams, batchNorm ? 1 : 0, earlyStopping ? 1 : 0, hashNumbers(Xfit), hashNumbers(yFit)].join("|");
        const loopPtr = alloc(exports, 8 * 8);
        let st = 0;
        const r = options.resumeFrom;
        if (r) {
          if (r.kind !== "mlp-chunk" || r.signature !== signature) throw new Error("The checkpoint does not match this training: the data, the network or the settings changed.");
          writeF64(exports, params, r.params);
          writeF64(exports, grad, r.grad);
          writeF64(exports, mBuf, r.m);
          writeF64(exports, vBuf, r.v);
          writeF64(exports, sBuf, r.s);
          if (bestParams && r.best) writeF64(exports, bestParams, r.best);
          if (bnRunningPtr && r.bn) writeF64(exports, bnRunningPtr, r.bn);
          writeI32(exports, scratch, r.indices);
          writeF64(exports, history, r.history);
          writeI32(exports, outAdamT, [r.adamT]);
          writeF64(exports, loopPtr, r.loop);
          exports.mlpSetResume(loopPtr);
          loadPrng(exports, r.prng);
          st = r.epoch;
          options.progress?.onProgress?.(st, epochs, { loss: Array.from(r.history) });
        }
        for (const end of chunkEnds(epochs, 20, options.chunkEvery ?? 0)) {
          if (end <= st) continue;
          const c = exports.mlpSetChunk(end);
          if (c !== 0) throw new MlpError(c, "mlpSetChunk");
          rc = call(st > 0 ? 1 : 0, st > 0 ? readI32(exports, outAdamT, 1)[0]! : 0, st);
          if (rc !== 0) break;
          const stopped = earlyStopping && readI32(exports, outStopped, 1)[0]! < epochs;
          if (options.onChunkState && end < epochs && !stopped) {
            exports.mlpGetResume(loopPtr);
            options.onChunkState({
              kind: "mlp-chunk",
              version: 1,
              signature,
              epoch: end,
              epochs,
              adamT: readI32(exports, outAdamT, 1)[0]!,
              params: readF64(exports, params, nParams),
              grad: readF64(exports, grad, nParams),
              m: readF64(exports, mBuf, nParams),
              v: readF64(exports, vBuf, nParams),
              s: readF64(exports, sBuf, nParams),
              best: bestParams ? readF64(exports, bestParams, nParams) : null,
              bn: bnRunningPtr ? readF64(exports, bnRunningPtr, nRun) : null,
              indices: readI32(exports, scratch, mFit),
              history: readF64(exports, history, end),
              loop: readF64(exports, loopPtr, 8),
              prng: savePrng(exports),
            });
          }
          // Loss history so far (one value per finished epoch): the live loss curve.
          checkpoint(options.progress, end, epochs, { loss: Array.from(readF64(exports, history, end)) });
          if (stopped) break;
          st = end;
        }
      } else rc = call(0, 0, 0);
    }
  } finally {
    exports.mlpResetOptions();
  }
  if (rc !== 0) throw new MlpError(rc, "mlpFit");

  const stoppedEpoch = isLbfgs ? epochs : readI32(exports, outStopped, 1)[0]!;
  const histAll = Array.from(readF64(exports, history, epochs));
  const hist = isLbfgs
    ? histAll.slice(0, lbfgsIter)
    : earlyStopping && stoppedEpoch < epochs
      ? histAll.slice(0, stoppedEpoch)
      : histAll;

  return {
    params: Array.from(readF64(exports, params, nParams)),
    widths,
    nLayers,
    task,
    nFeatures,
    nOutputs: nOut,
    classes,
    history: hist,
    finalLoss: readF64(exports, outLoss, 1)[0]!,
    hiddenActivation,
    dropout,
    earlyStoppedEpoch:
      earlyStopping && stoppedEpoch < epochs ? stoppedEpoch : null,
    adamT: isLbfgs ? 0 : readI32(exports, outAdamT, 1)[0]!,
    batchNorm,
    bnEps,
    bnRunning: batchNorm
      ? Array.from(readF64(exports, bnRunningPtr, nRun))
      : null,
    bnSkippedBatches: isLbfgs ? 0 : readI32(exports, outBnSkipped, 1)[0]!,
    leakySlope: options.leakySlope ?? FACTORY_MLP.leakySlope,
    eluAlpha: options.eluAlpha ?? FACTORY_MLP.eluAlpha,
    layerActivations: layerActs ? resolvedActs : null,
    ...(task === "regression" ? { loss: regLoss } : {}),
    optimizer,
    ...(isLbfgs ? { lbfgsIterations: lbfgsIter } : {}),
  };
}

export function predictMlp(
  exports: EngineExports,
  X: number[],
  fit: MlpFitResult,
  threshold: number = FACTORY_MLP.threshold,
): { predictions: number[]; proba: number[] | null } {
  const m = X.length / fit.nFeatures;
  if (!Number.isInteger(m)) throw new Error("X shape");
  let maxW = 0;
  for (const w of fit.widths) if (w > maxW) maxW = w;

  const widthsPtr = alloc(exports, fit.widths.length * 4);
  writeI32(exports, widthsPtr, fit.widths);
  const params = alloc(exports, fit.params.length * 8);
  writeF64(exports, params, fit.params);
  const xPtr = alloc(exports, Math.max(X.length, 1) * 8);
  if (X.length) writeF64(exports, xPtr, X);
  const scratch = alloc(exports, scratchPredictBytes(fit.nLayers, maxW));
  const predLen =
    fit.task === "regression" ? m * fit.nOutputs : m;
  const outPred = alloc(exports, Math.max(predLen, 1) * 8);
  const probaLen =
    fit.task === "binary"
      ? m
      : fit.task === "multiclass"
        ? m * fit.nOutputs
        : 0;
  const outProba = probaLen > 0 ? alloc(exports, probaLen * 8) : 0;

  let bnRunningPtr = 0;
  if (fit.batchNorm && fit.bnRunning) {
    bnRunningPtr = alloc(exports, fit.bnRunning.length * 8);
    writeF64(exports, bnRunningPtr, fit.bnRunning);
  }

  let rc = 0;
  try {
    setLayerOptions(exports, fit.nLayers - 1, fit.layerActivations, null, false);
    rc = exports.mlpPredict(
      xPtr,
      m,
      widthsPtr,
      fit.nLayers,
      params,
      actId(fit.hiddenActivation),
      taskId(fit.task),
      fit.leakySlope ?? FACTORY_MLP.leakySlope,
      fit.eluAlpha ?? FACTORY_MLP.eluAlpha,
      threshold,
      scratch,
      outPred,
      outProba,
      fit.batchNorm ? 1 : 0,
      fit.bnEps,
      bnRunningPtr,
    );
  } finally {
    exports.mlpResetOptions();
  }
  if (rc !== 0) throw new MlpError(rc, "mlpPredict");
  if (fit.task === "regression" && fit.loss === "poisson" && predLen > 0) {
    // the network outputs the log-rate
    const rcE = exports.vecExp(outPred, predLen, outPred);
    if (rcE !== 0) throw new MlpError(rcE, "vecExp");
  }

  let predictions = Array.from(readF64(exports, outPred, predLen));
  if (fit.task === "multiclass" && fit.classes) {
    predictions = predictions.map((i) => fit.classes![Math.trunc(i)]!);
  }
  const proba =
    probaLen > 0 ? Array.from(readF64(exports, outProba, probaLen)) : null;
  return { predictions, proba };
}

/** Closed-form linear MSE gradient (Wasm) for owner checks. */
export function linearMseGradSample(
  exports: EngineExports,
  x: number,
  y: number,
  w: number,
  b: number,
): { loss: number; gw: number; gb: number } {
  const outLoss = alloc(exports, 8);
  const outGw = alloc(exports, 8);
  const outGb = alloc(exports, 8);
  const rc = exports.mlpLinearMseGradSample(
    x,
    y,
    w,
    b,
    outLoss,
    outGw,
    outGb,
  );
  if (rc !== 0) throw new MlpError(rc, "mlpLinearMseGradSample");
  return {
    loss: readF64(exports, outLoss, 1)[0]!,
    gw: readF64(exports, outGw, 1)[0]!,
    gb: readF64(exports, outGb, 1)[0]!,
  };
}

/** PRNG snapshot for F-50 pause/resume. */
export interface PrngSnapshot {
  s0: bigint;
  s1: bigint;
  s2: bigint;
  s3: bigint;
}

export function capturePrng(exports: EngineExports): PrngSnapshot {
  return {
    s0: asU64(exports.prngState0()),
    s1: asU64(exports.prngState1()),
    s2: asU64(exports.prngState2()),
    s3: asU64(exports.prngState3()),
  };
}

export function restorePrng(exports: EngineExports, snap: PrngSnapshot): void {
  const rc = exports.prngSetState(snap.s0, snap.s1, snap.s2, snap.s3);
  if (rc !== 0) throw new MlpError(rc, "prngSetState");
}

/**
 * F-50 pause/resume session: finishes the current batch, preserves weights,
 * optimizer buffers, epoch index, and RNG state.
 */
export interface MlpPauseCheckpoint {
  params: number[];
  mBuf: number[];
  vBuf: number[];
  /** Third opt state: AdamW max_exp_avg_sq or RMSprop grad_avg. */
  sBuf: number[];
  adamT: number;
  epoch: number;
  batchStart: number;
  indices: number[];
  prng: PrngSnapshot;
  history: number[];
  widths: number[];
  nLayers: number;
  nFeatures: number;
  nOutputs: number;
  task: MlpTask;
  hiddenActivation: MlpHiddenAct;
  classes: number[] | null;
  dropout: number;
}

export type MlpEpochEndAction = "continue" | "pause_for_review";

export interface MlpEpochEndInfo {
  /** 1-based epoch index after the epoch finished. */
  epoch: number;
  loss: number;
}

export class MlpTrainController {
  private pauseRequested = false;
  private checkpoint: MlpPauseCheckpoint | null = null;
  /** Optional host hook after each full epoch (checkpoint schedule / review). */
  onEpochEnd: ((info: MlpEpochEndInfo) => MlpEpochEndAction) | null = null;

  requestPause(): void {
    this.pauseRequested = true;
  }

  get paused(): boolean {
    return this.checkpoint != null;
  }

  getCheckpoint(): MlpPauseCheckpoint | null {
    return this.checkpoint;
  }

  /**
   * Run or resume training. Returns when complete or paused after a batch.
   */
  run(
    exports: EngineExports,
    X: number[],
    y: number[],
    nFeatures: number,
    task: MlpTask,
    options: MlpFitOptions = {},
  ): { status: "completed" | "paused"; fit: MlpFitResult | null } {
    // Keep a pre-armed pause for a fresh run. Clear only when resuming so
    // the next batch is not immediately paused again (F-50).
    if (this.checkpoint) this.pauseRequested = false;
    const epochs = options.epochs ?? FACTORY_MLP.epochs;
    const batchSize = options.batchSize ?? FACTORY_MLP.batchSize;
    const shuffle = options.shuffle ?? FACTORY_MLP.shuffle;
    const dropout = options.dropout ?? FACTORY_MLP.dropout;
    const seed = options.seed ?? FACTORY_MLP.seed;
    const hidden = options.hiddenLayers
      ? [...options.hiddenLayers]
      : [...FACTORY_MLP.hiddenLayers];
    const hiddenActivation =
      options.hiddenActivation ?? FACTORY_MLP.hiddenActivation;
    const optimizer = options.optimizer ?? FACTORY_MLP.optimizer;
    const od = MLP_OPT_DEFAULTS[optimizer];
    const lr = options.learningRate ?? od.learningRate;
    const beta1 = options.beta1 ?? od.beta1;
    const beta2 = options.beta2 ?? od.beta2;
    const eps = options.eps ?? od.eps;
    const weightDecay = options.weightDecay ?? od.weightDecay;
    const momentum =
      optimizer === "adagrad"
        ? (options.lrDecay ?? 0)
        : (options.momentum ?? od.momentum);

    let classes: number[] | null = null;
    let nOut = 1;
    let yTrain = y.slice();
    if (task === "multiclass") {
      const set = new Set(y.map((v) => Math.trunc(v)));
      classes = Array.from(set).sort((a, b) => a - b);
      nOut = classes.length;
      const map = new Map(classes.map((c, i) => [c, i]));
      yTrain = y.map((v) => map.get(Math.trunc(v))!);
    } else if (task === "binary") classes = [0, 1];

    const m = yTrain.length;
    const widths = buildWidths(nFeatures, hidden, nOut);
    const nLayers = widths.length - 1;
    let maxW = 0;
    for (const w of widths) if (w > maxW) maxW = w;

    const cp = this.checkpoint;
    if (!cp) seedPrng(exports, seed);

    const widthsPtr = alloc(exports, widths.length * 4);
    writeI32(exports, widthsPtr, widths);
    const nParams = exports.mlpParamCount(widthsPtr, nLayers);
    const params = alloc(exports, nParams * 8);
    const grad = alloc(exports, nParams * 8);
    const mBuf = alloc(exports, nParams * 8);
    const vBuf = alloc(exports, nParams * 8);
    const sBuf = alloc(exports, nParams * 8);
    const amsgrad = options.amsgrad ? 1 : 0;
    const rmsCentered = options.rmsCentered ? 1 : 0;
    const xPtr = alloc(exports, X.length * 8);
    const yPtr = alloc(exports, yTrain.length * 8);
    writeF64(exports, xPtr, X);
    writeF64(exports, yPtr, yTrain);

    let adamT = 0;
    let epoch = 0;
    let batchStart = 0;
    let indices = Array.from({ length: m }, (_, i) => i);
    const history: number[] = cp ? [...cp.history] : [];

    if (cp) {
      writeF64(exports, params, cp.params);
      writeF64(exports, mBuf, cp.mBuf);
      writeF64(exports, vBuf, cp.vBuf);
      writeF64(exports, sBuf, cp.sBuf ?? new Array(nParams).fill(0));
      adamT = cp.adamT;
      epoch = cp.epoch;
      batchStart = cp.batchStart;
      indices = [...cp.indices];
      restorePrng(exports, cp.prng);
    } else {
      const rcInit = exports.mlpInitWeights(widthsPtr, nLayers, params);
      if (rcInit !== 0) throw new MlpError(rcInit, "mlpInitWeights");
    }

    const indicesPtr = alloc(exports, m * 4);
    writeI32(exports, indicesPtr, indices);
    const batchScratch = alloc(
      exports,
      (2 * nLayers * maxW + 2 * maxW + nLayers * maxW + nLayers * maxW) * 8,
    );
    const outAdam = alloc(exports, 4);
    const outLoss = alloc(exports, 8);

    for (; epoch < epochs; epoch++) {
      if (batchStart === 0 && shuffle) {
        selectStream(exports, "mlp_shuffle");
        for (let i = m - 1; i > 0; i--) {
          const j = Number(exports.prngNextBounded(BigInt(i + 1)));
          const tmp = indices[i]!;
          indices[i] = indices[j]!;
          indices[j] = tmp;
        }
        writeI32(exports, indicesPtr, indices);
      }

      let epochLoss = 0;
      let seen = 0;
      let start = batchStart;
      while (start < m) {
        let end = start + batchSize;
        if (end > m) end = m;
        const rc = exports.mlpTrainOneBatch(
          xPtr,
          yPtr,
          nFeatures,
          widthsPtr,
          nLayers,
          actId(hiddenActivation),
          taskId(task),
          options.leakySlope ?? FACTORY_MLP.leakySlope,
          options.eluAlpha ?? FACTORY_MLP.eluAlpha,
          optId(optimizer),
          lr,
          beta1,
          beta2,
          eps,
          weightDecay,
          momentum,
          options.dampening ?? FACTORY_MLP.dampening,
          (options.nesterov ?? FACTORY_MLP.nesterov) ? 1 : 0,
          params,
          grad,
          mBuf,
          vBuf,
          indicesPtr,
          start,
          end,
          dropout,
          batchScratch,
          adamT,
          outAdam,
          outLoss,
          lossId(options.loss ?? FACTORY_MLP.loss),
          options.huberDelta ?? FACTORY_MLP.huberDelta,
          options.l1Penalty ?? FACTORY_MLP.l1Penalty,
          options.l2Penalty ?? FACTORY_MLP.l2Penalty,
          (options.gradClip ?? FACTORY_MLP.gradClip) ? 1 : 0,
          options.gradClipMaxNorm ?? FACTORY_MLP.gradClipMaxNorm,
          sBuf,
          amsgrad,
          rmsCentered,
        );
        if (rc !== 0) throw new MlpError(rc, "mlpTrainOneBatch");
        adamT = readI32(exports, outAdam, 1)[0]!;
        const bl = readF64(exports, outLoss, 1)[0]!;
        epochLoss += bl * (end - start);
        seen += end - start;
        start = end;

        if (this.pauseRequested) {
          this.checkpoint = {
            params: Array.from(readF64(exports, params, nParams)),
            mBuf: Array.from(readF64(exports, mBuf, nParams)),
            vBuf: Array.from(readF64(exports, vBuf, nParams)),
            sBuf: Array.from(readF64(exports, sBuf, nParams)),
            adamT,
            epoch,
            batchStart: start,
            indices: [...indices],
            prng: capturePrng(exports),
            history: [...history],
            widths,
            nLayers,
            nFeatures,
            nOutputs: nOut,
            task,
            hiddenActivation,
            classes,
            dropout,
          };
          return { status: "paused", fit: null };
        }
      }
      batchStart = 0;
      const epochMean = epochLoss / Math.max(seen, 1);
      history.push(epochMean);

      if (this.onEpochEnd) {
        const action = this.onEpochEnd({
          epoch: epoch + 1,
          loss: epochMean,
        });
        if (action === "pause_for_review") {
          this.checkpoint = {
            params: Array.from(readF64(exports, params, nParams)),
            mBuf: Array.from(readF64(exports, mBuf, nParams)),
            vBuf: Array.from(readF64(exports, vBuf, nParams)),
            sBuf: Array.from(readF64(exports, sBuf, nParams)),
            adamT,
            epoch: epoch + 1,
            batchStart: 0,
            indices: [...indices],
            prng: capturePrng(exports),
            history: [...history],
            widths,
            nLayers,
            nFeatures,
            nOutputs: nOut,
            task,
            hiddenActivation,
            classes,
            dropout,
          };
          return { status: "paused", fit: null };
        }
      }
    }

    this.checkpoint = null;
    return {
      status: "completed",
      fit: {
        params: Array.from(readF64(exports, params, nParams)),
        widths,
        nLayers,
        task,
        nFeatures,
        nOutputs: nOut,
        classes,
        history,
        finalLoss: history[history.length - 1] ?? NaN,
        hiddenActivation,
        dropout,
        earlyStoppedEpoch: null,
        adamT,
        batchNorm: false,
        bnEps: FACTORY_MLP.bnEps,
        bnRunning: null,
        bnSkippedBatches: 0,
        leakySlope: options.leakySlope ?? FACTORY_MLP.leakySlope,
        eluAlpha: options.eluAlpha ?? FACTORY_MLP.eluAlpha,
      },
    };
  }
}
