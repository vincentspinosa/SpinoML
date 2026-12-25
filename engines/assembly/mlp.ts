/**
 * Dense MLP — from-scratch binary64 (A-MLP).
 * Reference: PyTorch 2.15.0 activations / losses / optimizers (decision register M-*).
 *
 * Factory path (M-02…M-08, M-11, M-16):
 *   hidden 32→16→8, ReLU, He normal; output Glorot uniform, bias 0
 *   Adam β=(0.9,0.999) ε=1e-8 wd=0 amsgrad=false; lr=0.001; batch=32; epochs=100
 *   shuffle each epoch (mlp_shuffle stream); last incomplete batch kept
 *   tasks: regression MSE+Linear; binary BCE+Sigmoid; multiclass sparse-CE+Softmax
 *
 * Optimizers (M-08/M-09): SGD(+momentum/Nesterov), Adam, AdamW (decoupled wd),
 * RMSprop (α via beta2, centered deferred), Adagrad (lr_decay=0), Adadelta (ρ via beta2).
 * Regression losses (M-07): MSE (factory), MAE, Huber (δ factory 1.0; PyTorch HuberLoss).
 * Regularization (M-10): L1/L2 penalties on weights not biases; global L2 grad-clip
 * (factory off, max_norm=1.0). Optimizer weight_decay remains separate (M-08).
 * BatchNorm (M-10/M-11): hidden Linear→BN→Act; train batch stats; running momentum 0.1,
 * eps 1e-5; affine γ=1 β=0; B=1 batches skipped when BN on. Inference uses running.
 * Schedules (M-13): none | step (step=10, γ=0.1) | exponential (γ=0.99) |
 * reduce-on-plateau (patience=5, factor=0.1). Cosine deferred.
 * Multi-output regression (M-14): mean reduction across outputs; multilabel forbidden.
 *
 * CosineAnnealingLR + Adagrad lr_decay + AdamW amsgrad + RMSprop centered
 * (third state buffer sBuf). BN affine=false / track_running_stats=false
 * still open when not yet proven.
 *
 * No JS numerical fallback.
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, ERR_CONVERGENCE } from "./kernels";
import {
  prngNextF64,
  prngNextBounded,
  prngIsSeeded,
  prngSelectStream,
  prngUseStream,
  STREAM_MLP_SHUFFLE,
  STREAM_MLP_INIT,
  STREAM_MLP_DROPOUT,
} from "./prng";

export const MLP_TASK_REGRESSION: i32 = 0;
export const MLP_TASK_BINARY: i32 = 1;
export const MLP_TASK_MULTICLASS: i32 = 2;

export const MLP_ACT_LINEAR: i32 = 0;
export const MLP_ACT_RELU: i32 = 1;
export const MLP_ACT_LEAKY_RELU: i32 = 2;
export const MLP_ACT_SIGMOID: i32 = 3;
export const MLP_ACT_TANH: i32 = 4;
export const MLP_ACT_ELU: i32 = 5;
/** Engines plan 6.3 activations (PyTorch definitions). */
export const MLP_ACT_GELU: i32 = 6; // exact (erf), approximate='none'
export const MLP_ACT_SELU: i32 = 7;
export const MLP_ACT_SILU: i32 = 8;
export const MLP_ACT_MISH: i32 = 9;
export const MLP_ACT_SOFTPLUS: i32 = 10; // beta=1, threshold=20
export const MLP_ACT_HARDSWISH: i32 = 11;
export const MLP_ACT_HARDTANH: i32 = 12; // [-1, 1]
export const MLP_ACT_SOFTSIGN: i32 = 13;

export const MLP_OPT_SGD: i32 = 0;
export const MLP_OPT_ADAM: i32 = 1;
export const MLP_OPT_ADAMW: i32 = 2;
export const MLP_OPT_RMSPROP: i32 = 3;
export const MLP_OPT_ADAGRAD: i32 = 4;
export const MLP_OPT_ADADELTA: i32 = 5;
/** Engines plan 6.3 optimizers (PyTorch NAdam / RAdam / Adamax). L-BFGS is mlpFitLbfgs. */
export const MLP_OPT_NADAM: i32 = 6;
export const MLP_OPT_RADAM: i32 = 7;
export const MLP_OPT_ADAMAX: i32 = 8;

/** Regression loss kinds (M-07). Classification ignores this. */
export const MLP_LOSS_MSE: i32 = 0;
export const MLP_LOSS_MAE: i32 = 1;
export const MLP_LOSS_HUBER: i32 = 2;
/** PoissonNLLLoss(log_input=True, full=False): the output is the log-rate. */
export const MLP_LOSS_POISSON: i32 = 3;
/** Pinball (quantile) loss; τ from mlpSetTrainingOptions. */
export const MLP_LOSS_PINBALL: i32 = 4;
export const MLP_LOSS_LOGCOSH: i32 = 5;

/** Weight initialisation (mlpSetTrainingOptions). DEFAULT = He normal hidden + Glorot uniform output. */
export const MLP_INIT_DEFAULT: i32 = 0;
export const MLP_INIT_HE_NORMAL: i32 = 1;
export const MLP_INIT_HE_UNIFORM: i32 = 2;
export const MLP_INIT_GLOROT_NORMAL: i32 = 3;
export const MLP_INIT_GLOROT_UNIFORM: i32 = 4;
export const MLP_INIT_LECUN_NORMAL: i32 = 5;
export const MLP_INIT_LECUN_UNIFORM: i32 = 6;
/** nn.Linear default: kaiming_uniform(a=√5) ⇒ U(±1/√fanIn) for weights and biases. */
export const MLP_INIT_TORCH: i32 = 7;

/** LR schedule kinds (M-13). Factory none. */
export const MLP_SCHED_NONE: i32 = 0;
export const MLP_SCHED_STEP: i32 = 1;
export const MLP_SCHED_EXP: i32 = 2;
export const MLP_SCHED_PLATEAU: i32 = 3;
/** CosineAnnealingLR: T_max=stepSize, eta_min=gamma (PyTorch). */
export const MLP_SCHED_COSINE: i32 = 4;
/** CosineAnnealingWarmRestarts: T_0=stepSize, eta_min=gamma, T_mult from mlpSetScheduleOptions. */
export const MLP_SCHED_COSINE_RESTARTS: i32 = 5;
/** LinearLR(start_factor=1, end_factor=gamma, total_iters=stepSize). */
export const MLP_SCHED_LINEAR: i32 = 6;
/** OneCycleLR (per batch; max_lr = lr), options from mlpSetScheduleOptions. */
export const MLP_SCHED_ONECYCLE: i32 = 7;

const MAX_LAYERS: i32 = 8;
const PI2: f64 = 6.283185307179586;

const PI: f64 = 3.141592653589793;
const LN2: f64 = 0.6931471805599453;
const SQRT1_2: f64 = 0.7071067811865476;
const INV_SQRT_PI: f64 = 0.5641895835477563;
const INV_SQRT_2PI: f64 = 0.3989422804014327;
const SELU_LAMBDA: f64 = 1.0507009873554805;
const SELU_ALPHA: f64 = 1.6732632423543772;
/** AlphaDropout's saturation value λ·α (PyTorch F.alpha_dropout). */
const ALPHA_DROP: f64 = 1.7580993408473766;

/**
 * erf(x), ~1e-15 relative: below 3 the all-positive series
 * erf x = 2/√π·e^{−x²}·Σ 2ⁿx^{2n+1}/(1·3·…·(2n+1)) (no cancellation); above, the
 * continued fraction for erfc evaluated backwards.
 */
export function mlpErf(x: f64): f64 {
  const ax = abs(x);
  let r: f64;
  if (ax < 3.0) {
    const x2 = 2.0 * ax * ax;
    let term = ax;
    let sum = ax;
    for (let n = 1; n < 400; n++) {
      term *= x2 / f64(2 * n + 1);
      sum += term;
      if (term <= 1e-17 * sum) break;
    }
    r = 2.0 * INV_SQRT_PI * Math.exp(-ax * ax) * sum;
  } else {
    let t = ax;
    for (let n = 120; n >= 1; n--) t = ax + (f64(n) * 0.5) / t;
    r = 1.0 - (INV_SQRT_PI * Math.exp(-ax * ax)) / t;
  }
  return x < 0 ? -r : r;
}

@inline
function sigm(x: f64): f64 {
  if (x >= 0) {
    const e = Math.exp(-x);
    return 1.0 / (1.0 + e);
  }
  const e = Math.exp(x);
  return e / (1.0 + e);
}

function actForward(kind: i32, x: f64, leakySlope: f64, eluAlpha: f64): f64 {
  if (kind == MLP_ACT_LINEAR) return x;
  if (kind == MLP_ACT_RELU) return x > 0 ? x : 0;
  if (kind == MLP_ACT_LEAKY_RELU) return x > 0 ? x : leakySlope * x;
  if (kind == MLP_ACT_SIGMOID) return sigm(x);
  if (kind == MLP_ACT_TANH) return Math.tanh(x);
  if (kind == MLP_ACT_ELU) return x > 0 ? x : eluAlpha * (Math.exp(x) - 1.0);
  if (kind == MLP_ACT_GELU) return 0.5 * x * (1.0 + mlpErf(x * SQRT1_2));
  if (kind == MLP_ACT_SELU)
    return x > 0 ? SELU_LAMBDA * x : SELU_LAMBDA * SELU_ALPHA * Math.expm1(x);
  if (kind == MLP_ACT_SILU) return x * sigm(x);
  if (kind == MLP_ACT_MISH) return x * Math.tanh(Math.log1p(Math.exp(x)));
  if (kind == MLP_ACT_SOFTPLUS) return x > 20.0 ? x : Math.log1p(Math.exp(x));
  if (kind == MLP_ACT_HARDSWISH)
    return x <= -3.0 ? 0.0 : x >= 3.0 ? x : (x * (x + 3.0)) / 6.0;
  if (kind == MLP_ACT_HARDTANH) return x < -1.0 ? -1.0 : x > 1.0 ? 1.0 : x;
  if (kind == MLP_ACT_SOFTSIGN) return x / (1.0 + abs(x));
  return x;
}

/** d act / d pre, from the pre-activation alone (dropout masks are applied by the caller). */
function actBackward(kind: i32, x: f64, leakySlope: f64, eluAlpha: f64): f64 {
  if (kind == MLP_ACT_LINEAR) return 1.0;
  if (kind == MLP_ACT_RELU) return x > 0 ? 1.0 : 0.0;
  if (kind == MLP_ACT_LEAKY_RELU) return x > 0 ? 1.0 : leakySlope;
  if (kind == MLP_ACT_SIGMOID) {
    const s = sigm(x);
    return s * (1.0 - s);
  }
  if (kind == MLP_ACT_TANH) {
    const t = Math.tanh(x);
    return 1.0 - t * t;
  }
  if (kind == MLP_ACT_ELU)
    return x > 0 ? 1.0 : eluAlpha * (Math.exp(x) - 1.0) + eluAlpha;
  if (kind == MLP_ACT_GELU)
    return (
      0.5 * (1.0 + mlpErf(x * SQRT1_2)) +
      x * INV_SQRT_2PI * Math.exp(-0.5 * x * x)
    );
  if (kind == MLP_ACT_SELU)
    return x > 0 ? SELU_LAMBDA : SELU_LAMBDA * SELU_ALPHA * Math.exp(x);
  if (kind == MLP_ACT_SILU) {
    const s = sigm(x);
    return s * (1.0 + x * (1.0 - s));
  }
  if (kind == MLP_ACT_MISH) {
    const t = Math.tanh(Math.log1p(Math.exp(x)));
    return t + x * (1.0 - t * t) * sigm(x);
  }
  if (kind == MLP_ACT_SOFTPLUS) return x > 20.0 ? 1.0 : sigm(x);
  if (kind == MLP_ACT_HARDSWISH)
    return x < -3.0 ? 0.0 : x <= 3.0 ? x / 3.0 + 0.5 : 1.0;
  if (kind == MLP_ACT_HARDTANH) return x > -1.0 && x < 1.0 ? 1.0 : 0.0;
  if (kind == MLP_ACT_SOFTSIGN) {
    const d = 1.0 + abs(x);
    return 1.0 / (d * d);
  }
  return 1.0;
}

/** Test helper: activation value and derivative. */
export function mlpActivation(
  kind: i32,
  x: f64,
  leakySlope: f64,
  eluAlpha: f64,
  outValue: usize,
  outGrad: usize,
): i32 {
  if (kind < MLP_ACT_LINEAR || kind > MLP_ACT_SOFTSIGN) return ERR_DOMAIN;
  f64Store(outValue, 0, actForward(kind, x, leakySlope, eluAlpha));
  f64Store(outGrad, 0, actBackward(kind, x, leakySlope, eluAlpha));
  return OK;
}

// ---- Engines plan 6.3: module options (no closures in AssemblyScript). Set before a fit or a
// ---- predict, then mlpResetOptions(). Defaults reproduce the earlier behaviour exactly.
const gLayerAct = new StaticArray<i32>(8); // per hidden layer; −1 = the hiddenAct argument
const gLayerDrop = new StaticArray<f64>(8); // per hidden layer; < 0 = the dropoutP argument
let gLayerOn: i32 = 0;
let gAlphaDrop: i32 = 0; // AlphaDropout on SELU layers
let gInitKind: i32 = 0;
let gClassW: usize = 0; // per-class weights (classification); 0 = none
let gSmooth: f64 = 0.0;
let gFocal: i32 = 0;
let gFocalGamma: f64 = 2.0;
let gQuantile: f64 = 0.5;
let gNadamPsi: f64 = 0.004;
let gNadamMuProd: f64 = 1.0;
let gNadamT: i32 = 0;
let gWarmEpochs: i32 = 0;
let gWarmStart: f64 = 1.0 / 3.0;
let gTMult: i32 = 1;
let gOcPct: f64 = 0.3;
let gOcDiv: f64 = 25.0;
let gOcFinalDiv: f64 = 1e4;
let gOcCycleMom: i32 = 1;
let gOcBaseMom: f64 = 0.85;
let gOcMaxMom: f64 = 0.95;
let gOcLr: f64 = 0;
let gOcMom: f64 = 0;
let gBatchW: f64 = 0; // Σ class weights of the current batch
// Chunked fit (progress / cancel between chunks): mlpFit stops at epoch gChunkEnd and keeps the
// loop state (early stopping, plateau, one-cycle step, row order) for the next chunk.
let gChunkEnd: i32 = 0;
let gResBestVal: f64 = Infinity;
let gResStale: i32 = 0;
let gResPlateauBest: f64 = Infinity;
let gResPlateauBad: i32 = 0;
let gResLrNow: f64 = 0;
let gResLastLoss: f64 = 0;
let gResBnSkipped: i32 = 0;
let gResOcStep: i32 = 0;

/** Next mlpFit runs epochs up to endEpoch (exclusive) as one chunk; 0 = whole fit. */
export function mlpSetChunk(endEpoch: i32): i32 {
  if (endEpoch < 0) return ERR_DOMAIN;
  gChunkEnd = endEpoch;
  return OK;
}
/** Loop state kept between chunks, as 8 f64 (pause/resume of a chunked fit). */
export function mlpGetResume(out: usize): void {
  f64Store(out, 0, gResBestVal);
  f64Store(out, 1, f64(gResStale));
  f64Store(out, 2, gResPlateauBest);
  f64Store(out, 3, f64(gResPlateauBad));
  f64Store(out, 4, gResLrNow);
  f64Store(out, 5, gResLastLoss);
  f64Store(out, 6, f64(gResBnSkipped));
  f64Store(out, 7, f64(gResOcStep));
}

/** Restore the loop state written by mlpGetResume (before the next chunk). */
export function mlpSetResume(inp: usize): void {
  gResBestVal = f64Load(inp, 0);
  gResStale = i32(f64Load(inp, 1));
  gResPlateauBest = f64Load(inp, 2);
  gResPlateauBad = i32(f64Load(inp, 3));
  gResLrNow = f64Load(inp, 4);
  gResLastLoss = f64Load(inp, 5);
  gResBnSkipped = i32(f64Load(inp, 6));
  gResOcStep = i32(f64Load(inp, 7));
}
let gMaskOut: f64 = 1.0;
let gRegGrad: f64 = 0;

/**
 * Per-hidden-layer activation (i32, −1 = default) and dropout (f64, < 0 = default) for the next
 * fit / predict; nHidden = 0 clears them. alphaDropout≠0: dropout on SELU layers is AlphaDropout.
 */
export function mlpSetLayerOptions(
  acts: usize,
  drops: usize,
  nHidden: i32,
  alphaDropout: i32,
): i32 {
  if (nHidden < 0 || nHidden > MAX_LAYERS) return ERR_DOMAIN;
  for (let L = 0; L < MAX_LAYERS; L++) {
    unchecked((gLayerAct[L] = -1));
    unchecked((gLayerDrop[L] = -1.0));
  }
  for (let L = 0; L < nHidden; L++) {
    const a = acts != 0 ? i32Load(acts, L) : -1;
    const p = drops != 0 ? f64Load(drops, L) : -1.0;
    if (a > MLP_ACT_SOFTSIGN || !isFinite(p) || p >= 1.0) return ERR_DOMAIN;
    unchecked((gLayerAct[L] = a));
    unchecked((gLayerDrop[L] = p));
  }
  gLayerOn = nHidden > 0 ? 1 : 0;
  gAlphaDrop = alphaDropout != 0 ? 1 : 0;
  return OK;
}

/**
 * Initialisation, classification loss options (per-class weights, label smoothing, focal γ),
 * pinball τ and NAdam momentum_decay for the next fit.
 */
export function mlpSetTrainingOptions(
  initKind: i32,
  classWeights: usize,
  nClassWeights: i32,
  labelSmoothing: f64,
  focal: i32,
  focalGamma: f64,
  quantile: f64,
  nadamMomentumDecay: f64,
): i32 {
  if (initKind < MLP_INIT_DEFAULT || initKind > MLP_INIT_TORCH) return ERR_DOMAIN;
  if (!(labelSmoothing >= 0.0 && labelSmoothing <= 1.0)) return ERR_DOMAIN;
  if (focal != 0 && !(focalGamma >= 0.0 && isFinite(focalGamma))) return ERR_DOMAIN;
  if (focal != 0 && labelSmoothing > 0) return ERR_DOMAIN;
  if (!(quantile > 0.0 && quantile < 1.0)) return ERR_DOMAIN;
  if (!(nadamMomentumDecay >= 0.0 && isFinite(nadamMomentumDecay))) return ERR_DOMAIN;
  if (classWeights != 0) {
    if (nClassWeights < 2) return ERR_DOMAIN;
    for (let k = 0; k < nClassWeights; k++) {
      const w = f64Load(classWeights, k);
      if (!(w >= 0.0) || !isFinite(w)) return ERR_DOMAIN;
    }
  }
  gInitKind = initKind;
  gClassW = classWeights;
  gSmooth = labelSmoothing;
  gFocal = focal != 0 ? 1 : 0;
  gFocalGamma = focalGamma;
  gQuantile = quantile;
  gNadamPsi = nadamMomentumDecay;
  return OK;
}

/**
 * Linear warm-up (LinearLR start_factor → 1 over warmupEpochs, then the main schedule from its
 * epoch 0: SequentialLR), CosineAnnealingWarmRestarts T_mult, OneCycleLR options.
 */
export function mlpSetScheduleOptions(
  warmupEpochs: i32,
  warmupStartFactor: f64,
  tMult: i32,
  ocPctStart: f64,
  ocDivFactor: f64,
  ocFinalDivFactor: f64,
  ocCycleMomentum: i32,
  ocBaseMomentum: f64,
  ocMaxMomentum: f64,
): i32 {
  if (warmupEpochs < 0 || !(warmupStartFactor > 0.0 && warmupStartFactor <= 1.0))
    return ERR_DOMAIN;
  if (tMult < 1) return ERR_DOMAIN;
  if (!(ocPctStart > 0.0 && ocPctStart < 1.0)) return ERR_DOMAIN;
  if (!(ocDivFactor > 0.0) || !(ocFinalDivFactor > 0.0)) return ERR_DOMAIN;
  if (!(ocBaseMomentum >= 0.0) || !(ocMaxMomentum >= ocBaseMomentum) || ocMaxMomentum >= 1.0)
    return ERR_DOMAIN;
  gWarmEpochs = warmupEpochs;
  gWarmStart = warmupStartFactor;
  gTMult = tMult;
  gOcPct = ocPctStart;
  gOcDiv = ocDivFactor;
  gOcFinalDiv = ocFinalDivFactor;
  gOcCycleMom = ocCycleMomentum != 0 ? 1 : 0;
  gOcBaseMom = ocBaseMomentum;
  gOcMaxMom = ocMaxMomentum;
  return OK;
}

export function mlpResetOptions(): void {
  for (let L = 0; L < MAX_LAYERS; L++) {
    unchecked((gLayerAct[L] = -1));
    unchecked((gLayerDrop[L] = -1.0));
  }
  gLayerOn = 0;
  gAlphaDrop = 0;
  gInitKind = MLP_INIT_DEFAULT;
  gClassW = 0;
  gSmooth = 0.0;
  gFocal = 0;
  gFocalGamma = 2.0;
  gQuantile = 0.5;
  gNadamPsi = 0.004;
  gWarmEpochs = 0;
  gWarmStart = 1.0 / 3.0;
  gTMult = 1;
  gOcPct = 0.3;
  gOcDiv = 25.0;
  gOcFinalDiv = 1e4;
  gOcCycleMom = 1;
  gOcBaseMom = 0.85;
  gOcMaxMom = 0.95;
  gChunkEnd = 0;
}

@inline
function layerAct(L: i32, def: i32): i32 {
  if (gLayerOn != 0) {
    const a = unchecked(gLayerAct[L]);
    if (a >= 0) return a;
  }
  return def;
}

@inline
function layerDrop(L: i32, def: f64): f64 {
  if (gLayerOn != 0) {
    const p = unchecked(gLayerDrop[L]);
    if (p >= 0.0) return p;
  }
  return def;
}

function anyDropout(nLayers: i32, def: f64): bool {
  for (let L = 0; L < nLayers - 1; L++) {
    const p = layerDrop(L, def);
    if (p > 0.0 && p < 1.0) return true;
  }
  return false;
}

/** Dropout on one hidden unit (mlp_dropout stream selected); mask value in gMaskOut. */
function applyDropout(a: f64, p: f64, alpha: bool): f64 {
  const kept = prngNextF64() >= p;
  if (alpha) {
    // F.alpha_dropout: kept → A·x + αA p; dropped → −αA + αA p; A = ((α²p+1)(1−p))^{−½}
    const A = 1.0 / Math.sqrt((ALPHA_DROP * ALPHA_DROP * p + 1.0) * (1.0 - p));
    const b = ALPHA_DROP * A * p;
    gMaskOut = kept ? A : 0.0;
    return kept ? A * a + b : -ALPHA_DROP * A + b;
  }
  const keepScale = 1.0 / (1.0 - p);
  gMaskOut = kept ? keepScale : 0.0;
  return a * gMaskOut;
}

/** Regression loss for one output; derivative w.r.t. the prediction in gRegGrad. */
function regLossGrad(f: f64, yv: f64, kind: i32, huberDelta: f64): f64 {
  const err = f - yv;
  const aerr = abs(err);
  if (kind == MLP_LOSS_MAE) {
    gRegGrad = err > 0 ? 1.0 : err < 0 ? -1.0 : 0.0;
    return aerr;
  }
  if (kind == MLP_LOSS_HUBER) {
    // PyTorch HuberLoss: 0.5 e² if |e|≤δ else δ(|e|−0.5δ)
    if (aerr <= huberDelta) {
      gRegGrad = err;
      return 0.5 * err * err;
    }
    gRegGrad = err > 0 ? huberDelta : -huberDelta;
    return huberDelta * (aerr - 0.5 * huberDelta);
  }
  if (kind == MLP_LOSS_POISSON) {
    const ef = Math.exp(f);
    gRegGrad = ef - yv;
    return ef - yv * f;
  }
  if (kind == MLP_LOSS_PINBALL) {
    const tau = gQuantile;
    if (err > 0) {
      gRegGrad = 1.0 - tau;
      return (1.0 - tau) * err;
    }
    gRegGrad = err < 0 ? -tau : 0.0;
    return -tau * err;
  }
  if (kind == MLP_LOSS_LOGCOSH) {
    gRegGrad = Math.tanh(err);
    return aerr + Math.log1p(Math.exp(-2.0 * aerr)) - LN2;
  }
  gRegGrad = 2.0 * err;
  return err * err;
}

/** 1 / batch normaliser: Σ class weights of the batch when class weights are set, else B. */
@inline
function invBatch(task: i32, B: i32): f64 {
  if (gClassW != 0 && task != MLP_TASK_REGRESSION && gBatchW > 0) return 1.0 / gBatchW;
  return 1.0 / f64(B);
}

@inline

/** Standard normal via Box–Muller (mlp_init stream). */
function randn(): f64 {
  let u1 = prngNextF64();
  if (u1 < 1e-16) u1 = 1e-16;
  const u2 = prngNextF64();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(PI2 * u2);
}

function randUniform(lo: f64, hi: f64): f64 {
  return lo + (hi - lo) * prngNextF64();
}

/** Param count for widths[0..nLayers] (nLayers weight matrices + biases). */
export function mlpParamCount(widths: usize, nLayers: i32): i32 {
  let n = 0;
  for (let L = 0; L < nLayers; L++) {
    const fanIn = i32Load(widths, L);
    const fanOut = i32Load(widths, L + 1);
    n += fanOut * fanIn + fanOut;
  }
  return n;
}

/** Affine γ/β count for hidden layers (BN on; output layer has no BN). */
export function mlpBnAffineCount(widths: usize, nLayers: i32): i32 {
  let n = 0;
  for (let L = 0; L < nLayers - 1; L++) {
    n += 2 * i32Load(widths, L + 1);
  }
  return n;
}

/** Running mean+var count for hidden layers. */
export function mlpBnRunningCount(widths: usize, nLayers: i32): i32 {
  return mlpBnAffineCount(widths, nLayers); // same layout: mean then var per layer
}

/** Total trainable params: weights/biases + optional BN affine. */
export function mlpTotalParamCount(
  widths: usize,
  nLayers: i32,
  useBn: i32,
): i32 {
  let n = mlpParamCount(widths, nLayers);
  if (useBn != 0) n += mlpBnAffineCount(widths, nLayers);
  return n;
}

/**
 * Effective LR for step / exponential / cosine schedules
 * (PyTorch StepLR / ExponentialLR / CosineAnnealingLR).
 * epoch is 0-based training epoch index (lr used during that epoch).
 * Cosine: T_max=stepSize, eta_min=gamma (may be 0).
 * plateau is host-managed — returns baseLr unchanged.
 */
export function mlpScheduleLr(
  baseLr: f64,
  scheduleKind: i32,
  epoch: i32,
  stepSize: i32,
  gamma: f64,
): f64 {
  if (!(baseLr > 0) || epoch < 0) return baseLr;
  if (scheduleKind == MLP_SCHED_STEP) {
    if (stepSize < 1) return baseLr;
    const k = epoch / stepSize; // integer division
    return baseLr * Math.pow(gamma, f64(k));
  }
  if (scheduleKind == MLP_SCHED_EXP) {
    return baseLr * Math.pow(gamma, f64(epoch));
  }
  if (scheduleKind == MLP_SCHED_COSINE) {
    if (stepSize < 1) return baseLr;
    const etaMin = gamma; // may be 0
    let tCur = epoch;
    if (tCur > stepSize) tCur = stepSize;
    const pi = 3.141592653589793;
    const cosTerm = Math.cos((pi * f64(tCur)) / f64(stepSize));
    return etaMin + (baseLr - etaMin) * (1.0 + cosTerm) * 0.5;
  }
  return baseLr;
}

/** One weight draw for the initialisation scheme (mlp_init stream). */
function initWeight(kind: i32, isOut: bool, fanIn: i32, fanOut: i32): f64 {
  const fi = f64(fanIn);
  const fo = f64(fanOut);
  if (kind == MLP_INIT_DEFAULT) {
    if (isOut) {
      const a = Math.sqrt(6.0 / f64(fanIn + fanOut));
      return randUniform(-a, a);
    }
    return randn() * Math.sqrt(2.0 / fi);
  }
  if (kind == MLP_INIT_HE_NORMAL) return randn() * Math.sqrt(2.0 / fi);
  if (kind == MLP_INIT_HE_UNIFORM) {
    const a = Math.sqrt(6.0 / fi);
    return randUniform(-a, a);
  }
  if (kind == MLP_INIT_GLOROT_NORMAL) return randn() * Math.sqrt(2.0 / (fi + fo));
  if (kind == MLP_INIT_GLOROT_UNIFORM) {
    const a = Math.sqrt(6.0 / (fi + fo));
    return randUniform(-a, a);
  }
  if (kind == MLP_INIT_LECUN_NORMAL) return randn() * Math.sqrt(1.0 / fi);
  if (kind == MLP_INIT_LECUN_UNIFORM) {
    const a = Math.sqrt(3.0 / fi);
    return randUniform(-a, a);
  }
  const b = 1.0 / Math.sqrt(fi); // nn.Linear default
  return randUniform(-b, b);
}

/**
 * Factory: He normal on hidden layers; Glorot uniform on last (output) layer; bias 0.
 * Other schemes via mlpSetTrainingOptions (applied to every layer; biases 0 except torch default).
 * Must call with mlp_init stream selected by host (or we select here).
 */
export function mlpInitWeights(
  widths: usize,
  nLayers: i32,
  params: usize,
): i32 {
  if (nLayers < 1 || nLayers > MAX_LAYERS) return ERR_DOMAIN;
  if (prngIsSeeded() == 0) return ERR_DOMAIN;
  prngSelectStream(STREAM_MLP_INIT);

  let off = 0;
  for (let L = 0; L < nLayers; L++) {
    const fanIn = i32Load(widths, L);
    const fanOut = i32Load(widths, L + 1);
    if (fanIn < 1 || fanOut < 1) return ERR_DOMAIN;
    const isOut = L == nLayers - 1;
    for (let o = 0; o < fanOut; o++) {
      for (let i = 0; i < fanIn; i++) {
        f64Store(params, off++, initWeight(gInitKind, isOut, fanIn, fanOut));
      }
    }
    const bb = gInitKind == MLP_INIT_TORCH ? 1.0 / Math.sqrt(f64(fanIn)) : 0.0;
    for (let o = 0; o < fanOut; o++) {
      f64Store(params, off++, bb > 0 ? randUniform(-bb, bb) : 0.0);
    }
  }
  return OK;
}

/**
 * Forward one sample through all layers.
 * pre/post: per-layer pre[L*maxW+o], post[L*maxW+o].
 * Dropout (M-10): trainMode≠0 and dropoutP in (0,1) zeroes hidden units with
 * probability p and scales kept units by 1/(1-p); mask stored for backward.
 * Inference (trainMode=0) disables dropout. Output layer never dropped.
 */
function forwardSample(
  x: usize, // nIn features at sample base — pointer to feature 0
  nIn: i32,
  widths: usize,
  nLayers: i32,
  params: usize,
  hiddenAct: i32,
  task: i32,
  leakySlope: f64,
  eluAlpha: f64,
  maxW: i32,
  pre: usize,
  post: usize,
  // also write final output into outBuf[nOut]
  outBuf: usize,
  dropoutP: f64,
  trainMode: i32,
  mask: usize, // nLayers*maxW; 1.0 keep (scaled), 0.0 drop; unused if p=0
): void {
  const useDrop = trainMode != 0 && anyDropout(nLayers, dropoutP);
  if (useDrop) prngUseStream(STREAM_MLP_DROPOUT);

  let paramOff = 0;
  for (let L = 0; L < nLayers; L++) {
    const fanIn = i32Load(widths, L);
    const fanOut = i32Load(widths, L + 1);
    const wOff = paramOff;
    const bOff = paramOff + fanOut * fanIn;
    const isOut = L == nLayers - 1;
    for (let o = 0; o < fanOut; o++) {
      let s = f64Load(params, bOff + o);
      for (let i = 0; i < fanIn; i++) {
        let xi: f64;
        if (L == 0) xi = f64Load(x, i);
        else xi = f64Load(post, (L - 1) * maxW + i);
        s += xi * f64Load(params, wOff + o * fanIn + i);
      }
      f64Store(pre, L * maxW + o, s);
      let a: f64;
      if (isOut) {
        if (task == MLP_TASK_BINARY) a = actForward(MLP_ACT_SIGMOID, s, 0, 0);
        else if (task == MLP_TASK_MULTICLASS) a = s; // logits; softmax in loss
        else a = s; // linear
        if (mask != 0) f64Store(mask, L * maxW + o, 1.0);
      } else {
        const actK = layerAct(L, hiddenAct);
        a = actForward(actK, s, leakySlope, eluAlpha);
        const pL = useDrop ? layerDrop(L, dropoutP) : 0.0;
        if (pL > 0.0 && mask != 0) {
          a = applyDropout(a, pL, gAlphaDrop != 0 && actK == MLP_ACT_SELU);
          f64Store(mask, L * maxW + o, gMaskOut);
        } else if (mask != 0) {
          f64Store(mask, L * maxW + o, 1.0);
        }
      }
      f64Store(post, L * maxW + o, a);
    }
    paramOff = bOff + fanOut;
  }
  const nOut = i32Load(widths, nLayers);
  for (let o = 0; o < nOut; o++) {
    f64Store(outBuf, o, f64Load(post, (nLayers - 1) * maxW + o));
  }
}

function stableSoftmaxInPlace(logits: usize, n: i32, out: usize): void {
  let maxv = f64Load(logits, 0);
  for (let i = 1; i < n; i++) {
    const v = f64Load(logits, i);
    if (v > maxv) maxv = v;
  }
  let sum: f64 = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(f64Load(logits, i) - maxv);
    f64Store(out, i, e);
    sum += e;
  }
  for (let i = 0; i < n; i++) f64Store(out, i, f64Load(out, i) / sum);
}

/**
 * Task loss of one sample and (delta≠0) d loss / d output pre-activation at delta[dOff..].
 * Regression: mean over outputs. Binary: BCE on the sigmoid (label smoothing y(1−ε)+ε/2; focal =
 * torchvision sigmoid_focal_loss without α). Multiclass: softmax CE (PyTorch label_smoothing and
 * class weights; focal −(1−p_y)^γ log p_y). Class weights multiply the sample and add to gBatchW.
 */
function outputLoss(
  task: i32,
  nOut: i32,
  outBuf: usize,
  yPtr: usize,
  probs: usize,
  delta: usize,
  dOff: i32,
  lossKind: i32,
  huberDelta: f64,
  zOut: usize, // the output layer's pre-activation (binary: the logit)
): f64 {
  if (task == MLP_TASK_REGRESSION) {
    const invO = 1.0 / f64(nOut);
    let loss: f64 = 0;
    for (let o = 0; o < nOut; o++) {
      loss += regLossGrad(f64Load(outBuf, o), f64Load(yPtr, o), lossKind, huberDelta);
      if (delta != 0) f64Store(delta, dOff + o, gRegGrad * invO);
    }
    return loss * invO;
  }
  if (task == MLP_TASK_BINARY) {
    const yVal = f64Load(yPtr, 0);
    const w = gClassW != 0 ? f64Load(gClassW, yVal > 0.5 ? 1 : 0) : 1.0;
    gBatchW += w;
    const t = gSmooth > 0 ? yVal * (1.0 - gSmooth) + 0.5 * gSmooth : yVal;
    const pRaw = f64Load(outBuf, 0);
    // BCE with logits, as torch's binary_cross_entropy_with_logits: max(z, 0) − z·t + log(1 + e^−|z|)
    // (no clipping of p: a confidently wrong sample costs its full loss).
    const z = f64Load(zOut, 0);
    let loss = max(z, 0.0) - z * t + Math.log1p(Math.exp(-abs(z)));
    // dL/dz = p − t
    let g = pRaw - t;
    if (gFocal != 0) {
      const p = pRaw;
      const q = 1.0 - (p * t + (1.0 - p) * (1.0 - t)); // 1 − p_t
      const mod = Math.pow(q, gFocalGamma);
      const dmod = q > 0 ? gFocalGamma * Math.pow(q, gFocalGamma - 1.0) : 0.0;
      g = g * mod - loss * dmod * pRaw * (1.0 - pRaw) * (2.0 * t - 1.0);
      loss = loss * mod;
    }
    if (delta != 0) f64Store(delta, dOff, w * g);
    return w * loss;
  }
  // multiclass
  const yi = i32(f64Load(yPtr, 0));
  stableSoftmaxInPlace(outBuf, nOut, probs);
  const w = gClassW != 0 ? f64Load(gClassW, yi) : 1.0;
  gBatchW += w;
  // log p_k = z_k − logsumexp(z), from the logits (torch log_softmax; no clipping).
  let zMax: f64 = -Infinity;
  for (let k = 0; k < nOut; k++) zMax = max(zMax, f64Load(outBuf, k));
  let se: f64 = 0;
  for (let k = 0; k < nOut; k++) se += Math.exp(f64Load(outBuf, k) - zMax);
  const lse = zMax + Math.log(se);
  const lpy = f64Load(outBuf, yi) - lse;
  const py = f64Load(probs, yi);
  if (gFocal != 0) {
    const q = 1.0 - py;
    const lp = lpy;
    const mod = Math.pow(q, gFocalGamma);
    if (delta != 0) {
      const dmod = q > 0 ? gFocalGamma * Math.pow(q, gFocalGamma - 1.0) : 0.0;
      const c = w * (dmod * py * lp - mod); // g_k = c·(δ_k − p_k)
      for (let k = 0; k < nOut; k++) {
        f64Store(delta, dOff + k, c * ((k == yi ? 1.0 : 0.0) - f64Load(probs, k)));
      }
    }
    return -w * mod * lp;
  }
  if (gSmooth > 0) {
    const eps = gSmooth;
    const K = f64(nOut);
    let smooth: f64 = 0;
    let W: f64 = 0;
    for (let k = 0; k < nOut; k++) {
      const wk = gClassW != 0 ? f64Load(gClassW, k) : 1.0;
      smooth += wk * -(f64Load(outBuf, k) - lse);
      W += wk;
    }
    if (delta != 0) {
      for (let k = 0; k < nOut; k++) {
        const wk = gClassW != 0 ? f64Load(gClassW, k) : 1.0;
        const pk = f64Load(probs, k);
        f64Store(
          delta,
          dOff + k,
          (1.0 - eps) * w * (pk - (k == yi ? 1.0 : 0.0)) + (eps / K) * (W * pk - wk),
        );
      }
    }
    return (1.0 - eps) * w * -lpy + (eps / K) * smooth;
  }
  if (delta != 0) {
    for (let k = 0; k < nOut; k++) {
      const pk = f64Load(probs, k);
      f64Store(delta, dOff + k, w * (pk - (k == yi ? 1.0 : 0.0)));
    }
  }
  return gClassW != 0 ? -w * lpy : -lpy;
}

/**
 * Loss + accumulate parameter gradients for one sample (unnormalized; caller /B).
 * yPtr: regression → nOut targets; classification → single label at yPtr[0].
 * Multi-output regression (M-14): mean reduction across outputs (PyTorch mean).
 * delta scratch: maxW * nLayers
 */
function backwardSample(
  x: usize,
  yPtr: usize,
  widths: usize,
  nLayers: i32,
  params: usize,
  hiddenAct: i32,
  task: i32,
  leakySlope: f64,
  eluAlpha: f64,
  maxW: i32,
  pre: usize,
  post: usize,
  outBuf: usize,
  probs: usize, // nOut scratch for softmax
  delta: usize,
  grad: usize,
  mask: usize, // same layout as forward; 0 disables
  lossKind: i32,
  huberDelta: f64,
): f64 {
  const nOut = i32Load(widths, nLayers);
  const loss = outputLoss(
    task,
    nOut,
    outBuf,
    yPtr,
    probs,
    delta,
    (nLayers - 1) * maxW,
    lossKind,
    huberDelta,
    pre + usize((nLayers - 1) * maxW) * 8,
  );

  // Param offset for layer L: scan from 0
  for (let L = nLayers - 1; L >= 0; L--) {
    const fanIn = i32Load(widths, L);
    const fanOut = i32Load(widths, L + 1);
    const isOut = L == nLayers - 1;
    let wOff = 0;
    for (let k = 0; k < L; k++) {
      const fi = i32Load(widths, k);
      const fo = i32Load(widths, k + 1);
      wOff += fo * fi + fo;
    }
    const bOff = wOff + fanOut * fanIn;

    for (let o = 0; o < fanOut; o++) {
      let d = f64Load(delta, L * maxW + o);
      if (!isOut) {
        // post already includes dropout scale; recover pre-activation grad
        // via actBackward on unmasked pre, then multiply by dropout mask.
        const preV = f64Load(pre, L * maxW + o);
        const keep = mask != 0 ? f64Load(mask, L * maxW + o) : 1.0;
        // postV for sigmoid/tanh actBackward needs the activated value before mask.
        // We stored masked post; for ReLU/Leaky/ELU actBackward uses pre only.
        // Reconstruct activated-before-mask when keep≠0: post/keep.
        d *= actBackward(layerAct(L, hiddenAct), preV, leakySlope, eluAlpha);
        d *= keep;
        f64Store(delta, L * maxW + o, d);
      }

      f64Store(grad, bOff + o, f64Load(grad, bOff + o) + d);
      for (let i = 0; i < fanIn; i++) {
        let xi: f64;
        if (L == 0) xi = f64Load(x, i);
        else xi = f64Load(post, (L - 1) * maxW + i);
        f64Store(
          grad,
          wOff + o * fanIn + i,
          f64Load(grad, wOff + o * fanIn + i) + d * xi,
        );
      }
    }

    if (L > 0) {
      for (let i = 0; i < fanIn; i++) f64Store(delta, (L - 1) * maxW + i, 0);
      for (let o = 0; o < fanOut; o++) {
        const d = f64Load(delta, L * maxW + o);
        for (let i = 0; i < fanIn; i++) {
          f64Store(
            delta,
            (L - 1) * maxW + i,
            f64Load(delta, (L - 1) * maxW + i) +
              d * f64Load(params, wOff + o * fanIn + i),
          );
        }
      }
    }
  }
  return loss;
}

/** Adam: L2 weight decay folded into g (PyTorch Adam). */
function adamStep(
  params: usize,
  grad: usize,
  m: usize,
  v: usize,
  maxBuf: usize,
  nParams: i32,
  lr: f64,
  beta1: f64,
  beta2: f64,
  eps: f64,
  weightDecay: f64,
  t: i32,
  amsgrad: i32,
): void {
  const bc1 = 1.0 - Math.pow(beta1, f64(t));
  const bc2 = 1.0 - Math.pow(beta2, f64(t));
  const sqrtBc2 = Math.sqrt(bc2);
  for (let i = 0; i < nParams; i++) {
    let g = f64Load(grad, i);
    if (weightDecay != 0) g += weightDecay * f64Load(params, i);
    const mi = beta1 * f64Load(m, i) + (1.0 - beta1) * g;
    const vi = beta2 * f64Load(v, i) + (1.0 - beta2) * g * g;
    f64Store(m, i, mi);
    f64Store(v, i, vi);
    const mhat = mi / bc1;
    let denom: f64;
    if (amsgrad != 0) {
      // torch.optim.Adam(amsgrad=True): max of the second moments, bias-corrected after the max.
      let mx = f64Load(maxBuf, i);
      if (vi > mx) mx = vi;
      f64Store(maxBuf, i, mx);
      denom = Math.sqrt(mx) / sqrtBc2 + eps;
    } else {
      denom = Math.sqrt(vi / bc2) + eps;
    }
    f64Store(params, i, f64Load(params, i) - lr * mhat / denom);
  }
}

/**
 * AdamW: decoupled weight decay (Loshchilov & Hutter; PyTorch AdamW).
 * θ ← θ − lr·λ·θ, then Adam moments on raw g.
 * amsgrad: maxBuf holds max_exp_avg_sq; denom uses √(max̂)+ε (PyTorch).
 */
function adamWStep(
  params: usize,
  grad: usize,
  m: usize,
  v: usize,
  maxBuf: usize,
  nParams: i32,
  lr: f64,
  beta1: f64,
  beta2: f64,
  eps: f64,
  weightDecay: f64,
  t: i32,
  amsgrad: i32,
): void {
  const bc1 = 1.0 - Math.pow(beta1, f64(t));
  const bc2 = 1.0 - Math.pow(beta2, f64(t));
  const sqrtBc2 = Math.sqrt(bc2);
  for (let i = 0; i < nParams; i++) {
    const g = f64Load(grad, i);
    let theta = f64Load(params, i);
    if (weightDecay != 0) theta -= lr * weightDecay * theta;
    const mi = beta1 * f64Load(m, i) + (1.0 - beta1) * g;
    const vi = beta2 * f64Load(v, i) + (1.0 - beta2) * g * g;
    f64Store(m, i, mi);
    f64Store(v, i, vi);
    const mhat = mi / bc1;
    let denom: f64;
    if (amsgrad != 0) {
      let mx = f64Load(maxBuf, i);
      if (vi > mx) mx = vi;
      f64Store(maxBuf, i, mx);
      denom = Math.sqrt(mx) / sqrtBc2 + eps;
    } else {
      denom = Math.sqrt(vi / bc2) + eps;
    }
    f64Store(params, i, theta - lr * mhat / denom);
  }
}

function sgdStep(
  params: usize,
  grad: usize,
  buf: usize,
  nParams: i32,
  lr: f64,
  momentum: f64,
  dampening: f64,
  nesterov: i32,
  weightDecay: f64,
  first: bool,
): void {
  for (let i = 0; i < nParams; i++) {
    let g = f64Load(grad, i);
    if (weightDecay != 0) g += weightDecay * f64Load(params, i);
    if (momentum != 0) {
      // torch.optim.SGD: the buffer starts as the gradient (no dampening on the first step).
      const b = first ? g : momentum * f64Load(buf, i) + (1.0 - dampening) * g;
      f64Store(buf, i, b);
      if (nesterov != 0) g = g + momentum * b;
      else g = b;
    }
    f64Store(params, i, f64Load(params, i) - lr * g);
  }
}

/**
 * RMSprop (PyTorch): square_avg ← α·square_avg + (1−α)·g²
 * centered: grad_avg ← α·grad_avg + (1−α)·g; avg = square_avg − grad_avg²
 * Optional momentum in momBuf. beta2 carries α. gradAvg in sBuf when centered.
 */
function rmspropStep(
  params: usize,
  grad: usize,
  momBuf: usize,
  squareAvg: usize,
  gradAvg: usize,
  nParams: i32,
  lr: f64,
  alpha: f64,
  eps: f64,
  momentum: f64,
  weightDecay: f64,
  centered: i32,
): void {
  for (let i = 0; i < nParams; i++) {
    let g = f64Load(grad, i);
    if (weightDecay != 0) g += weightDecay * f64Load(params, i);
    const v = alpha * f64Load(squareAvg, i) + (1.0 - alpha) * g * g;
    f64Store(squareAvg, i, v);
    let avg = v;
    if (centered != 0) {
      const ga = alpha * f64Load(gradAvg, i) + (1.0 - alpha) * g;
      f64Store(gradAvg, i, ga);
      avg = v - ga * ga;
    }
    const denom = Math.sqrt(avg) + eps;
    if (momentum != 0) {
      const b = momentum * f64Load(momBuf, i) + g / denom;
      f64Store(momBuf, i, b);
      f64Store(params, i, f64Load(params, i) - lr * b);
    } else {
      f64Store(params, i, f64Load(params, i) - lr * g / denom);
    }
  }
}

/**
 * Adagrad (PyTorch): state ← state + g²; θ ← θ − clr·g/(√state+ε)
 * clr = lr / (1 + (step−1)·lr_decay); initial_accumulator=0.
 * state in mBuf. step is 1-based (matches torch.optim.Adagrad).
 */
function adagradStep(
  params: usize,
  grad: usize,
  stateSum: usize,
  nParams: i32,
  lr: f64,
  eps: f64,
  weightDecay: f64,
  lrDecay: f64,
  step: i32,
): void {
  const clr =
    lrDecay == 0 || step < 1
      ? lr
      : lr / (1.0 + f64(step - 1) * lrDecay);
  for (let i = 0; i < nParams; i++) {
    let g = f64Load(grad, i);
    if (weightDecay != 0) g += weightDecay * f64Load(params, i);
    const s = f64Load(stateSum, i) + g * g;
    f64Store(stateSum, i, s);
    f64Store(params, i, f64Load(params, i) - clr * g / (Math.sqrt(s) + eps));
  }
}

/**
 * Adadelta (PyTorch): v ← ρ v + (1−ρ) g²;
 * Δ ← √(u+ε)/√(v+ε)·g; u ← ρ u + (1−ρ) Δ²; θ ← θ − lr·Δ
 * squareAvg grads in vBuf; accumulate updates in mBuf; beta2 carries ρ.
 */
function adadeltaStep(
  params: usize,
  grad: usize,
  accDelta: usize,
  squareAvg: usize,
  nParams: i32,
  lr: f64,
  rho: f64,
  eps: f64,
  weightDecay: f64,
): void {
  for (let i = 0; i < nParams; i++) {
    let g = f64Load(grad, i);
    if (weightDecay != 0) g += weightDecay * f64Load(params, i);
    const v = rho * f64Load(squareAvg, i) + (1.0 - rho) * g * g;
    f64Store(squareAvg, i, v);
    const u = f64Load(accDelta, i);
    const delta = Math.sqrt(u + eps) / Math.sqrt(v + eps) * g;
    f64Store(accDelta, i, rho * u + (1.0 - rho) * delta * delta);
    f64Store(params, i, f64Load(params, i) - lr * delta);
  }
}

/**
 * NAdam (PyTorch, momentum_decay ψ): μ_t = β1(1 − ½·0.96^{tψ}); θ −= lr(1−μ_t)/(1−Πμ)·g/denom
 * + lr·μ_{t+1}/(1−Πμ·μ_{t+1})·m/denom, denom = √(v/(1−β2^t)) + ε. Π μ kept across steps.
 */
function nadamStep(
  params: usize,
  grad: usize,
  m: usize,
  v: usize,
  nParams: i32,
  lr: f64,
  beta1: f64,
  beta2: f64,
  eps: f64,
  weightDecay: f64,
  t: i32,
): void {
  if (gNadamT != t - 1) {
    gNadamMuProd = 1.0;
    for (let i = 1; i < t; i++) {
      gNadamMuProd *= beta1 * (1.0 - 0.5 * Math.pow(0.96, f64(i) * gNadamPsi));
    }
  }
  const mu = beta1 * (1.0 - 0.5 * Math.pow(0.96, f64(t) * gNadamPsi));
  const muNext = beta1 * (1.0 - 0.5 * Math.pow(0.96, f64(t + 1) * gNadamPsi));
  gNadamMuProd *= mu;
  gNadamT = t;
  const muProd = gNadamMuProd;
  const muProdNext = muProd * muNext;
  const bc2 = 1.0 - Math.pow(beta2, f64(t));
  const c1 = (lr * (1.0 - mu)) / (1.0 - muProd);
  const c2 = (lr * muNext) / (1.0 - muProdNext);
  for (let i = 0; i < nParams; i++) {
    let g = f64Load(grad, i);
    if (weightDecay != 0) g += weightDecay * f64Load(params, i);
    const mi = beta1 * f64Load(m, i) + (1.0 - beta1) * g;
    const vi = beta2 * f64Load(v, i) + (1.0 - beta2) * g * g;
    f64Store(m, i, mi);
    f64Store(v, i, vi);
    const denom = Math.sqrt(vi / bc2) + eps;
    let th = f64Load(params, i);
    th -= (c1 * g) / denom;
    th -= (c2 * mi) / denom;
    f64Store(params, i, th);
  }
}

/** RAdam (PyTorch): rectified Adam; plain momentum step while ρ_t ≤ 5. */
function radamStep(
  params: usize,
  grad: usize,
  m: usize,
  v: usize,
  nParams: i32,
  lr: f64,
  beta1: f64,
  beta2: f64,
  eps: f64,
  weightDecay: f64,
  t: i32,
): void {
  const b2t = Math.pow(beta2, f64(t));
  const bc1 = 1.0 - Math.pow(beta1, f64(t));
  const bc2 = 1.0 - b2t;
  const rhoInf = 2.0 / (1.0 - beta2) - 1.0;
  const rhoT = rhoInf - (2.0 * f64(t) * b2t) / bc2;
  let rect: f64 = 0;
  if (rhoT > 5.0) {
    rect = Math.sqrt(
      ((rhoT - 4.0) * (rhoT - 2.0) * rhoInf) /
        ((rhoInf - 4.0) * (rhoInf - 2.0) * rhoT),
    );
  }
  const sqrtBc2 = Math.sqrt(bc2);
  for (let i = 0; i < nParams; i++) {
    let g = f64Load(grad, i);
    if (weightDecay != 0) g += weightDecay * f64Load(params, i);
    const mi = beta1 * f64Load(m, i) + (1.0 - beta1) * g;
    const vi = beta2 * f64Load(v, i) + (1.0 - beta2) * g * g;
    f64Store(m, i, mi);
    f64Store(v, i, vi);
    const mhat = mi / bc1;
    if (rhoT > 5.0) {
      const adaptive = sqrtBc2 / (Math.sqrt(vi) + eps);
      f64Store(params, i, f64Load(params, i) - mhat * lr * adaptive * rect);
    } else {
      f64Store(params, i, f64Load(params, i) - mhat * lr);
    }
  }
}

/** Adamax (PyTorch): u = max(β2·u, |g|+ε); θ −= lr/(1−β1^t)·m/u. u in vBuf. */
function adamaxStep(
  params: usize,
  grad: usize,
  m: usize,
  u: usize,
  nParams: i32,
  lr: f64,
  beta1: f64,
  beta2: f64,
  eps: f64,
  weightDecay: f64,
  t: i32,
): void {
  const clr = lr / (1.0 - Math.pow(beta1, f64(t)));
  for (let i = 0; i < nParams; i++) {
    let g = f64Load(grad, i);
    if (weightDecay != 0) g += weightDecay * f64Load(params, i);
    const mi = beta1 * f64Load(m, i) + (1.0 - beta1) * g;
    f64Store(m, i, mi);
    const a = beta2 * f64Load(u, i);
    const b = abs(g) + eps;
    const ui = a > b ? a : b;
    f64Store(u, i, ui);
    f64Store(params, i, f64Load(params, i) - (clr * mi) / ui);
  }
}

/**
 * Dispatch one optimizer step. Returns new adamT (Adam/AdamW/Adagrad step).
 * sBuf: AdamW max_exp_avg_sq (amsgrad) or RMSprop grad_avg (centered); unused otherwise.
 */
function applyOptimizer(
  opt: i32,
  params: usize,
  grad: usize,
  mBuf: usize,
  vBuf: usize,
  sBuf: usize,
  nParams: i32,
  lr: f64,
  beta1: f64,
  beta2: f64,
  eps: f64,
  weightDecay: f64,
  momentum: f64,
  dampening: f64,
  nesterov: i32,
  adamTIn: i32,
  amsgrad: i32,
  rmsCentered: i32,
): i32 {
  if (opt == MLP_OPT_ADAM) {
    const t = adamTIn + 1;
    adamStep(params, grad, mBuf, vBuf, sBuf, nParams, lr, beta1, beta2, eps, weightDecay, t, amsgrad);
    return t;
  }
  if (opt == MLP_OPT_ADAMW) {
    const t = adamTIn + 1;
    adamWStep(
      params,
      grad,
      mBuf,
      vBuf,
      sBuf,
      nParams,
      lr,
      beta1,
      beta2,
      eps,
      weightDecay,
      t,
      amsgrad,
    );
    return t;
  }
  if (opt == MLP_OPT_RMSPROP) {
    rmspropStep(
      params,
      grad,
      mBuf,
      vBuf,
      sBuf,
      nParams,
      lr,
      beta2,
      eps,
      momentum,
      weightDecay,
      rmsCentered,
    );
    return adamTIn;
  }
  if (opt == MLP_OPT_ADAGRAD) {
    // Reuse momentum ABI slot as lr_decay (Adagrad has no momentum).
    const t = adamTIn + 1;
    adagradStep(params, grad, mBuf, nParams, lr, eps, weightDecay, momentum, t);
    return t;
  }
  if (opt == MLP_OPT_ADADELTA) {
    adadeltaStep(params, grad, mBuf, vBuf, nParams, lr, beta2, eps, weightDecay);
    return adamTIn;
  }
  if (opt == MLP_OPT_NADAM || opt == MLP_OPT_RADAM || opt == MLP_OPT_ADAMAX) {
    const t = adamTIn + 1;
    if (opt == MLP_OPT_NADAM)
      nadamStep(params, grad, mBuf, vBuf, nParams, lr, beta1, beta2, eps, weightDecay, t);
    else if (opt == MLP_OPT_RADAM)
      radamStep(params, grad, mBuf, vBuf, nParams, lr, beta1, beta2, eps, weightDecay, t);
    else adamaxStep(params, grad, mBuf, vBuf, nParams, lr, beta1, beta2, eps, weightDecay, t);
    return t;
  }
  // SGD (the step counter tells torch's first step, whose momentum buffer is the gradient itself)
  sgdStep(params, grad, mBuf, nParams, lr, momentum, dampening, nesterov, weightDecay, adamTIn == 0);
  return adamTIn + 1;
}

function copyParams(src: usize, dst: usize, n: i32): void {
  for (let i = 0; i < n; i++) f64Store(dst, i, f64Load(src, i));
}

/**
 * PyTorch BatchNorm1d train forward for one feature plane (N samples, C channels).
 * x / out: row-major N*C; updates running mean/var (unbiased var for running).
 * Writes xhat (normalized before affine) for backward.
 */
function bnTrainForward(
  x: usize,
  N: i32,
  C: i32,
  gamma: usize,
  beta: usize,
  runningMean: usize,
  runningVar: usize,
  momentum: f64,
  eps: f64,
  out: usize,
  xhat: usize,
  meanOut: usize,
  invStdOut: usize,
): void {
  for (let c = 0; c < C; c++) {
    let sum: f64 = 0;
    for (let n = 0; n < N; n++) sum += f64Load(x, n * C + c);
    const mean = sum / f64(N);
    let varSum: f64 = 0;
    for (let n = 0; n < N; n++) {
      const d = f64Load(x, n * C + c) - mean;
      varSum += d * d;
    }
    const varB = varSum / f64(N); // biased (normalize)
    const invStd = 1.0 / Math.sqrt(varB + eps);
    f64Store(meanOut, c, mean);
    f64Store(invStdOut, c, invStd);
    const g = f64Load(gamma, c);
    const b = f64Load(beta, c);
    for (let n = 0; n < N; n++) {
      const xh = (f64Load(x, n * C + c) - mean) * invStd;
      f64Store(xhat, n * C + c, xh);
      f64Store(out, n * C + c, xh * g + b);
    }
    // running: unbiased var when N>1 (PyTorch)
    const varU = N > 1 ? varSum / f64(N - 1) : varB;
    f64Store(
      runningMean,
      c,
      (1.0 - momentum) * f64Load(runningMean, c) + momentum * mean,
    );
    f64Store(
      runningVar,
      c,
      (1.0 - momentum) * f64Load(runningVar, c) + momentum * varU,
    );
  }
}

/** Eval BN using running stats. */
function bnEvalForward(
  x: usize,
  N: i32,
  C: i32,
  gamma: usize,
  beta: usize,
  runningMean: usize,
  runningVar: usize,
  eps: f64,
  out: usize,
): void {
  for (let c = 0; c < C; c++) {
    const mean = f64Load(runningMean, c);
    const invStd = 1.0 / Math.sqrt(f64Load(runningVar, c) + eps);
    const g = f64Load(gamma, c);
    const b = f64Load(beta, c);
    for (let n = 0; n < N; n++) {
      const xh = (f64Load(x, n * C + c) - mean) * invStd;
      f64Store(out, n * C + c, xh * g + b);
    }
  }
}

/**
 * BN train backward (PyTorch BatchNorm1d).
 * dout → dx, dgamma, dbeta; uses saved mean/invStd/xhat.
 */
function bnTrainBackward(
  dout: usize,
  xhat: usize,
  mean: usize,
  invStd: usize,
  gamma: usize,
  N: i32,
  C: i32,
  dx: usize,
  dgamma: usize,
  dbeta: usize,
): void {
  const invN = 1.0 / f64(N);
  for (let c = 0; c < C; c++) {
    let sumDy: f64 = 0;
    let sumDyXhat: f64 = 0;
    const g = f64Load(gamma, c);
    const istd = f64Load(invStd, c);
    for (let n = 0; n < N; n++) {
      const dy = f64Load(dout, n * C + c);
      sumDy += dy;
      sumDyXhat += dy * f64Load(xhat, n * C + c);
    }
    f64Store(dbeta, c, f64Load(dbeta, c) + sumDy);
    f64Store(dgamma, c, f64Load(dgamma, c) + sumDyXhat);
    for (let n = 0; n < N; n++) {
      const dy = f64Load(dout, n * C + c);
      const xh = f64Load(xhat, n * C + c);
      // dx = (γ * invStd / N) * (N*dy - sumDy - xhat*sumDyXhat)
      const d =
        g *
        istd *
        invN *
        (f64(N) * dy - sumDy - xh * sumDyXhat);
      f64Store(dx, n * C + c, d);
    }
  }
  void mean;
}

/**
 * One mini-batch with BatchNorm on hidden layers (Linear→BN→Act→Dropout).
 * Returns sum of per-sample losses (caller divides by B).
 */
function trainBatchWithBn(
  X: usize,
  y: usize,
  indices: usize,
  start: i32,
  B: i32,
  nIn: i32,
  yStride: i32,
  widths: usize,
  nLayers: i32,
  params: usize,
  nWeightParams: i32,
  hiddenAct: i32,
  task: i32,
  leakySlope: f64,
  eluAlpha: f64,
  maxW: i32,
  dropoutP: f64,
  lossKind: i32,
  huberDelta: f64,
  bnMomentum: f64,
  bnEps: f64,
  bnRunning: usize,
  grad: usize,
  bnMean: usize,
  bnInvStd: usize,
  bnLin: usize,
  bnXhat: usize,
  saveLin: usize,
  saveXhat: usize,
  savePost: usize,
  saveMask: usize,
  saveMean: usize,
  saveInvStd: usize,
  outBuf: usize,
  probs: usize,
  delta: usize,
): f64 {
  const useDrop = anyDropout(nLayers, dropoutP);
  if (useDrop) prngUseStream(STREAM_MLP_DROPOUT);

  // Layer-wise forward
  for (let L = 0; L < nLayers; L++) {
    const fanIn = i32Load(widths, L);
    const fanOut = i32Load(widths, L + 1);
    const isOut = L == nLayers - 1;
    let wOff = 0;
    for (let k = 0; k < L; k++) {
      const fi = i32Load(widths, k);
      const fo = i32Load(widths, k + 1);
      wOff += fo * fi + fo;
    }
    const bOff = wOff + fanOut * fanIn;

    // Linear for each sample → bnLin[s*fanOut+o] (packed by fanOut, not maxW)
    for (let s = 0; s < B; s++) {
      const row = i32Load(indices, start + s);
      for (let o = 0; o < fanOut; o++) {
        let sum = f64Load(params, bOff + o);
        for (let i = 0; i < fanIn; i++) {
          let xi: f64;
          if (L == 0) {
            xi = f64Load(X + usize(row * nIn) * 8, i);
          } else {
            xi = f64Load(savePost, s * nLayers * maxW + (L - 1) * maxW + i);
          }
          sum += f64Load(params, wOff + o * fanIn + i) * xi;
        }
        f64Store(bnLin, s * fanOut + o, sum);
        f64Store(saveLin, s * nLayers * maxW + L * maxW + o, sum);
      }
    }

    if (!isOut) {
      let bnOff = nWeightParams;
      let runOff = 0;
      for (let k = 0; k < L; k++) {
        const fo = i32Load(widths, k + 1);
        bnOff += 2 * fo;
        runOff += 2 * fo;
      }
      for (let o = 0; o < fanOut; o++) {
        let sum: f64 = 0;
        for (let s = 0; s < B; s++) {
          sum += f64Load(saveLin, s * nLayers * maxW + L * maxW + o);
        }
        const mean = sum / f64(B);
        let varSum: f64 = 0;
        for (let s = 0; s < B; s++) {
          const d =
            f64Load(saveLin, s * nLayers * maxW + L * maxW + o) - mean;
          varSum += d * d;
        }
        const varB = varSum / f64(B);
        const invStd = 1.0 / Math.sqrt(varB + bnEps);
        f64Store(saveMean, L * maxW + o, mean);
        f64Store(saveInvStd, L * maxW + o, invStd);
        const g = f64Load(params, bnOff + o);
        const b = f64Load(params, bnOff + fanOut + o);
        for (let s = 0; s < B; s++) {
          const xv = f64Load(saveLin, s * nLayers * maxW + L * maxW + o);
          const xh = (xv - mean) * invStd;
          f64Store(saveXhat, s * nLayers * maxW + L * maxW + o, xh);
          const bnOut = xh * g + b;
          // activation + dropout
          const actK = layerAct(L, hiddenAct);
          let a = actForward(actK, bnOut, leakySlope, eluAlpha);
          let keep: f64 = 1.0;
          const pL = useDrop ? layerDrop(L, dropoutP) : 0.0;
          if (pL > 0.0) {
            a = applyDropout(a, pL, gAlphaDrop != 0 && actK == MLP_ACT_SELU);
            keep = gMaskOut;
          }
          f64Store(savePost, s * nLayers * maxW + L * maxW + o, a);
          f64Store(saveMask, s * nLayers * maxW + L * maxW + o, keep);
        }
        const varU = B > 1 ? varSum / f64(B - 1) : varB;
        const rMean = f64Load(bnRunning, runOff + o);
        const rVar = f64Load(bnRunning, runOff + fanOut + o);
        f64Store(
          bnRunning,
          runOff + o,
          (1.0 - bnMomentum) * rMean + bnMomentum * mean,
        );
        f64Store(
          bnRunning,
          runOff + fanOut + o,
          (1.0 - bnMomentum) * rVar + bnMomentum * varU,
        );
      }
    } else {
      // Output layer: linear only (task head)
      for (let s = 0; s < B; s++) {
        for (let o = 0; o < fanOut; o++) {
          let z = f64Load(saveLin, s * nLayers * maxW + L * maxW + o);
          if (task == MLP_TASK_BINARY) {
            z = actForward(MLP_ACT_SIGMOID, z, leakySlope, eluAlpha);
          } else if (task == MLP_TASK_REGRESSION) {
            // linear
          }
          // multiclass: leave logits; softmax in loss
          f64Store(savePost, s * nLayers * maxW + L * maxW + o, z);
        }
      }
    }
  }

  // Per-sample loss + output delta, then backward through layers
  let lossSum: f64 = 0;
  // We accumulate weight grads across samples; BN affine grads too.
  // Process sample-by-sample for output loss, but BN backward is batch-wise.

  // First: compute output deltas and loss; store delta at saveMask? use delta buffer per sample sequentially for weight grads of output layer, accumulate BN dout

  // dout for last hidden BN: accumulate after backprop through act
  // Allocate mental model: for each sample, set outBuf from savePost, call loss part only

  for (let s = 0; s < B; s++) {
    const row = i32Load(indices, start + s);
    const yPtr = y + usize(row * yStride) * 8;
    const nOut = i32Load(widths, nLayers);
    for (let o = 0; o < nOut; o++) {
      f64Store(outBuf, o, f64Load(savePost, s * nLayers * maxW + (nLayers - 1) * maxW + o));
    }
    // zero delta
    for (let i = 0; i < nLayers * maxW; i++) f64Store(delta, i, 0);

    const loss = outputLoss(
      task,
      nOut,
      outBuf,
      yPtr,
      probs,
      delta,
      (nLayers - 1) * maxW,
      lossKind,
      huberDelta,
      saveLin + usize(s * nLayers * maxW + (nLayers - 1) * maxW) * 8,
    );
    lossSum += loss;

    // Store per-sample output delta into saveMask temporarily? 
    // Use saveLin's output slot? Better: write to bnLin plane as dout_out[s,o]
    for (let o = 0; o < nOut; o++) {
      f64Store(bnLin, s * nOut + o, f64Load(delta, (nLayers - 1) * maxW + o));
    }
  }

  // Backward layers from output to input
  for (let L = nLayers - 1; L >= 0; L--) {
    const fanIn = i32Load(widths, L);
    const fanOut = i32Load(widths, L + 1);
    const isOut = L == nLayers - 1;
    let wOff = 0;
    for (let k = 0; k < L; k++) {
      const fi = i32Load(widths, k);
      const fo = i32Load(widths, k + 1);
      wOff += fo * fi + fo;
    }
    const bOff = wOff + fanOut * fanIn;

    if (isOut) {
      // dL/dz already in bnLin[s*fanOut+o]; accumulate W/b grads
      for (let s = 0; s < B; s++) {
        for (let o = 0; o < fanOut; o++) {
          const d = f64Load(bnLin, s * fanOut + o);
          f64Store(grad, bOff + o, f64Load(grad, bOff + o) + d);
          for (let i = 0; i < fanIn; i++) {
            const xi = f64Load(
              savePost,
              s * nLayers * maxW + (L - 1) * maxW + i,
            );
            f64Store(
              grad,
              wOff + o * fanIn + i,
              f64Load(grad, wOff + o * fanIn + i) + d * xi,
            );
          }
        }
        // propagate to previous post → store as dout into bnXhat packed by fanIn
        for (let i = 0; i < fanIn; i++) {
          let acc: f64 = 0;
          for (let o = 0; o < fanOut; o++) {
            acc +=
              f64Load(bnLin, s * fanOut + o) *
              f64Load(params, wOff + o * fanIn + i);
          }
          f64Store(bnXhat, s * fanIn + i, acc);
        }
      }
    } else {
      // Hidden: dout arrives in bnXhat[s*fanOut+o] from previous iteration's fanIn
      // On first hidden from output, fanIn of output == fanOut of this layer — copied above.
      // Convert: incoming d(post) → through dropout mask → act backward → d(bn_out)
      for (let s = 0; s < B; s++) {
        for (let o = 0; o < fanOut; o++) {
          let d = f64Load(bnXhat, s * fanOut + o);
          const keep = f64Load(saveMask, s * nLayers * maxW + L * maxW + o);
          const xh = f64Load(saveXhat, s * nLayers * maxW + L * maxW + o);
          const g = f64Load(params, /* gamma */ 0); // filled below
          void g;
          void xh;
          // bn_out = xhat*gamma+beta; post = act(bn_out)*keep
          // Recover bn_out from xhat*gamma+beta
          let bnOff = nWeightParams;
          for (let k = 0; k < L; k++) bnOff += 2 * i32Load(widths, k + 1);
          const gamma = f64Load(params, bnOff + o);
          const beta = f64Load(params, bnOff + fanOut + o);
          const bnOut = xh * gamma + beta;
          d *= keep;
          d *= actBackward(layerAct(L, hiddenAct), bnOut, leakySlope, eluAlpha);
          f64Store(bnLin, s * fanOut + o, d); // dL/d(bn_out)
        }
      }

      let bnOff = nWeightParams;
      let runOff = 0;
      for (let k = 0; k < L; k++) {
        const fo = i32Load(widths, k + 1);
        bnOff += 2 * fo;
        runOff += 2 * fo;
      }
      // Pack xhat for this layer into save plane already; mean/invStd in saveMean
      // bnTrainBackward needs contiguous N*C — pack from saveXhat
      for (let s = 0; s < B; s++) {
        for (let o = 0; o < fanOut; o++) {
          f64Store(
            bnXhat,
            s * fanOut + o,
            f64Load(saveXhat, s * nLayers * maxW + L * maxW + o),
          );
        }
      }
      // dout is in bnLin; xhat packed in bnXhat — but bnTrainBackward writes dx into dx buffer
      // Use saveLin plane as dx temp (overwrite OK after forward)
      for (let o = 0; o < fanOut; o++) {
        f64Store(bnMean, o, f64Load(saveMean, L * maxW + o));
        f64Store(bnInvStd, o, f64Load(saveInvStd, L * maxW + o));
      }
      const gammaPtr = params + usize(bnOff) * 8;
      // dgamma/dbeta accumulate into grad at bnOff
      // Temporary zero slice? bnTrainBackward ADDS to dgamma/dbeta
      bnTrainBackward(
        bnLin,
        bnXhat,
        bnMean,
        bnInvStd,
        gammaPtr,
        B,
        fanOut,
        saveLin, // dx written here packed B*fanOut — careful layout uses maxW saves
        grad + usize(bnOff) * 8,
        grad + usize(bnOff + fanOut) * 8,
      );
      // Repack dx from saveLin (B*fanOut) — wait, bnTrainBackward writes dx as n*C+c
      // with C=fanOut into saveLin as f64 indices — but saveLin is used as usize pointer
      // with f64Store(saveLin, n*C+c) — OK packed.

      // Copy dx to bnXhat for weight grads; then W/b grads from dx and previous post
      for (let s = 0; s < B; s++) {
        for (let o = 0; o < fanOut; o++) {
          const d = f64Load(saveLin, s * fanOut + o); // dx = dL/d(linear)
          f64Store(grad, bOff + o, f64Load(grad, bOff + o) + d);
          for (let i = 0; i < fanIn; i++) {
            let xi: f64;
            if (L == 0) {
              const row = i32Load(indices, start + s);
              xi = f64Load(X + usize(row * nIn) * 8, i);
            } else {
              xi = f64Load(savePost, s * nLayers * maxW + (L - 1) * maxW + i);
            }
            f64Store(
              grad,
              wOff + o * fanIn + i,
              f64Load(grad, wOff + o * fanIn + i) + d * xi,
            );
          }
        }
        if (L > 0) {
          for (let i = 0; i < fanIn; i++) {
            let acc: f64 = 0;
            for (let o = 0; o < fanOut; o++) {
              acc +=
                f64Load(saveLin, s * fanOut + o) *
                f64Load(params, wOff + o * fanIn + i);
            }
            f64Store(bnXhat, s * fanIn + i, acc); // dout for previous layer post
          }
        }
      }
      void runOff;
    }
  }

  return lossSum;
}

/**
 * L1/L2 penalties on weights only (not biases), M-10.
 * Returns l1·Σ|w| + l2·Σ w²; adds ∂/∂w to grad when addGrad≠0.
 */
function weightPenalties(
  params: usize,
  grad: usize,
  widths: usize,
  nLayers: i32,
  l1: f64,
  l2: f64,
  addGrad: i32,
): f64 {
  if (l1 == 0 && l2 == 0) return 0;
  let pen: f64 = 0;
  let wOff = 0;
  for (let L = 0; L < nLayers; L++) {
    const fanIn = i32Load(widths, L);
    const fanOut = i32Load(widths, L + 1);
    const nW = fanOut * fanIn;
    for (let i = 0; i < nW; i++) {
      const w = f64Load(params, wOff + i);
      pen += l1 * abs(w) + l2 * w * w;
      if (addGrad != 0) {
        let g = f64Load(grad, wOff + i);
        if (l1 != 0) {
          if (w > 0) g += l1;
          else if (w < 0) g -= l1;
        }
        if (l2 != 0) g += 2.0 * l2 * w;
        f64Store(grad, wOff + i, g);
      }
    }
    wOff += nW + fanOut; // skip biases
  }
  return pen;
}

/** Global L2 grad clip (PyTorch clip_grad_norm_, eps=1e-6). */
function clipGradNorm(grad: usize, nParams: i32, maxNorm: f64): void {
  let sumSq: f64 = 0;
  for (let i = 0; i < nParams; i++) {
    const g = f64Load(grad, i);
    sumSq += g * g;
  }
  const totalNorm = Math.sqrt(sumSq);
  let coef = maxNorm / (totalNorm + 1e-6);
  if (coef > 1.0) coef = 1.0;
  for (let i = 0; i < nParams; i++) {
    f64Store(grad, i, f64Load(grad, i) * coef);
  }
}

/** Mean loss on a hold-out set (inference mode — dropout off; no L1/L2). */
function evalMeanLoss(
  X: usize,
  y: usize,
  m: i32,
  nIn: i32,
  widths: usize,
  nLayers: i32,
  params: usize,
  hiddenAct: i32,
  task: i32,
  leakySlope: f64,
  eluAlpha: f64,
  maxW: i32,
  pre: usize,
  post: usize,
  outBuf: usize,
  probs: usize,
  lossKind: i32,
  huberDelta: f64,
  useBn: i32,
  bnEps: f64,
  bnRunning: usize,
  nWeightParams: i32,
): f64 {
  if (m < 1) return Infinity;
  const nOut = i32Load(widths, nLayers);
  const yStride = task == MLP_TASK_REGRESSION ? nOut : 1;
  let sum: f64 = 0;
  gBatchW = 0;
  for (let row = 0; row < m; row++) {
    const xPtr = X + usize(row * nIn) * 8;
    const yPtr = y + usize(row * yStride) * 8;
    if (useBn != 0) {
      forwardSampleBnEval(
        xPtr,
        nIn,
        widths,
        nLayers,
        params,
        nWeightParams,
        hiddenAct,
        task,
        leakySlope,
        eluAlpha,
        maxW,
        pre,
        post,
        outBuf,
        bnEps,
        bnRunning,
      );
    } else {
      forwardSample(
        xPtr,
        nIn,
        widths,
        nLayers,
        params,
        hiddenAct,
        task,
        leakySlope,
        eluAlpha,
        maxW,
        pre,
        post,
        outBuf,
        0.0,
        0,
        0,
      );
    }
    sum += outputLoss(task, nOut, outBuf, yPtr, probs, 0, 0, lossKind, huberDelta, pre + usize((nLayers - 1) * maxW) * 8);
  }
  if (gClassW != 0 && task != MLP_TASK_REGRESSION && gBatchW > 0) return sum / gBatchW;
  return sum / f64(m);
}

/**
 * Full fit with optional dropout (M-10) and early stopping (M-12).
 *
 * scratch layout:
 *   indices[m] i32
 *   + pre + post + out + probs + delta + mask  (mask = nLayers*maxW f64)
 *
 * Early stopping: factory off (earlyStopping=0). When on, requires mVal>=1,
 * patience (factory 5), minImprovement (factory 0); restores bestParams at the
 * end of training whatever the stop reason.
 * skipInit≠0 resumes without re-init (F-50 pause/resume host loop).
 * outAdamT / inOutEpoch: i32 scalars for resume (may be 0 to skip).
 */
export function mlpFit(
  X: usize,
  y: usize,
  m: i32,
  widths: usize,
  nLayers: i32,
  hiddenAct: i32,
  task: i32,
  leakySlope: f64,
  eluAlpha: f64,
  opt: i32,
  lr: f64,
  beta1: f64,
  beta2: f64,
  eps: f64,
  weightDecay: f64,
  momentum: f64,
  dampening: f64,
  nesterov: i32,
  batchSize: i32,
  epochs: i32,
  shuffle: i32,
  params: usize,
  grad: usize,
  mBuf: usize,
  vBuf: usize,
  scratch: usize,
  outHistory: usize,
  outFinalLoss: usize,
  dropoutP: f64,
  earlyStopping: i32,
  patience: i32,
  minImprovement: f64,
  Xval: usize,
  yval: usize,
  mVal: i32,
  bestParams: usize,
  skipInit: i32,
  inAdamT: i32,
  startEpoch: i32,
  outAdamT: usize,
  outStoppedEpoch: usize,
  lossKind: i32,
  huberDelta: f64,
  l1Penalty: f64,
  l2Penalty: f64,
  gradClip: i32,
  gradClipMax: f64,
  // SPI-50 trailing (zeros = prior behavior)
  useBn: i32,
  bnMomentum: f64,
  bnEps: f64,
  bnRunning: usize, // running mean||var for hidden layers; required if useBn
  scheduleKind: i32,
  scheduleStep: i32,
  scheduleGamma: f64,
  schedulePatience: i32,
  outBnSkipped: usize,
  // §B trailing: third opt state + flags (0 = prior behavior)
  sBuf: usize,
  amsgrad: i32,
  rmsCentered: i32,
): i32 {
  if (m < 1 || nLayers < 1 || nLayers > MAX_LAYERS) return ERR_SHAPE;
  if (!(lr > 0) || batchSize < 1 || epochs < 1) return ERR_DOMAIN;
  if (prngIsSeeded() == 0) return ERR_DOMAIN;
  if (task < 0 || task > 2) return ERR_DOMAIN;
  if (opt < MLP_OPT_SGD || opt > MLP_OPT_ADAMAX) return ERR_DOMAIN;
  if (lossKind < MLP_LOSS_MSE || lossKind > MLP_LOSS_LOGCOSH) return ERR_DOMAIN;
  if (lossKind == MLP_LOSS_HUBER && !(huberDelta > 0)) return ERR_DOMAIN;
  if (l1Penalty < 0 || l2Penalty < 0) return ERR_DOMAIN;
  if (gradClip != 0 && !(gradClipMax > 0)) return ERR_DOMAIN;
  if (dropoutP < 0.0 || dropoutP >= 1.0 || !isFinite(dropoutP)) return ERR_DOMAIN;
  if (earlyStopping != 0 && (mVal < 1 || patience < 1)) return ERR_DOMAIN;
  if (startEpoch < 0 || startEpoch >= epochs) return ERR_DOMAIN;
  if (useBn != 0) {
    if (!(bnEps > 0) || !(bnMomentum >= 0) || bnMomentum > 1) return ERR_DOMAIN;
    if (bnRunning == 0) return ERR_DOMAIN;
    if (nLayers < 2) return ERR_DOMAIN; // need ≥1 hidden for BN
  }
  if (
    scheduleKind < MLP_SCHED_NONE ||
    scheduleKind > MLP_SCHED_ONECYCLE
  )
    return ERR_DOMAIN;
  if (
    (scheduleKind == MLP_SCHED_STEP ||
      scheduleKind == MLP_SCHED_COSINE ||
      scheduleKind == MLP_SCHED_COSINE_RESTARTS ||
      scheduleKind == MLP_SCHED_LINEAR) &&
    scheduleStep < 1
  )
    return ERR_DOMAIN;
  if (
    (scheduleKind == MLP_SCHED_COSINE_RESTARTS || scheduleKind == MLP_SCHED_LINEAR) &&
    !(scheduleGamma >= 0)
  )
    return ERR_DOMAIN;
  if (
    (scheduleKind == MLP_SCHED_STEP ||
      scheduleKind == MLP_SCHED_EXP ||
      scheduleKind == MLP_SCHED_PLATEAU) &&
    !(scheduleGamma > 0)
  )
    return ERR_DOMAIN;
  // Cosine: gamma = eta_min (≥ 0); step/exp/plateau still require gamma > 0.
  if (scheduleKind == MLP_SCHED_COSINE && !(scheduleGamma >= 0))
    return ERR_DOMAIN;
  if (scheduleKind == MLP_SCHED_PLATEAU && schedulePatience < 1)
    return ERR_DOMAIN;

  const nIn = i32Load(widths, 0);
  const nOut = i32Load(widths, nLayers);
  if (nIn < 1 || nOut < 1) return ERR_DOMAIN;
  // M-14: multi-output regression allowed; binary stays scalar; multiclass nOut>=2
  if (task == MLP_TASK_BINARY && nOut != 1) return ERR_DOMAIN;
  if (task == MLP_TASK_MULTICLASS && nOut < 2) return ERR_DOMAIN;

  let maxW = nOut;
  for (let L = 1; L <= nLayers; L++) {
    const w = i32Load(widths, L);
    if (w > maxW) maxW = w;
  }

  const nParams = mlpTotalParamCount(widths, nLayers, useBn);
  const nWeightParams = mlpParamCount(widths, nLayers);
  const nBatches = (m + batchSize - 1) / batchSize;
  const ocTotal = epochs * nBatches;
  if (scheduleKind == MLP_SCHED_ONECYCLE && gOcPct * f64(ocTotal) - 1.0 == 0.0) return ERR_DOMAIN; // torch: 0 / 0
  const chunked = gChunkEnd > 0;
  const resume = chunked && skipInit != 0 && startEpoch > 0;
  const epEnd = chunked && gChunkEnd < epochs ? gChunkEnd : epochs;
  if (epEnd <= startEpoch) return ERR_DOMAIN;
  let ocStep = resume ? gResOcStep : startEpoch * nBatches;
  if (skipInit == 0) {
    const rcInit = mlpInitWeights(widths, nLayers, params);
    if (rcInit != OK) return rcInit;
    if (useBn != 0) {
      // γ=1, β=0 after weight block; running mean=0 var=1
      let off = nWeightParams;
      for (let L = 0; L < nLayers - 1; L++) {
        const fo = i32Load(widths, L + 1);
        for (let o = 0; o < fo; o++) f64Store(params, off++, 1.0); // gamma
        for (let o = 0; o < fo; o++) f64Store(params, off++, 0.0); // beta
      }
      const nRun = mlpBnRunningCount(widths, nLayers);
      let ro = 0;
      for (let L = 0; L < nLayers - 1; L++) {
        const fo = i32Load(widths, L + 1);
        for (let o = 0; o < fo; o++) f64Store(bnRunning, ro++, 0.0);
        for (let o = 0; o < fo; o++) f64Store(bnRunning, ro++, 1.0);
      }
      if (ro != nRun) {
        /* layout self-check */ }
    }
    for (let i = 0; i < nParams; i++) {
      f64Store(grad, i, 0);
      f64Store(mBuf, i, 0);
      f64Store(vBuf, i, 0);
      if (sBuf != 0) f64Store(sBuf, i, 0);
    }
  }

  const indices = scratch;
  const pre = indices + usize(m) * 4;
  const post = pre + usize(nLayers * maxW) * 8;
  const outBuf = post + usize(nLayers * maxW) * 8;
  const probs = outBuf + usize(maxW) * 8;
  const delta = probs + usize(maxW) * 8;
  const mask = delta + usize(nLayers * maxW) * 8;
  // BN batch workspace (only used when useBn≠0)
  const bnMean = mask + usize(nLayers * maxW) * 8;
  const bnInvStd = bnMean + usize(maxW) * 8;
  const bnLin = bnInvStd + usize(maxW) * 8; // batchSize * maxW
  const bnXhat = bnLin + usize(batchSize * maxW) * 8;
  // per-layer saved for backward: lin, xhat, post, mask  (B * nLayers * maxW each)
  const saveLin = bnXhat + usize(batchSize * maxW) * 8;
  const saveXhat = saveLin + usize(batchSize * nLayers * maxW) * 8;
  const savePost = saveXhat + usize(batchSize * nLayers * maxW) * 8;
  const saveMask = savePost + usize(batchSize * nLayers * maxW) * 8;
  const saveMean = saveMask + usize(batchSize * nLayers * maxW) * 8;
  const saveInvStd = saveMean + usize(nLayers * maxW) * 8;

  if (!resume) {
    for (let i = 0; i < m; i++) i32Store(indices, i, i);
    // Row shuffling and dropout each continue their own stream across samples and epochs.
    prngSelectStream(STREAM_MLP_SHUFFLE);
    prngSelectStream(STREAM_MLP_DROPOUT);
  }

  let adamT = skipInit != 0 ? inAdamT : 0;
  let lastLoss: f64 = resume ? gResLastLoss : 0;
  let bestVal = resume ? gResBestVal : Infinity;
  let stale: i32 = resume ? gResStale : 0;
  let stoppedAt = epochs;
  let bnSkipped: i32 = resume ? gResBnSkipped : 0;
  let lrNow = resume ? gResLrNow : lr;
  let plateauBest = resume ? gResPlateauBest : Infinity;
  let plateauBad: i32 = resume ? gResPlateauBad : 0;
  const yStride = task == MLP_TASK_REGRESSION ? nOut : 1;

  if (earlyStopping != 0 && bestParams != 0 && !resume) {
    copyParams(params, bestParams, nParams);
  }

  for (let ep = startEpoch; ep < epEnd; ep++) {
    // M-13 schedules (step/exp/cosine closed form; plateau after prior epoch)
    if (gWarmEpochs > 0 && ep < gWarmEpochs && scheduleKind != MLP_SCHED_ONECYCLE) {
      lrNow = lr * (gWarmStart + ((1.0 - gWarmStart) * f64(ep)) / f64(gWarmEpochs));
    } else if (scheduleKind == MLP_SCHED_NONE || scheduleKind == MLP_SCHED_PLATEAU) {
      if (gWarmEpochs > 0 && ep == gWarmEpochs) lrNow = lr;
    } else if (scheduleKind != MLP_SCHED_ONECYCLE) {
      lrNow = mlpScheduleLrExt(
        lr,
        scheduleKind,
        ep - gWarmEpochs,
        scheduleStep,
        scheduleGamma,
      );
    }

    if (shuffle != 0) {
      prngUseStream(STREAM_MLP_SHUFFLE);
      for (let i = m - 1; i > 0; i--) {
        const j = i32(prngNextBounded(u64(i + 1)));
        const a = i32Load(indices, i);
        i32Store(indices, i, i32Load(indices, j));
        i32Store(indices, j, a);
      }
    }

    let epochLoss: f64 = 0;
    let seen = 0;
    let start = 0;
    while (start < m) {
      let end = start + batchSize;
      if (end > m) end = m;
      const B = end - start;

      // M-11: BN + singleton batch → skip (variance undefined)
      if (useBn != 0 && B < 2) {
        bnSkipped++;
        start = end;
        continue;
      }

      for (let i = 0; i < nParams; i++) f64Store(grad, i, 0);
      let batchLoss: f64 = 0;
  gBatchW = 0;

      if (useBn != 0) {
        batchLoss = trainBatchWithBn(
          X,
          y,
          indices,
          start,
          B,
          nIn,
          yStride,
          widths,
          nLayers,
          params,
          nWeightParams,
          hiddenAct,
          task,
          leakySlope,
          eluAlpha,
          maxW,
          dropoutP,
          lossKind,
          huberDelta,
          bnMomentum,
          bnEps,
          bnRunning,
          grad,
          bnMean,
          bnInvStd,
          bnLin,
          bnXhat,
          saveLin,
          saveXhat,
          savePost,
          saveMask,
          saveMean,
          saveInvStd,
          outBuf,
          probs,
          delta,
        );
      } else {
        for (let s = start; s < end; s++) {
          const row = i32Load(indices, s);
          const xPtr = X + usize(row * nIn) * 8;
          const yPtr = y + usize(row * yStride) * 8;
          forwardSample(
            xPtr,
            nIn,
            widths,
            nLayers,
            params,
            hiddenAct,
            task,
            leakySlope,
            eluAlpha,
            maxW,
            pre,
            post,
            outBuf,
            dropoutP,
            1,
            mask,
          );
          batchLoss += backwardSample(
            xPtr,
            yPtr,
            widths,
            nLayers,
            params,
            hiddenAct,
            task,
            leakySlope,
            eluAlpha,
            maxW,
            pre,
            post,
            outBuf,
            probs,
            delta,
            grad,
            mask,
            lossKind,
            huberDelta,
          );
        }
      }

      const invB = invBatch(task, B);
      for (let i = 0; i < nParams; i++) {
        f64Store(grad, i, f64Load(grad, i) * invB);
      }
      batchLoss *= invB; // mean task loss
      // M-10: L1/L2 on weights (not biases); once per batch (not ×B)
      const pen = weightPenalties(
        params,
        grad,
        widths,
        nLayers,
        l1Penalty,
        l2Penalty,
        1,
      );
      if (gradClip != 0) clipGradNorm(grad, nParams, gradClipMax);
      epochLoss += batchLoss * f64(B);
      seen += B;
      batchLoss += pen; // reported batch objective

      let beta1Now = beta1;
      let momentumNow = momentum;
      if (scheduleKind == MLP_SCHED_ONECYCLE) {
        oneCycleAt(ocStep, ocTotal, lr);
        ocStep++;
        lrNow = gOcLr;
        if (gOcCycleMom != 0) {
          if (opt == MLP_OPT_SGD || opt == MLP_OPT_RMSPROP) momentumNow = gOcMom;
          else if (opt != MLP_OPT_ADAGRAD && opt != MLP_OPT_ADADELTA) beta1Now = gOcMom;
        }
      }
      adamT = applyOptimizer(
        opt,
        params,
        grad,
        mBuf,
        vBuf,
        sBuf,
        nParams,
        lrNow,
        beta1Now,
        beta2,
        eps,
        weightDecay,
        momentumNow,
        dampening,
        nesterov,
        adamT,
        amsgrad,
        rmsCentered,
      );
      start = end;
    }

    lastLoss = seen > 0 ? epochLoss / f64(seen) : lastLoss;
    if (outHistory != 0) f64Store(outHistory, ep, lastLoss);

    let monitor = lastLoss;
    if (earlyStopping != 0) {
      const valLoss = evalMeanLoss(
        Xval,
        yval,
        mVal,
        nIn,
        widths,
        nLayers,
        params,
        hiddenAct,
        task,
        leakySlope,
        eluAlpha,
        maxW,
        pre,
        post,
        outBuf,
        probs,
        lossKind,
        huberDelta,
        useBn,
        bnEps,
        bnRunning,
        nWeightParams,
      );
      monitor = valLoss;
      if (valLoss + minImprovement < bestVal) {
        bestVal = valLoss;
        stale = 0;
        if (bestParams != 0) copyParams(params, bestParams, nParams);
      } else {
        stale++;
        if (stale >= patience) {
          stoppedAt = ep + 1;
          if (bestParams != 0) copyParams(bestParams, params, nParams);
          break;
        }
      }
    }

    // Reduce-on-plateau (M-13): torch.optim.lr_scheduler.ReduceLROnPlateau with its defaults.
    if (scheduleKind == MLP_SCHED_PLATEAU) {
      gPlBest = plateauBest;
      gPlBad = plateauBad;
      lrNow = plateauStep(monitor, lrNow, scheduleGamma, schedulePatience);
      plateauBest = gPlBest;
      plateauBad = gPlBad;
    }
  }

  if (chunked) {
    gResBestVal = bestVal;
    gResStale = stale;
    gResPlateauBest = plateauBest;
    gResPlateauBad = plateauBad;
    gResLrNow = lrNow;
    gResLastLoss = lastLoss;
    gResBnSkipped = bnSkipped;
    gResOcStep = ocStep;
  }
  // Early stopping keeps the best-validation weights whatever the stop reason
  // (patience reached or the epoch budget ran out), like Keras
  // restore_best_weights / sklearn's best_loss checkpoint. Chunks: only at the real end.
  if (earlyStopping != 0 && bestParams != 0 && bestVal < Infinity && (epEnd == epochs || stoppedAt < epochs)) {
    copyParams(bestParams, params, nParams);
  }

  f64Store(outFinalLoss, 0, lastLoss);
  if (outAdamT != 0) i32Store(outAdamT, 0, adamT);
  if (outStoppedEpoch != 0) i32Store(outStoppedEpoch, 0, stoppedAt);
  if (outBnSkipped != 0) i32Store(outBnSkipped, 0, bnSkipped);
  return OK;
}


// ── Reduce-on-plateau ─────────────────────────────────────────────────────
let gPlBest: f64 = Infinity;
let gPlBad: i32 = 0;

/**
 * One step of torch.optim.lr_scheduler.ReduceLROnPlateau with its defaults (mode "min", threshold 1e-4
 * relative, cooldown 0, min_lr 0, eps 1e-8), state in gPlBest / gPlBad: an epoch improves when
 * monitor < best·(1 − 1e-4); after more than `patience` epochs without improvement the rate is multiplied by
 * `factor` (unless that changes it by 1e-8 or less) and the count restarts. Returns the new rate.
 */
function plateauStep(monitor: f64, lr: f64, factor: f64, patience: i32): f64 {
  if (monitor < gPlBest * (1.0 - 1e-4)) {
    gPlBest = monitor;
    gPlBad = 0;
  } else {
    gPlBad++;
  }
  if (gPlBad > patience) {
    const next = max(lr * factor, 0.0);
    if (lr - next > 1e-8) lr = next;
    gPlBad = 0;
  }
  return lr;
}

/** The plateau schedule over a sequence of monitored losses (tests): outLr[i] = rate after step i. */
export function mlpPlateauSequence(monitors: usize, n: i32, lr0: f64, factor: f64, patience: i32, outLr: usize): i32 {
  gPlBest = Infinity;
  gPlBad = 0;
  let lr = lr0;
  for (let i = 0; i < n; i++) {
    lr = plateauStep(f64Load(monitors, i), lr, factor, patience);
    f64Store(outLr, i, lr);
  }
  return 0;
}

/**
 * Epoch schedules incl. CosineAnnealingWarmRestarts (T_0 = stepSize, eta_min = gamma, T_mult from
 * mlpSetScheduleOptions; restart epochs found exactly with integers) and LinearLR
 * (start 1 → end factor gamma over stepSize epochs). Others as mlpScheduleLr.
 */
export function mlpScheduleLrExt(
  baseLr: f64,
  scheduleKind: i32,
  epoch: i32,
  stepSize: i32,
  gamma: f64,
): f64 {
  if (!(baseLr > 0) || epoch < 0) return baseLr;
  if (scheduleKind == MLP_SCHED_COSINE_RESTARTS) {
    if (stepSize < 1) return baseLr;
    let start: i64 = 0;
    let len: i64 = i64(stepSize);
    while (i64(epoch) >= start + len) {
      start += len;
      len *= i64(gTMult);
    }
    const tCur = f64(i64(epoch) - start);
    return gamma + ((baseLr - gamma) * (1.0 + Math.cos((PI * tCur) / f64(len)))) * 0.5;
  }
  if (scheduleKind == MLP_SCHED_LINEAR) {
    if (stepSize < 1) return baseLr;
    const e = epoch < stepSize ? epoch : stepSize;
    return baseLr * (1.0 + ((gamma - 1.0) * f64(e)) / f64(stepSize));
  }
  return mlpScheduleLr(baseLr, scheduleKind, epoch, stepSize, gamma);
}

function cosAnneal(start: f64, end: f64, pct: f64): f64 {
  return end + ((start - end) / 2.0) * (Math.cos(PI * pct) + 1.0);
}

/** OneCycleLR (two phases, cosine annealing) at optimizer step `step` of `total`: gOcLr, gOcMom. */
function oneCycleAt(step: i32, total: i32, maxLr: f64): void {
  const initLr = maxLr / gOcDiv;
  const minLr = initLr / gOcFinalDiv;
  const end1 = gOcPct * f64(total) - 1.0;
  const end2 = f64(total) - 1.0;
  const sN = f64(step);
  if (sN <= end1) {
    const pct = sN / end1;
    gOcLr = cosAnneal(initLr, maxLr, pct);
    gOcMom = cosAnneal(gOcMaxMom, gOcBaseMom, pct);
  } else {
    const pct = (sN - end1) / (end2 - end1);
    gOcLr = cosAnneal(maxLr, minLr, pct);
    gOcMom = cosAnneal(gOcBaseMom, gOcMaxMom, pct);
  }
}

/** Test helper: OneCycleLR learning rate and momentum at a step. */
export function mlpOneCycle(step: i32, total: i32, maxLr: f64, outLr: usize, outMom: usize): i32 {
  // torch OneCycleLR: the first phase ends at pct·total − 1 (it may be negative: the schedule then starts in
  // the annealing phase); exactly 0 makes torch divide 0 by 0, refused here.
  const end1 = gOcPct * f64(total) - 1.0;
  if (step < 0 || step >= total || end1 == 0.0 || isNaN(end1)) return ERR_DOMAIN;
  oneCycleAt(step, total, maxLr);
  f64Store(outLr, 0, gOcLr);
  f64Store(outMom, 0, gOcMom);
  return OK;
}

/**
 * Full-batch training objective (no dropout, no BatchNorm): mean task loss (Σ-class-weight
 * normalised when class weights are set) + L1/L2 penalties; gradient into grad.
 * scratch: pre + post (nLayers·maxW each) + out + probs (maxW each) + delta (nLayers·maxW).
 */
export function mlpLossGrad(
  X: usize,
  y: usize,
  m: i32,
  widths: usize,
  nLayers: i32,
  hiddenAct: i32,
  task: i32,
  leakySlope: f64,
  eluAlpha: f64,
  params: usize,
  grad: usize,
  scratch: usize,
  lossKind: i32,
  huberDelta: f64,
  l1Penalty: f64,
  l2Penalty: f64,
): f64 {
  if (m < 1 || nLayers < 1 || nLayers > MAX_LAYERS) return NaN;
  const nIn = i32Load(widths, 0);
  const nOut = i32Load(widths, nLayers);
  let maxW = nOut;
  for (let L = 1; L <= nLayers; L++) {
    const w = i32Load(widths, L);
    if (w > maxW) maxW = w;
  }
  const nParams = mlpParamCount(widths, nLayers);
  const pre = scratch;
  const post = pre + usize(nLayers * maxW) * 8;
  const outBuf = post + usize(nLayers * maxW) * 8;
  const probs = outBuf + usize(maxW) * 8;
  const delta = probs + usize(maxW) * 8;
  const yStride = task == MLP_TASK_REGRESSION ? nOut : 1;
  for (let i = 0; i < nParams; i++) f64Store(grad, i, 0);
  gBatchW = 0;
  let loss: f64 = 0;
  for (let row = 0; row < m; row++) {
    const xPtr = X + usize(row * nIn) * 8;
    const yPtr = y + usize(row * yStride) * 8;
    forwardSample(xPtr, nIn, widths, nLayers, params, hiddenAct, task, leakySlope, eluAlpha, maxW, pre, post, outBuf, 0.0, 0, 0);
    loss += backwardSample(xPtr, yPtr, widths, nLayers, params, hiddenAct, task, leakySlope, eluAlpha, maxW, pre, post, outBuf, probs, delta, grad, 0, lossKind, huberDelta);
  }
  const inv = invBatch(task, m);
  for (let i = 0; i < nParams; i++) f64Store(grad, i, f64Load(grad, i) * inv);
  loss *= inv;
  loss += weightPenalties(params, grad, widths, nLayers, l1Penalty, l2Penalty, 1);
  return loss;
}

@inline
function dotN(a: usize, b: usize, n: i32): f64 {
  let s: f64 = 0;
  for (let i = 0; i < n; i++) s += f64Load(a, i) * f64Load(b, i);
  return s;
}

function maxAbsN(a: usize, n: i32): f64 {
  let mx: f64 = 0;
  for (let i = 0; i < n; i++) {
    const v = abs(f64Load(a, i));
    if (v > mx) mx = v;
  }
  return mx;
}

/**
 * Full-batch L-BFGS = torch.optim.LBFGS: one step(closure) with max_iter = maxIter,
 * max_eval = maxIter·5/4, history_size, lr, tolerance_grad, tolerance_change.
 * lineSearch 0 = PyTorch default (fixed step: min(1, 1/‖g‖₁)·lr first, then lr);
 * 1 = Armijo backtracking (c = 1e-4, halving; not in PyTorch).
 * work: (2·historySize + 4)·nParams + 2·historySize f64. No dropout / BatchNorm.
 * outHistory[k] = loss before iteration k (k < outNIter).
 */
export function mlpFitLbfgs(
  X: usize,
  y: usize,
  m: i32,
  widths: usize,
  nLayers: i32,
  hiddenAct: i32,
  task: i32,
  leakySlope: f64,
  eluAlpha: f64,
  params: usize,
  grad: usize,
  scratch: usize,
  work: usize,
  outHistory: usize,
  outFinalLoss: usize,
  outNIter: usize,
  maxIter: i32,
  historySize: i32,
  lr: f64,
  tolGrad: f64,
  tolChange: f64,
  lineSearch: i32,
  lossKind: i32,
  huberDelta: f64,
  l1Penalty: f64,
  l2Penalty: f64,
  skipInit: i32,
): i32 {
  if (m < 1 || nLayers < 1 || nLayers > MAX_LAYERS) return ERR_SHAPE;
  if (maxIter < 1 || historySize < 1 || !(lr > 0)) return ERR_DOMAIN;
  if (!(tolGrad >= 0) || !(tolChange >= 0)) return ERR_DOMAIN;
  if (task < 0 || task > 2) return ERR_DOMAIN;
  if (lossKind < MLP_LOSS_MSE || lossKind > MLP_LOSS_LOGCOSH) return ERR_DOMAIN;
  if (lossKind == MLP_LOSS_HUBER && !(huberDelta > 0)) return ERR_DOMAIN;
  if (l1Penalty < 0 || l2Penalty < 0) return ERR_DOMAIN;
  const nOut = i32Load(widths, nLayers);
  if (task == MLP_TASK_BINARY && nOut != 1) return ERR_DOMAIN;
  if (task == MLP_TASK_MULTICLASS && nOut < 2) return ERR_DOMAIN;
  const n = mlpParamCount(widths, nLayers);
  if (skipInit == 0) {
    const rc = mlpInitWeights(widths, nLayers, params);
    if (rc != OK) return rc;
  }
  const H = historySize;
  const Sb = work;
  const Yb = Sb + usize(H * n) * 8;
  const d = Yb + usize(H * n) * 8;
  const prevG = d + usize(n) * 8;
  const theta0 = prevG + usize(n) * 8;
  const spare = theta0 + usize(n) * 8;
  const ro = spare + usize(n) * 8;
  const al = ro + usize(H) * 8;

  let loss = mlpLossGrad(X, y, m, widths, nLayers, hiddenAct, task, leakySlope, eluAlpha, params, grad, scratch, lossKind, huberDelta, l1Penalty, l2Penalty);
  let evals = 1;
  const maxEval = (maxIter * 5) / 4;
  let nIter = 0;
  if (maxAbsN(grad, n) > tolGrad) {
    let head = 0;
    let cnt = 0;
    let hDiag: f64 = 1.0;
    let t: f64 = lr;
    let prevLoss = loss;
    while (nIter < maxIter) {
      nIter++;
      if (nIter == 1) {
        for (let i = 0; i < n; i++) f64Store(d, i, -f64Load(grad, i));
        cnt = 0;
        head = 0;
        hDiag = 1.0;
      } else {
        // y = g − g_prev, s = d·t
        let ys: f64 = 0;
        for (let i = 0; i < n; i++) {
          ys += (f64Load(grad, i) - f64Load(prevG, i)) * (f64Load(d, i) * t);
        }
        if (ys > 1e-10) {
          let slot: i32;
          if (cnt == H) {
            slot = head;
            head = (head + 1) % H;
          } else {
            slot = (head + cnt) % H;
            cnt++;
          }
          const Ys = Yb + usize(slot * n) * 8;
          const Ss = Sb + usize(slot * n) * 8;
          let yy: f64 = 0;
          for (let i = 0; i < n; i++) {
            const yi = f64Load(grad, i) - f64Load(prevG, i);
            f64Store(Ys, i, yi);
            f64Store(Ss, i, f64Load(d, i) * t);
            yy += yi * yi;
          }
          f64Store(ro, slot, 1.0 / ys);
          hDiag = ys / yy;
        }
        // two-loop recursion, q in `spare`, result in d
        for (let i = 0; i < n; i++) f64Store(spare, i, -f64Load(grad, i));
        for (let k = cnt - 1; k >= 0; k--) {
          const sl = (head + k) % H;
          const Ss = Sb + usize(sl * n) * 8;
          const Ys = Yb + usize(sl * n) * 8;
          const a = dotN(Ss, spare, n) * f64Load(ro, sl);
          f64Store(al, sl, a);
          for (let i = 0; i < n; i++) f64Store(spare, i, f64Load(spare, i) - a * f64Load(Ys, i));
        }
        for (let i = 0; i < n; i++) f64Store(d, i, f64Load(spare, i) * hDiag);
        for (let k = 0; k < cnt; k++) {
          const sl = (head + k) % H;
          const Ss = Sb + usize(sl * n) * 8;
          const Ys = Yb + usize(sl * n) * 8;
          const be = dotN(Ys, d, n) * f64Load(ro, sl);
          const c = f64Load(al, sl) - be;
          for (let i = 0; i < n; i++) f64Store(d, i, f64Load(d, i) + c * f64Load(Ss, i));
        }
      }
      for (let i = 0; i < n; i++) f64Store(prevG, i, f64Load(grad, i));
      prevLoss = loss;
      if (outHistory != 0) f64Store(outHistory, nIter - 1, loss);
      if (nIter == 1) {
        let l1n: f64 = 0;
        for (let i = 0; i < n; i++) l1n += abs(f64Load(grad, i));
        t = Math.min(1.0, 1.0 / l1n) * lr;
      } else {
        t = lr;
      }
      const gtd = dotN(grad, d, n);
      if (gtd > -tolChange) break;
      let lsEvals = 0;
      if (lineSearch == 0) {
        for (let i = 0; i < n; i++) f64Store(params, i, f64Load(params, i) + t * f64Load(d, i));
        if (nIter != maxIter) {
          loss = mlpLossGrad(X, y, m, widths, nLayers, hiddenAct, task, leakySlope, eluAlpha, params, grad, scratch, lossKind, huberDelta, l1Penalty, l2Penalty);
          lsEvals = 1;
        }
      } else {
        for (let i = 0; i < n; i++) f64Store(theta0, i, f64Load(params, i));
        for (let k = 0; k < 40; k++) {
          for (let i = 0; i < n; i++) f64Store(params, i, f64Load(theta0, i) + t * f64Load(d, i));
          loss = mlpLossGrad(X, y, m, widths, nLayers, hiddenAct, task, leakySlope, eluAlpha, params, grad, scratch, lossKind, huberDelta, l1Penalty, l2Penalty);
          lsEvals++;
          if (loss <= prevLoss + 1e-4 * t * gtd) break;
          t *= 0.5;
        }
      }
      evals += lsEvals;
      if (nIter == maxIter) break;
      if (evals >= maxEval) break;
      if (maxAbsN(grad, n) <= tolGrad) break;
      let dmax: f64 = 0;
      for (let i = 0; i < n; i++) {
        const v = abs(f64Load(d, i) * t);
        if (v > dmax) dmax = v;
      }
      if (dmax <= tolChange) break;
      if (abs(loss - prevLoss) < tolChange) break;
    }
  }
  const finalLoss = mlpLossGrad(X, y, m, widths, nLayers, hiddenAct, task, leakySlope, eluAlpha, params, grad, scratch, lossKind, huberDelta, l1Penalty, l2Penalty);
  f64Store(outFinalLoss, 0, finalLoss);
  i32Store(outNIter, 0, nIter);
  return OK;
}

/**
 * Train a single mini-batch (F-50 pause finishes the current batch).
 * indices: i32 row order; start/end half-open in that order.
 * Returns OK; writes adamT to outAdamT when non-zero.
 */
export function mlpTrainOneBatch(
  X: usize,
  y: usize,
  nIn: i32,
  widths: usize,
  nLayers: i32,
  hiddenAct: i32,
  task: i32,
  leakySlope: f64,
  eluAlpha: f64,
  opt: i32,
  lr: f64,
  beta1: f64,
  beta2: f64,
  eps: f64,
  weightDecay: f64,
  momentum: f64,
  dampening: f64,
  nesterov: i32,
  params: usize,
  grad: usize,
  mBuf: usize,
  vBuf: usize,
  indices: usize,
  start: i32,
  end: i32,
  dropoutP: f64,
  scratch: usize, // pre/post/out/probs/delta/mask (no indices)
  adamTIn: i32,
  outAdamT: usize,
  outBatchLoss: usize,
  lossKind: i32,
  huberDelta: f64,
  l1Penalty: f64,
  l2Penalty: f64,
  gradClip: i32,
  gradClipMax: f64,
  sBuf: usize,
  amsgrad: i32,
  rmsCentered: i32,
): i32 {
  if (end <= start) return ERR_SHAPE;
  if (opt < MLP_OPT_SGD || opt > MLP_OPT_ADAMAX) return ERR_DOMAIN;
  if (lossKind < MLP_LOSS_MSE || lossKind > MLP_LOSS_LOGCOSH) return ERR_DOMAIN;
  if (lossKind == MLP_LOSS_HUBER && !(huberDelta > 0)) return ERR_DOMAIN;
  if (l1Penalty < 0 || l2Penalty < 0) return ERR_DOMAIN;
  if (gradClip != 0 && !(gradClipMax > 0)) return ERR_DOMAIN;
  if (dropoutP < 0.0 || dropoutP >= 1.0) return ERR_DOMAIN;
  let maxW = i32Load(widths, nLayers);
  for (let L = 1; L <= nLayers; L++) {
    const w = i32Load(widths, L);
    if (w > maxW) maxW = w;
  }
  const nParams = mlpParamCount(widths, nLayers);
  const B = end - start;
  const nOut = i32Load(widths, nLayers);
  const yStride = task == MLP_TASK_REGRESSION ? nOut : 1;
  const pre = scratch;
  const post = pre + usize(nLayers * maxW) * 8;
  const outBuf = post + usize(nLayers * maxW) * 8;
  const probs = outBuf + usize(maxW) * 8;
  const delta = probs + usize(maxW) * 8;
  const mask = delta + usize(nLayers * maxW) * 8;

  for (let i = 0; i < nParams; i++) f64Store(grad, i, 0);
  let batchLoss: f64 = 0;
  gBatchW = 0;
  for (let s = start; s < end; s++) {
    const row = i32Load(indices, s);
    const xPtr = X + usize(row * nIn) * 8;
    const yPtr = y + usize(row * yStride) * 8;
    forwardSample(
      xPtr,
      nIn,
      widths,
      nLayers,
      params,
      hiddenAct,
      task,
      leakySlope,
      eluAlpha,
      maxW,
      pre,
      post,
      outBuf,
      dropoutP,
      1,
      mask,
    );
    batchLoss += backwardSample(
      xPtr,
      yPtr,
      widths,
      nLayers,
      params,
      hiddenAct,
      task,
      leakySlope,
      eluAlpha,
      maxW,
      pre,
      post,
      outBuf,
      probs,
      delta,
      grad,
      mask,
      lossKind,
      huberDelta,
    );
  }
  const invB = invBatch(task, B);
  for (let i = 0; i < nParams; i++) f64Store(grad, i, f64Load(grad, i) * invB);
  batchLoss *= invB;
  batchLoss += weightPenalties(
    params,
    grad,
    widths,
    nLayers,
    l1Penalty,
    l2Penalty,
    1,
  );
  if (gradClip != 0) clipGradNorm(grad, nParams, gradClipMax);
  const adamT = applyOptimizer(
    opt,
    params,
    grad,
    mBuf,
    vBuf,
    sBuf,
    nParams,
    lr,
    beta1,
    beta2,
    eps,
    weightDecay,
    momentum,
    dampening,
    nesterov,
    adamTIn,
    amsgrad,
    rmsCentered,
  );
  if (outAdamT != 0) i32Store(outAdamT, 0, adamT);
  if (outBatchLoss != 0) f64Store(outBatchLoss, 0, batchLoss);
  return OK;
}

/**
 * Predict: writes predictions.
 * regression: m*nOut values (row-major); binary: m labels; multiclass: m class indices
 * outProba: for binary m probs; multiclass m*nOut (0 to skip)
 * Trailing BN args (zeros = no BN): useBn, bnEps, bnRunning.
 */
export function mlpPredict(
  X: usize,
  m: i32,
  widths: usize,
  nLayers: i32,
  params: usize,
  hiddenAct: i32,
  task: i32,
  leakySlope: f64,
  eluAlpha: f64,
  threshold: f64,
  scratch: usize,
  outPred: usize,
  outProba: usize,
  useBn: i32,
  bnEps: f64,
  bnRunning: usize,
): i32 {
  if (m < 0 || nLayers < 1) return ERR_SHAPE;
  if (useBn != 0 && (!(bnEps > 0) || bnRunning == 0 || nLayers < 2))
    return ERR_DOMAIN;
  const nIn = i32Load(widths, 0);
  const nOut = i32Load(widths, nLayers);
  let maxW = nOut;
  for (let L = 1; L <= nLayers; L++) {
    const w = i32Load(widths, L);
    if (w > maxW) maxW = w;
  }
  const nWeightParams = mlpParamCount(widths, nLayers);
  const pre = scratch;
  const post = pre + usize(nLayers * maxW) * 8;
  const outBuf = post + usize(nLayers * maxW) * 8;
  const probs = outBuf + usize(maxW) * 8;

  for (let row = 0; row < m; row++) {
    const xPtr = X + usize(row * nIn) * 8;
    if (useBn != 0) {
      forwardSampleBnEval(
        xPtr,
        nIn,
        widths,
        nLayers,
        params,
        nWeightParams,
        hiddenAct,
        task,
        leakySlope,
        eluAlpha,
        maxW,
        pre,
        post,
        outBuf,
        bnEps,
        bnRunning,
      );
    } else {
      forwardSample(
        xPtr,
        nIn,
        widths,
        nLayers,
        params,
        hiddenAct,
        task,
        leakySlope,
        eluAlpha,
        maxW,
        pre,
        post,
        outBuf,
        0.0,
        0,
        0,
      );
    }
    if (task == MLP_TASK_REGRESSION) {
      for (let o = 0; o < nOut; o++) {
        f64Store(outPred, row * nOut + o, f64Load(outBuf, o));
      }
    } else if (task == MLP_TASK_BINARY) {
      const p = f64Load(outBuf, 0);
      if (outProba != 0) f64Store(outProba, row, p);
      f64Store(outPred, row, p >= threshold ? 1.0 : 0.0);
    } else {
      stableSoftmaxInPlace(outBuf, nOut, probs);
      let best = 0;
      let bestP = f64Load(probs, 0);
      if (outProba != 0) f64Store(outProba, row * nOut, bestP);
      for (let k = 1; k < nOut; k++) {
        const pk = f64Load(probs, k);
        if (outProba != 0) f64Store(outProba, row * nOut + k, pk);
        if (pk > bestP) {
          bestP = pk;
          best = k;
        }
      }
      f64Store(outPred, row, f64(best));
    }
  }
  return OK;
}

/** Inference forward with BatchNorm running stats (hidden Linear→BN→Act). */
function forwardSampleBnEval(
  x: usize,
  nIn: i32,
  widths: usize,
  nLayers: i32,
  params: usize,
  nWeightParams: i32,
  hiddenAct: i32,
  task: i32,
  leakySlope: f64,
  eluAlpha: f64,
  maxW: i32,
  pre: usize,
  post: usize,
  outBuf: usize,
  bnEps: f64,
  bnRunning: usize,
): void {
  let paramOff = 0;
  for (let L = 0; L < nLayers; L++) {
    const fanIn = i32Load(widths, L);
    const fanOut = i32Load(widths, L + 1);
    const wOff = paramOff;
    const bOff = paramOff + fanOut * fanIn;
    const isOut = L == nLayers - 1;
    for (let o = 0; o < fanOut; o++) {
      let s = f64Load(params, bOff + o);
      for (let i = 0; i < fanIn; i++) {
        const xi = L == 0 ? f64Load(x, i) : f64Load(post, (L - 1) * maxW + i);
        s += f64Load(params, wOff + o * fanIn + i) * xi;
      }
      f64Store(pre, L * maxW + o, s);
    }
    if (!isOut) {
      let bnOff = nWeightParams;
      let runOff = 0;
      for (let k = 0; k < L; k++) {
        const fo = i32Load(widths, k + 1);
        bnOff += 2 * fo;
        runOff += 2 * fo;
      }
      for (let o = 0; o < fanOut; o++) {
        const mean = f64Load(bnRunning, runOff + o);
        const invStd =
          1.0 / Math.sqrt(f64Load(bnRunning, runOff + fanOut + o) + bnEps);
        const g = f64Load(params, bnOff + o);
        const b = f64Load(params, bnOff + fanOut + o);
        const xh = (f64Load(pre, L * maxW + o) - mean) * invStd;
        const bnOut = xh * g + b;
        f64Store(
          post,
          L * maxW + o,
          actForward(layerAct(L, hiddenAct), bnOut, leakySlope, eluAlpha),
        );
      }
    } else {
      for (let o = 0; o < fanOut; o++) {
        let z = f64Load(pre, L * maxW + o);
        if (task == MLP_TASK_BINARY) {
          z = actForward(MLP_ACT_SIGMOID, z, leakySlope, eluAlpha);
        }
        f64Store(post, L * maxW + o, z);
      }
    }
    paramOff = bOff + fanOut;
  }
  const nOut = i32Load(widths, nLayers);
  for (let o = 0; o < nOut; o++) {
    f64Store(outBuf, o, f64Load(post, (nLayers - 1) * maxW + o));
  }
}

/**
 * Analytic gradient check helper: single linear layer, MSE, one sample.
 * Sets params[0]=w, params[1]=b; returns loss and fills grad[0], grad[1].
 * Expected: dL/dw = 2*(w*x+b - y)*x, dL/db = 2*(w*x+b - y)
 */
export function mlpLinearMseGradSample(
  x: f64,
  y: f64,
  w: f64,
  b: f64,
  outLoss: usize,
  outGw: usize,
  outGb: usize,
): i32 {
  const pred = w * x + b;
  const err = pred - y;
  f64Store(outLoss, 0, err * err);
  f64Store(outGw, 0, 2.0 * err * x);
  f64Store(outGb, 0, 2.0 * err);
  return OK;
}

/**
 * Regression loss + dL/dpred for MSE/MAE/Huber (PyTorch HuberLoss / L1Loss / MSELoss).
 */
export function mlpRegressionLossGrad(
  pred: f64,
  target: f64,
  lossKind: i32,
  huberDelta: f64,
  outLoss: usize,
  outDPred: usize,
): i32 {
  if (lossKind < MLP_LOSS_MSE || lossKind > MLP_LOSS_LOGCOSH) return ERR_DOMAIN;
  if (lossKind == MLP_LOSS_HUBER && !(huberDelta > 0)) return ERR_DOMAIN;
  f64Store(outLoss, 0, regLossGrad(pred, target, lossKind, huberDelta));
  f64Store(outDPred, 0, gRegGrad);
  return OK;
}

/** In-place global L2 grad clip (PyTorch clip_grad_norm_). */
export function mlpClipGradNorm(
  grad: usize,
  nParams: i32,
  maxNorm: f64,
): i32 {
  if (nParams < 1) return ERR_SHAPE;
  if (!(maxNorm > 0)) return ERR_DOMAIN;
  clipGradNorm(grad, nParams, maxNorm);
  return OK;
}

/**
 * Weight-only L1/L2 penalty value (and optional grad add).
 * widths is i32[nLayers+1]; addGrad≠0 writes into grad.
 */
export function mlpWeightPenalties(
  params: usize,
  grad: usize,
  widths: usize,
  nLayers: i32,
  l1: f64,
  l2: f64,
  addGrad: i32,
  outPen: usize,
): i32 {
  if (nLayers < 1 || l1 < 0 || l2 < 0) return ERR_DOMAIN;
  const pen = weightPenalties(params, grad, widths, nLayers, l1, l2, addGrad);
  f64Store(outPen, 0, pen);
  return OK;
}

/**
 * BatchNorm1d train forward+running update (PyTorch parity helper).
 * x/out/xhat: N*C row-major; gamma/beta/running*: length C.
 */
export function mlpBatchNormTrainForward(
  x: usize,
  N: i32,
  C: i32,
  gamma: usize,
  beta: usize,
  runningMean: usize,
  runningVar: usize,
  momentum: f64,
  eps: f64,
  out: usize,
  xhat: usize,
  meanOut: usize,
  invStdOut: usize,
): i32 {
  if (N < 2 || C < 1) return ERR_DOMAIN;
  if (!(eps > 0) || !(momentum >= 0) || momentum > 1) return ERR_DOMAIN;
  bnTrainForward(
    x,
    N,
    C,
    gamma,
    beta,
    runningMean,
    runningVar,
    momentum,
    eps,
    out,
    xhat,
    meanOut,
    invStdOut,
  );
  return OK;
}

/** BatchNorm1d eval forward (running stats). */
export function mlpBatchNormEvalForward(
  x: usize,
  N: i32,
  C: i32,
  gamma: usize,
  beta: usize,
  runningMean: usize,
  runningVar: usize,
  eps: f64,
  out: usize,
): i32 {
  if (N < 1 || C < 1 || !(eps > 0)) return ERR_DOMAIN;
  bnEvalForward(x, N, C, gamma, beta, runningMean, runningVar, eps, out);
  return OK;
}

/** BatchNorm1d train backward; accumulates into dgamma/dbeta. */
export function mlpBatchNormTrainBackward(
  dout: usize,
  xhat: usize,
  mean: usize,
  invStd: usize,
  gamma: usize,
  N: i32,
  C: i32,
  dx: usize,
  dgamma: usize,
  dbeta: usize,
): i32 {
  if (N < 2 || C < 1) return ERR_DOMAIN;
  bnTrainBackward(
    dout,
    xhat,
    mean,
    invStd,
    gamma,
    N,
    C,
    dx,
    dgamma,
    dbeta,
  );
  return OK;
}

/**
 * Scientific optimizer-step ABI (PyTorch 2.15.0 locks).
 * Applies one update in-place; writes new adamT to outAdamT when non-zero.
 */
export function mlpOptimizerStep(
  opt: i32,
  params: usize,
  grad: usize,
  mBuf: usize,
  vBuf: usize,
  nParams: i32,
  lr: f64,
  beta1: f64,
  beta2: f64,
  eps: f64,
  weightDecay: f64,
  momentum: f64,
  dampening: f64,
  nesterov: i32,
  adamTIn: i32,
  outAdamT: usize,
  sBuf: usize,
  amsgrad: i32,
  rmsCentered: i32,
): i32 {
  if (nParams < 1) return ERR_SHAPE;
  if (opt < MLP_OPT_SGD || opt > MLP_OPT_ADAMAX) return ERR_DOMAIN;
  const t = applyOptimizer(
    opt,
    params,
    grad,
    mBuf,
    vBuf,
    sBuf,
    nParams,
    lr,
    beta1,
    beta2,
    eps,
    weightDecay,
    momentum,
    dampening,
    nesterov,
    adamTIn,
    amsgrad,
    rmsCentered,
  );
  if (outAdamT != 0) i32Store(outAdamT, 0, t);
  return OK;
}
