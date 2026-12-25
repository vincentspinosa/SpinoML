/** Model files (Proving scientific accuracy §3.8): save → load → predict is bitwise identical for every algorithm; the exported file alone lets NumPy / PyTorch recompute the predictions; a training checkpoint resumed through its file gives the uninterrupted fit. */
import "../../../../src/models/register-implemented";
import { fitMlp, type MlpFitOptions } from "../../../../src/engine/mlp-api";
import { parseCheckpoint, serializeCheckpoint, type MlpChunkState } from "../../../../src/engine/mlp-checkpoint";
import type { EngineExports } from "../../../../src/engine/types";
import { buildModelFileV2, predictWithModelFile } from "../../../../src/evaluation/model-file";
import { runExperiment } from "../../../../src/evaluation/protocol";
import { parseModelFile, serializeModelFile } from "../../../../src/models/bundle";
import { getAlgorithm, listAlgorithms } from "../../../../src/models/registry";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { loadCorpus } from "../../corpus";
import { classIds } from "../../predictions/metrics/supervised.shared";
import { experimentData } from "./experiment.shared";

const FAST: Record<string, Record<string, unknown>> = { mlp: { epochs: 30 } };
function corpusFor(id: string, i: number): [string, "numeric" | "classes" | "none"] {
  const fam = getAlgorithm(id).family;
  if (fam === "regression") return [["diabetes", "reg_medium"][i % 2]!, "numeric"];
  if (fam === "classification") return [["breast_cancer", "wine", "bin_medium", "iris"][i % 4]!, "classes"];
  return ["iris", "none"];
}
/** Fit through the experiment protocol, write the .spinoml text, read it back. */
async function roundTrip(ex: EngineExports, id: string, corpus: string, target: "numeric" | "classes" | "none", params: Record<string, unknown> = {}) {
  const d = await experimentData(corpus, target);
  const res = await runExperiment(ex, { dataset: d.dataset, roles: d.roles }, { algorithmId: id, params: { ...(FAST[id] ?? {}), ...params }, protocol: target === "none" ? { kind: "none" } : { kind: "holdout", test: 0.25, seed: 1 } });
  const text = serializeModelFile(await buildModelFileV2(res));
  const back = await parseModelFile(text);
  return { d, res, text, back };
}
const flat = (o: { predictions: unknown[]; proba?: number[]; scores?: number[]; components?: number[] }, cls: (p: unknown) => number) => [...o.predictions.map(cls), ...(o.proba ?? []), ...(o.scores ?? []), ...(o.components ?? [])];

function saveLoad(id: string, i: number, extreme = false): AnnexCase {
  const [corpus, target] = corpusFor(id, i);
  let expected: number[] = [];
  return {
    name: `${id} on ${corpus}${extreme ? ", rows with ±1e300 and 0 features" : ""}`, corpus, tol: 0,
    get input() { return { expected }; },
    spino: async (ex) => {
      const { d, res, back } = await roundTrip(ex, id, corpus, target);
      const rows = extreme ? d.X.slice(0, 3).map((r, k) => r.map((v) => (k === 0 ? 1e300 : k === 1 ? -1e300 : 0))) : d.X;
      const spec = getAlgorithm(id);
      const mem = spec.predict(ex, res.final.state as never, rows.flat());
      const local = (res.final.state.classIds as number[] | undefined) ?? null;
      // Unsupervised probabilities (mixture responsibilities) are part of a model file's predictions too.
      expected = flat(mem, (p) => (res.labels ? (local ? local[p as number]! : (p as number)) : (p as number)));
      const ds = extreme ? (await experimentData(corpus, target)).dataset : d.dataset;
      if (extreme) ds.columns.filter((c) => c.meta.id !== "y").forEach((c, j) => { for (let k = 0; k < 3; k++) (c.values as number[])[k] = rows[k]![j]!; });
      const out = await predictWithModelFile(ex, back, ds);
      const labels = back.details!.labels;
      const got = flat({ ...out, predictions: out.predictions.slice(0, rows.length) }, (p) => (labels ? labels.indexOf(String(p)) : (p as number)));
      return extreme ? got.slice(0, expected.length) : got;
    },
  } as AnnexCase;
}

const IND: Array<[string, string, "numeric" | "classes" | "none", Record<string, unknown>?]> = [
  ["linear_regression", "diabetes", "numeric"],
  ["ridge", "reg_medium", "numeric", { alpha: 3 }],
  ["lasso", "diabetes", "numeric", { alpha: 0.1 }],
  ["elastic_net", "reg_medium", "numeric", { alpha: 0.05 }],
  ["logistic_regression", "breast_cancer", "classes", { maxIter: 5000 }],
  ["logistic_regression", "wine", "classes", { maxIter: 5000 }],
  ["decision_tree_regressor", "diabetes", "numeric", { maxDepth: 6 }],
  ["decision_tree_classifier", "wine", "classes"],
  ["random_forest_regressor", "reg_medium", "numeric", { nEstimators: 20 }],
  ["random_forest_classifier", "iris", "classes", { nEstimators: 20 }],
  ["mlp", "diabetes", "numeric", { epochs: 20, hiddenLayers: [8, 4] }],
  ["mlp", "breast_cancer", "classes", { epochs: 20, hiddenActivation: "tanh" }],
  ["mlp", "wine", "classes", { epochs: 20 }],
  ["kmeans", "iris", "none", { nClusters: 3 }],
  ["pca", "wine", "none"],
];
function independent(id: string, corpus: string, target: "numeric" | "classes" | "none", params: Record<string, unknown> = {}, rowsOverride?: number[][]): AnnexCase {
  let file = "", X: number[][] = [];
  return {
    name: `${id} on ${corpus}${Object.keys(params).length ? ` (${JSON.stringify(params)})` : ""}${rowsOverride ? ", new rows far outside the data" : ""}`, corpus, tol: 1e-12,
    get input() { return { file, X }; },
    spino: async (ex) => {
      const { d, text, back } = await roundTrip(ex, id, corpus, target, params);
      file = text;
      X = rowsOverride ?? d.X;
      const ds = d.dataset;
      if (rowsOverride) ds.columns.filter((c) => c.meta.id !== "y").forEach((c, j) => { for (let k = 0; k < X.length; k++) (c.values as number[])[k] = X[k]![j]!; });
      const out = await predictWithModelFile(ex, back, ds);
      const n = X.length;
      if (out.components) return out.components.slice(0, n * (out.components.length / ds.rowIds.length));
      if (out.proba) return out.proba.slice(0, n * (out.proba.length / ds.rowIds.length));
      return (out.predictions as number[]).slice(0, n);
    },
  } as AnnexCase;
}

const xy = (corpus: string, clf: boolean) => { const t = loadCorpus(corpus); return { X: t.matrix(), y: clf ? classIds(corpus).y : t.numeric(t.entry.target!).map((v) => v!) }; };
const CK: Array<[string, string, "regression" | "binary" | "multiclass", MlpFitOptions]> = [
  ["adam, shuffle, dropout, plateau", "diabetes", "regression", { hiddenLayers: [8, 4], optimizer: "adam", epochs: 24, batchSize: 32, dropout: 0.2, lrSchedule: "plateau", schedulePlateauPatience: 2, seed: 7n }],
  ["sgd + Nesterov momentum, batch norm", "reg_medium", "regression", { hiddenLayers: [6], optimizer: "sgd", momentum: 0.9, nesterov: true, learningRate: 0.001, epochs: 24, batchSize: 16, batchNorm: true, seed: 3n }],
  ["early stopping", "reg_medium", "regression", { hiddenLayers: [6], epochs: 40, batchSize: 16, earlyStopping: true, patience: 3, validationFraction: 0.2, seed: 4n }],
  ["nadam, one-cycle, binary", "breast_cancer", "binary", { hiddenLayers: [5], optimizer: "nadam", epochs: 24, batchSize: 32, lrSchedule: "one_cycle", seed: 11n, nClasses: 2 }],
  ["adamw + amsgrad, cosine restarts, multiclass", "wine", "multiclass", { hiddenLayers: [6], optimizer: "adamw", amsgrad: true, epochs: 24, batchSize: 16, lrSchedule: "cosine_restarts", scheduleStep: 5, seed: 5n, nClasses: 3 }],
  ["rmsprop centered, step schedule", "diabetes", "regression", { hiddenLayers: [6], optimizer: "rmsprop", rmsCentered: true, learningRate: 0.001, epochs: 24, batchSize: 32, lrSchedule: "step", scheduleStep: 5, seed: 6n }],
  ["adagrad, gradient clipping, L1/L2 penalties", "reg_medium", "regression", { hiddenLayers: [5], optimizer: "adagrad", gradClip: true, gradClipMaxNorm: 0.5, l1Penalty: 1e-4, l2Penalty: 1e-3, epochs: 24, batchSize: 16, seed: 8n }],
  ["radam, warm-up, label smoothing, multiclass", "iris", "multiclass", { hiddenLayers: [5], optimizer: "radam", warmupEpochs: 4, labelSmoothing: 0.1, epochs: 24, batchSize: 16, seed: 9n, nClasses: 3 }],
  ["adamax, focal loss, batch norm + dropout, binary", "bin_medium", "binary", { hiddenLayers: [6, 3], optimizer: "adamax", classificationLoss: "focal", batchNorm: true, dropout: 0.1, epochs: 24, batchSize: 32, seed: 10n, nClasses: 2 }],
  ["selu with alpha dropout, Huber loss, no shuffle", "diabetes", "regression", { hiddenLayers: [6], hiddenActivation: "selu", dropout: 0.1, loss: "huber", shuffle: false, epochs: 24, batchSize: 64, seed: 12n }],
];
function checkpoint(name: string, corpus: string, task: "regression" | "binary" | "multiclass", opts: MlpFitOptions, at: "middle" | "first" | "last" = "middle"): AnnexCase {
  let expected: number[] = [];
  return {
    name: `${name} on ${corpus}, paused at the ${at} chunk`, corpus, tol: 0,
    get input() { return { expected }; },
    spino: (ex) => {
      const { X, y } = xy(corpus, task !== "regression");
      const Xf = X.flat();
      const states: MlpChunkState[] = [];
      const whole = fitMlp(ex, Xf, y, X[0]!.length, task, { ...opts, onChunkState: (s) => states.push(s) });
      expected = [...whole.params, ...whole.history, whole.finalLoss, ...(whole.bnRunning ?? []), whole.earlyStoppedEpoch ?? -1];
      const mid = states[at === "first" ? 0 : at === "last" ? states.length - 1 : Math.floor(states.length / 2)]!;
      const cp = parseCheckpoint(serializeCheckpoint({ format: "spinoml-training-checkpoint", version: 1, finished: [], partial: { index: 0, state: mid } }));
      const r = fitMlp(ex, Xf, y, X[0]!.length, task, { ...opts, resumeFrom: cp.partial!.state });
      return [...r.params, ...r.history, r.finalLoss, ...(r.bnRunning ?? []), r.earlyStoppedEpoch ?? -1];
    },
  };
}

const ALL = () => listAlgorithms().filter((s) => s.supports.predictsNewData).map((s) => s.id);

annexSuite({
  url: import.meta.url,
  component: "model-file",
  script: "annex/model_file.py",
  items: {
    save_load: {
      cases: () => ALL().map((id, i) => saveLoad(id, i)),
      edge: () => [saveLoad("random_forest_regressor", 0, true), saveLoad("logistic_regression", 1, true), saveLoad("mlp", 0, true)],
    },
    independent_read: {
      cases: () => IND.map(([id, c, t, p]) => independent(id, c, t, p)),
      edge: () => [independent("decision_tree_regressor", "reg_medium", "numeric", {}, [[1e6, -1e6], [-1e6, 1e6]].map((r) => Array.from({ length: loadCorpus("reg_medium").matrix()[0]!.length }, (_, j) => r[j % 2]!)))],
    },
    checkpoint: {
      cases: () => CK.map(([n, c, t, o]) => checkpoint(n, c, t, o)),
      edge: () => [checkpoint(CK[0]![0], CK[0]![1], CK[0]![2], CK[0]![3], "first"), checkpoint(CK[2]![0], CK[2]![1], CK[2]![2], CK[2]![3], "last")],
    },
  },
});
