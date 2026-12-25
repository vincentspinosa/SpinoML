/**
 * Model file v2 (engines plan 6.4, P-G1 / M-G3): the trained model with its
 * fitted preprocessing, every parameter, the protocol, seeds, versions and
 * the label mapping, so predictions on raw new data reproduce training.
 */
import type { CanonicalDataset } from "../dataset/types";
import { APP_VERSION, ENGINE_ID } from "../engine/types";
import type { EngineExports } from "../engine/types";
import { applyFitted, type FittedPipeline } from "../pipeline/fitted";
import { digestText, MODEL_FORMAT_VERSION_2, sha256Hex, type ModelDetailsV2, type RegistryBundleState, type SpinomlModelFile } from "../models/bundle";
import { algorithmForStateKind, getAlgorithm, isClassificationTask, type ResolvedTask } from "../models/registry";
import "../models/specs";
import { buildX } from "../training/matrix";
import { predictFromBundle } from "../training/session";
import type { ExperimentResult } from "./protocol";


export async function buildModelFileV2(
  result: ExperimentResult,
  options: {
    positiveClass?: string | null;
    threshold?: number | null;
    inputColumns?: Array<{ name: string; type: string; categories?: string[] }>;
    /** The fitted preprocessing that made the training dataset (Preprocessing runs), when the training did not run one itself. */
    fittedPipeline?: FittedPipeline | null;
  } = {},
): Promise<SpinomlModelFile> {
  const spec = getAlgorithm(result.algorithmId);
  const fp = result.final.fittedPipeline ?? options.fittedPipeline ?? null;
  const algorithmState: RegistryBundleState = { kind: "registry", algorithmId: spec.id, algorithmVersion: spec.version, state: result.final.state };
  const details: ModelDetailsV2 = {
    appVersion: APP_VERSION,
    engineId: ENGINE_ID,
    createdAt: new Date().toISOString(),
    task: result.task,
    params: result.params,
    protocol: result.protocol as unknown as Record<string, unknown>,
    seed: result.protocol.seed,
    datasetFingerprint: result.datasetFingerprint,
    inputSchema: fp ? fp.inputSchema.map((c) => ({ name: c.name, type: c.type, ...(c.categories ? { categories: c.categories } : {}) })) : (options.inputColumns ?? result.featureNames.map((n) => ({ name: n, type: "Float" }))),
    fittedPipeline: fp ? (JSON.parse(JSON.stringify(fp)) as Record<string, unknown>) : null,
    labels: result.labels,
    labelType: result.labelType,
    positiveClass: options.positiveClass ?? (result.labels && result.labels.length === 2 ? result.labels[1]! : null),
    threshold: options.threshold ?? null,
    convergence: result.final.converged,
    nTrainRows: result.final.nTrainRows,
    metrics: { summary: result.summary, baselineSummary: result.baselineSummary },
    timings: result.timings,
    trainingProfile: result.final.trainingProfile ? (result.final.trainingProfile as unknown as Record<string, unknown>) : null,
  };
  const file: SpinomlModelFile = {
    kind: "spinoml-model",
    modelFormatVersion: MODEL_FORMAT_VERSION_2,
    manifest: {
      modelFormatVersion: MODEL_FORMAT_VERSION_2,
      algorithmId: spec.id,
      algorithmVersion: String(spec.version),
      implementationVersion: APP_VERSION,
      engineId: ENGINE_ID,
      seed: result.protocol.seed,
      schema: {
        featureNames: result.featureNames,
        featureTypes: result.featureNames.map(() => "Float"),
        ...(result.targetName ? { targetName: result.targetName } : {}),
        ...(result.labels ? { classLabels: result.labels } : {}),
      },
      status: "fitted",
    },
    payloadDigest: "",
    algorithmState,
    featureNames: result.featureNames,
    targetName: result.targetName ?? "(none)",
    details,
  };
  file.payloadDigest = await sha256Hex(digestText(file));
  file.manifest.payloadDigest = file.payloadDigest;
  return file;
}

export interface ModelPrediction {
  /** Original labels (classification) or values. */
  predictions: Array<number | string | boolean>;
  /** n × classes, columns in `classLabels` order. */
  proba?: number[];
  classLabels?: string[];
  scores?: number[];
  components?: number[];
  rowIds: string[];
  warnings: string[];
  /** v1 files carry no preprocessing: the columns must already be model-ready. */
  embeddedPreprocessing: boolean;
}

function castLabel(l: string, t: ModelDetailsV2["labelType"]): number | string | boolean {
  return t === "number" ? Number(l) : t === "boolean" ? l === "true" : l;
}

/** Predict on raw new data: v2 replays the fitted preprocessing; v1 needs model-ready columns. */
export async function predictWithModelFile(ex: EngineExports, file: SpinomlModelFile, data: CanonicalDataset): Promise<ModelPrediction> {
  const rows = data.rowIds.map((_, i) => i);
  if (file.modelFormatVersion !== MODEL_FORMAT_VERSION_2 || file.algorithmState.kind !== "registry") {
    const { X } = buildX(data, file.featureNames, rows);
    return { predictions: predictFromBundle(ex, file, X), rowIds: [...data.rowIds], warnings: ["This model file (v1) has no embedded preprocessing: columns were used as given."], embeddedPreprocessing: false };
  }
  const d = file.details!;
  const st = file.algorithmState;
  const spec = algorithmForStateKind(String(st.state.kind ?? "")) ?? getAlgorithm(st.algorithmId);
  if (!spec.supports.predictsNewData) throw new Error(`${spec.label} has no prediction for new rows.`);
  const warnings: string[] = [];
  let ds = data;
  if (d.fittedPipeline) {
    const r = await applyFitted(ex, d.fittedPipeline as unknown as FittedPipeline, data);
    ds = r.dataset;
    warnings.push(...r.warnings);
  }
  const { X } = buildX(ds, file.featureNames, ds.rowIds.map((_, i) => i));
  const o = spec.predict(ex, st.state as never, X);
  const task = d.task as ResolvedTask;
  const out: ModelPrediction = { predictions: o.predictions, rowIds: [...ds.rowIds], warnings, embeddedPreprocessing: !!d.fittedPipeline };
  if (isClassificationTask(task) && d.labels) {
    const local = (st.state.classIds as number[] | undefined) ?? d.labels.map((_, i) => i);
    const labelOf = (id: number) => castLabel(d.labels![local[Math.trunc(id)] ?? -1] ?? "?", d.labelType);
    out.predictions = o.predictions.map(labelOf);
    if (o.proba && o.width) {
      const cls = o.classes ?? Array.from({ length: o.width }, (_, j) => j);
      out.proba = o.proba;
      out.classLabels = cls.map((c) => d.labels![local[c]!]!);
    }
  }
  // Without classes (Gaussian mixture): the probability of each component, in component order.
  else if (o.proba) out.proba = o.proba;
  if (o.scores) out.scores = o.scores;
  if (o.components) out.components = o.components;
  return out;
}
