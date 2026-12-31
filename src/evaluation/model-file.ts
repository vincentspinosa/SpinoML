/**
 * The model file: the trained model with its
 * fitted preprocessing, every parameter, the protocol, seeds, versions and
 * the label mapping, so predictions on raw new data reproduce training.
 */
import { ENGINE_ID, VERSION } from "../engine/types";
import { neededInputs, type FittedPipeline } from "../pipeline/fitted";
import { chainFitted } from "../pipeline/lineage";
import { digestText, MODEL_FORMAT_VERSION, sha256Hex, type ModelDetails, type TrainedState, type SpinomlModelFile } from "../models/bundle";
import { getAlgorithm } from "../models/registry";
import "../models/specs";
import type { ExperimentResult } from "./protocol";

/** What describes a column, without what the training saw in it. */
function bare<C extends { name: string }>(c: C): C {
  const { deciles: _d, missing: _m, range: _r, ...rest } = c as C & { deciles?: unknown; missing?: unknown; range?: unknown };
  return rest as C;
}

/** The preparation as the file holds it: what the training saw in a column, only when the model reads this column. */
function preparationOf(fp: FittedPipeline, result: ExperimentResult): FittedPipeline {
  const kept = { ...fp, features: result.featureNames };
  const needed = neededInputs(kept, result.targetName ?? null);
  const own = <C extends { name: string }>(c: C): C => (needed.has(c.name) ? c : bare(c));
  return JSON.parse(JSON.stringify({ ...kept, inputSchema: fp.inputSchema.map(own), outputColumns: fp.outputColumns.map(own) })) as FittedPipeline;
}

export async function buildModelFile(
  result: ExperimentResult,
  options: {
    positiveClass?: string | null;
    threshold?: number | null;
    inputColumns?: ModelDetails["inputSchema"];
    /** The fitted preprocessing that made the training dataset. The script of the training comes after it. */
    fittedPipeline?: FittedPipeline | null;
    reading?: Record<string, unknown> | null;
    /** The training dataset was prepared in a way that the file cannot hold (why). */
    prepared?: string | null;
    preparedRun?: string | null;
  } = {},
): Promise<SpinomlModelFile> {
  const spec = getAlgorithm(result.algorithmId);
  // What prepared the dataset first, then the script of the training.
  const fp = result.final.fittedPipeline ? chainFitted(options.fittedPipeline ?? null, result.final.fittedPipeline) : (options.fittedPipeline ?? null);
  const algorithmState: TrainedState = { algorithmId: spec.id, algorithmVersion: spec.version, state: result.final.state };
  const details: ModelDetails = {
    spinomlVersion: VERSION,
    engineId: ENGINE_ID,
    createdAt: new Date().toISOString(),
    task: result.task,
    params: result.params,
    protocol: result.protocol as unknown as Record<string, unknown>,
    seed: result.protocol.seed,
    datasetFingerprint: result.datasetFingerprint,
    inputSchema: fp ? fp.inputSchema.map(bare) : (options.inputColumns ?? result.featureNames.map((n) => ({ name: n, type: "Float" }))).map(bare),
    fittedPipeline: fp ? (preparationOf(fp, result) as unknown as Record<string, unknown>) : null,
    labels: result.labels,
    labelType: result.labelType,
    positiveClass: options.positiveClass ?? (result.labels && result.labels.length === 2 ? result.labels[1]! : null),
    threshold: options.threshold ?? null,
    convergence: result.final.converged,
    nTrainRows: result.final.nTrainRows,
    metrics: { summary: result.summary, baselineSummary: result.baselineSummary },
    timings: result.timings,
    trainingProfile: result.final.trainingProfile ? (result.final.trainingProfile as unknown as Record<string, unknown>) : null,
    ...(options.reading ? { reading: options.reading } : {}),
    ...(options.prepared ? { prepared: options.prepared, ...(options.preparedRun ? { preparedRun: options.preparedRun } : {}) } : {}),
  };
  const file: SpinomlModelFile = {
    format: "spinoml-model",
    formatVersion: MODEL_FORMAT_VERSION,
    payloadDigest: "",
    algorithmState,
    featureNames: result.featureNames,
    targetName: result.targetName ?? "(none)",
    details,
  };
  file.payloadDigest = await sha256Hex(digestText(file));
  return file;
}
