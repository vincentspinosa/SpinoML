/**
 * Pipeline JSON schema 1.0.0 (P-33 / F-26).
 * Reload refuses unknown operation ids and major-version mismatch.
 */

export const PIPELINE_SCHEMA_VERSION = "1.0.0" as const;

/** Closed set of operation ids accepted in MVP pipelines. */
export const PIPELINE_OPERATION_IDS = [
  "impute_mean",
  "impute_median",
  "impute_mode",
  "impute_constant",
  "one_hot",
  "label_encode",
  "standard_scale",
  "minmax_scale",
  "robust_scale",
  "variance_threshold",
  "corr_filter",
  "select_kbest",
  "boxcox",
  "yeo_johnson",
  "quantile_transform",
  "binning",
  "outlier_z",
  "outlier_mod_z",
  "outlier_iqr",
  "outlier_percentile",
  "iforest_preprocess",
  "text_length",
  "text_missing_flag",
  "text_equals",
  "text_in_list",
  "text_prefix",
  "text_suffix",
  "text_contains",
  "text_trim",
  "text_lower",
  "text_upper",
  "text_split_part",
  "expression",
] as const;

export type PipelineOperationId = (typeof PIPELINE_OPERATION_IDS)[number];

const OP_SET = new Set<string>(PIPELINE_OPERATION_IDS);

export interface PipelineOperation {
  id: string;
  params?: Record<string, unknown>;
}

export interface SpinomlPipeline {
  kind: "spinoml-pipeline";
  pipelineSchemaVersion: string;
  name?: string;
  operations: PipelineOperation[];
}

export class PipelineError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PipelineError";
  }
}

function major(version: string): number {
  const m = /^(\d+)/.exec(version);
  if (!m) throw new PipelineError(`Invalid pipeline schema version: ${version}`);
  return Number(m[1]);
}

export function buildPipeline(
  operations: PipelineOperation[],
  options: { name?: string } = {},
): SpinomlPipeline {
  for (const op of operations) {
    if (!OP_SET.has(op.id)) {
      throw new PipelineError(`Unknown pipeline operation id: ${op.id} (P-33)`);
    }
  }
  const pipe: SpinomlPipeline = {
    kind: "spinoml-pipeline",
    pipelineSchemaVersion: PIPELINE_SCHEMA_VERSION,
    operations: operations.map((o) => ({
      id: o.id,
      ...(o.params ? { params: o.params } : {}),
    })),
  };
  if (options.name !== undefined) pipe.name = options.name;
  return pipe;
}

export function parsePipeline(raw: unknown): SpinomlPipeline {
  if (!raw || typeof raw !== "object") {
    throw new PipelineError("Invalid pipeline JSON root");
  }
  const obj = raw as Record<string, unknown>;
  if (obj.kind !== "spinoml-pipeline") {
    throw new PipelineError('kind must be "spinoml-pipeline"');
  }
  if (typeof obj.pipelineSchemaVersion !== "string") {
    throw new PipelineError("missing pipelineSchemaVersion");
  }
  if (major(obj.pipelineSchemaVersion) !== major(PIPELINE_SCHEMA_VERSION)) {
    throw new PipelineError(
      `Unsupported pipelineSchemaVersion ${obj.pipelineSchemaVersion} ` +
        `(need major ${major(PIPELINE_SCHEMA_VERSION)}) (P-33)`,
    );
  }
  if (!Array.isArray(obj.operations)) {
    throw new PipelineError("operations must be an array");
  }
  const operations: PipelineOperation[] = [];
  for (const item of obj.operations) {
    if (!item || typeof item !== "object") {
      throw new PipelineError("invalid operation entry");
    }
    const op = item as Record<string, unknown>;
    if (typeof op.id !== "string") {
      throw new PipelineError("operation missing id");
    }
    if (!OP_SET.has(op.id)) {
      throw new PipelineError(`Unknown pipeline operation id: ${op.id} (P-33)`);
    }
    const entry: PipelineOperation = { id: op.id };
    if (op.params && typeof op.params === "object") {
      entry.params = op.params as Record<string, unknown>;
    }
    operations.push(entry);
  }
  const opts: { name?: string } = {};
  if (typeof obj.name === "string") opts.name = obj.name;
  return buildPipeline(operations, opts);
}

export function serializePipeline(pipeline: SpinomlPipeline): string {
  return `${JSON.stringify(pipeline, null, 2)}\n`;
}
