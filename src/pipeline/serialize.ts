/**
 * Script (pipeline) JSON, schema 2.0.0, and conversion of legacy 1.0.0
 * pipelines (src/project/pipeline.ts) onto registry operations.
 */
import { serializeParams, type ParamValues } from "../core/params";
import type { SpinomlPipeline } from "../project/pipeline";
import { getOperation, hasOperation } from "./registry";
import { NO_COLUMNS, selectColumns, type ColumnSelector } from "./selector";
import { SCRIPT_SCHEMA_VERSION, type Pipeline, type PipelineStep } from "./spec";
import "./ops";

let counter = 0;
function newId(prefix: string): string {
  counter += 1;
  return `${prefix}${Date.now().toString(36)}${counter.toString(36)}`;
}

export function newScript(name: string, id = newId("script_")): Pipeline {
  return { kind: "spinoml-script", schemaVersion: SCRIPT_SCHEMA_VERSION, id, name, steps: [] };
}

export function makeStep(
  opId: string,
  columns: ColumnSelector | string[] = NO_COLUMNS,
  params: ParamValues = {},
  opts: Partial<Pick<PipelineStep, "fitOn" | "enabled" | "downloadAfter" | "note" | "id">> = {},
): PipelineStep {
  const op = getOperation(opId);
  return {
    id: opts.id ?? newId("step_"),
    opId,
    opVersion: op.version,
    columns: Array.isArray(columns) ? selectColumns(columns) : columns,
    params: serializeParams(params),
    fitOn: opts.fitOn ?? "train",
    enabled: opts.enabled ?? true,
    downloadAfter: opts.downloadAfter ?? false,
    ...(opts.note ? { note: opts.note } : {}),
  };
}

export function serializeScript(p: Pipeline): string {
  return `${JSON.stringify(p, (_k, v) => (typeof v === "bigint" ? v.toString() : v), 1)}\n`;
}

export class ScriptFormatError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ScriptFormatError";
  }
}

export function parseScript(text: string): Pipeline {
  const obj = JSON.parse(text) as Omit<Partial<Pipeline>, "kind"> & { kind?: string };
  if (obj.kind === "spinoml-pipeline") return convertLegacyPipeline(obj as unknown as SpinomlPipeline).script;
  if (obj.kind !== "spinoml-script") throw new ScriptFormatError('Not a SpinoML script (kind must be "spinoml-script").');
  if (String(obj.schemaVersion).split(".")[0] !== SCRIPT_SCHEMA_VERSION.split(".")[0]) {
    throw new ScriptFormatError(`Unsupported script schema ${obj.schemaVersion}.`);
  }
  for (const s of obj.steps ?? []) {
    if (!hasOperation(s.opId)) throw new ScriptFormatError(`Unknown operation "${s.opId}".`);
  }
  return obj as unknown as Pipeline;
}

/** Legacy 1.0.0 id → (registry op, params). */
const LEGACY: Record<string, { op: string; params: ParamValues }> = {
  impute_mean: { op: "impute_simple", params: { strategy: "mean" } },
  impute_median: { op: "impute_simple", params: { strategy: "median" } },
  impute_mode: { op: "impute_simple", params: { strategy: "most_frequent" } },
  impute_constant: { op: "impute_simple", params: { strategy: "constant" } },
  one_hot: { op: "one_hot", params: {} },
  label_encode: { op: "encode_ordinal", params: { order: "appearance" } },
  standard_scale: { op: "scale_standard", params: {} },
  minmax_scale: { op: "scale_minmax", params: {} },
  robust_scale: { op: "scale_robust", params: {} },
  variance_threshold: { op: "variance_threshold", params: {} },
  corr_filter: { op: "correlation_filter", params: {} },
  select_kbest: { op: "select_univariate", params: { mode: "k_best" } },
  boxcox: { op: "box_cox", params: {} },
  yeo_johnson: { op: "yeo_johnson", params: {} },
  quantile_transform: { op: "quantile_transform", params: {} },
  binning: { op: "binning", params: {} },
  outlier_z: { op: "outliers", params: { method: "z" } },
  outlier_mod_z: { op: "outliers", params: { method: "mod_z" } },
  outlier_iqr: { op: "outliers", params: { method: "iqr" } },
  outlier_percentile: { op: "outliers", params: { method: "percentile" } },
  text_length: { op: "text_length", params: {} },
  text_missing_flag: { op: "missing_indicator", params: {} },
  text_equals: { op: "text_match", params: { mode: "equals" } },
  text_in_list: { op: "text_match", params: { mode: "in_list" } },
  text_prefix: { op: "text_match", params: { mode: "prefix" } },
  text_suffix: { op: "text_match", params: { mode: "suffix" } },
  text_contains: { op: "text_match", params: { mode: "contains" } },
  text_trim: { op: "text_case", params: { mode: "trim" } },
  text_lower: { op: "text_case", params: { mode: "lower" } },
  text_upper: { op: "text_case", params: { mode: "upper" } },
  text_split_part: { op: "text_split_part", params: {} },
  expression: { op: "expression", params: {} },
};

/**
 * Convert a 1.0.0 pipeline. Legacy operations named their column in
 * params.column (name); it becomes an explicit selector by NAME — resolve
 * names to ids with `bindColumnNames` before running.
 */
export function convertLegacyPipeline(p: SpinomlPipeline): { script: Pipeline; notes: string[] } {
  const notes: string[] = [];
  const script = newScript(p.name ?? "Imported pipeline");
  for (const o of p.operations) {
    const m = LEGACY[o.id];
    if (!m) throw new ScriptFormatError(`Legacy operation "${o.id}" has no equivalent (P-33).`);
    const { column, columns, ...rest } = (o.params ?? {}) as Record<string, unknown>;
    const names = Array.isArray(columns) ? (columns as string[]) : typeof column === "string" ? [column] : [];
    const op = getOperation(m.op);
    const known = new Set(op.params.map((x) => x.name));
    const params: ParamValues = { ...m.params };
    for (const [k, v] of Object.entries(rest)) {
      if (known.has(k)) params[k] = v;
      else notes.push(`${o.id}: parameter "${k}" dropped (no equivalent).`);
    }
    script.steps.push(makeStep(m.op, { mode: "include", explicit: names.map((n) => `name:${n}`), rules: [] }, params));
  }
  return { script, notes };
}

/** Replace "name:<column>" explicit references by the ids of `columns`. */
export function bindColumnNames(script: Pipeline, columns: Array<{ id: string; name: string }>): Pipeline {
  const byName = new Map(columns.map((c) => [c.name, c.id]));
  return {
    ...script,
    steps: script.steps.map((s) => ({
      ...s,
      columns: {
        ...s.columns,
        explicit: s.columns.explicit.map((e) => (e.startsWith("name:") ? (byName.get(e.slice(5)) ?? e) : e)),
      },
    })),
  };
}
