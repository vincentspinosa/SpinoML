/** Scripts and their steps: made, written as JSON, read. */
import { serializeParams, type ParamValues } from "../core/params";
import { getOperation, hasOperation } from "./registry";
import { NO_COLUMNS, selectColumns, type ColumnSelector } from "./selector";
import { SCRIPT_FORMAT_VERSION, type Pipeline, type PipelineStep } from "./spec";
import "./ops";

let counter = 0;
function newId(prefix: string): string {
  counter += 1;
  return `${prefix}${Date.now().toString(36)}${counter.toString(36)}`;
}

export function newScript(name: string, id = newId("script_")): Pipeline {
  return { format: "spinoml-script", formatVersion: SCRIPT_FORMAT_VERSION, id, name, steps: [] };
}

export function makeStep(
  opId: string,
  columns: ColumnSelector | string[] = NO_COLUMNS,
  params: ParamValues = {},
  opts: Partial<Pick<PipelineStep, "fitOn" | "enabled" | "keepOutput" | "note" | "id">> = {},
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
    keepOutput: opts.keepOutput ?? false,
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
  const obj = JSON.parse(text) as Omit<Partial<Pipeline>, "format"> & { format?: string };
  if (obj.format !== "spinoml-script") throw new ScriptFormatError('Not a SpinoML script (its "format" must be "spinoml-script").');
  if (!obj.formatVersion) throw new ScriptFormatError('A part of the script is missing: its "formatVersion".');
  if (String(obj.formatVersion).split(".")[0] !== SCRIPT_FORMAT_VERSION.split(".")[0]) {
    throw new ScriptFormatError(`unsupported script version ${obj.formatVersion} (SpinoML reads ${SCRIPT_FORMAT_VERSION}).`);
  }
  for (const s of obj.steps ?? []) {
    if (!hasOperation(s.opId)) throw new ScriptFormatError(`Unknown operation "${s.opId}".`);
  }
  return obj as unknown as Pipeline;
}
