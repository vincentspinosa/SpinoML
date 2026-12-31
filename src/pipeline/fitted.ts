/**
 * Fitted pipeline: ordered fitted steps + input schema,
 * serializable, re-applied to new data with no re-fit (prediction on raw data,
 * embedded in model files). Columns are matched by NAME (new data gets new ids).
 */
import type { CanonicalDataset, ColumnData, StoredColumnType } from "../dataset/types";
import { alike, columnAs, conform, meaningOf, type TrainedColumn } from "./conform";
import { isNumericType } from "./schema";
import { emptyColumnLike } from "../preprocessing/ops/helpers";
import type { EngineExports } from "../engine/types";
import { resolveParams } from "../core/params";
import { defaultRoles, type Role, type RoleMap } from "../dataset/roles";
import { getOperation, hasOperation } from "./registry";
import { rebuild } from "./ops/util";
import type { OpContext } from "./spec";

export const FITTED_SCHEMA_VERSION = "1.0.0" as const;

export interface FittedStep {
  stepId: string;
  opId: string;
  opVersion: number;
  params: Record<string, unknown>;
  /** Input column names resolved at fit time. */
  columnNames: string[];
  state: unknown;
  trainingOnly: boolean;
}

export interface FittedPipeline {
  kind: "spinoml-fitted-pipeline";
  schemaVersion: typeof FITTED_SCHEMA_VERSION;
  sourceFingerprint: string;
  /** A step learned on data without a holdout: not for evaluation. */
  explorationFit: boolean;
  inputSchema: TrainedColumn[];
  inputRoles: Record<string, Role>;
  /** `range`: the smallest and the largest value, for the columns of numbers that were there before the steps. */
  outputColumns: Array<{ name: string; type: StoredColumnType; range?: [number, number] }>;
  /** In a model file: the columns that the model reads after the steps (absent: every output column). */
  features?: string[];
  steps: FittedStep[];
}

export class FittedSchemaError extends Error {
  constructor(readonly problems: string[]) {
    super(`New data does not match the fitted pipeline: ${problems.join(" ")}`);
    this.name = "FittedSchemaError";
  }
}

/** The columns that a step's settings name: alone (groupBy: "shop", keys: […]) or in a formula ("[price] * 2"). */
export function namedIn(params: unknown, out = new Set<string>()): Set<string> {
  if (typeof params === "string") {
    out.add(params);
    for (const m of params.matchAll(/\[([^\]]+)\]/g)) out.add(m[1]!).add(m[1]!.trim());
  } else if (params && typeof params === "object") for (const v of Object.values(params)) namedIn(v, out);
  return out;
}

/** The columns that the steps read when they run on new rows (the steps for training rows only don't run). */
export function readOnNewRows(fitted: FittedPipeline): Set<string> {
  const steps = fitted.steps.filter((s) => !s.trainingOnly && !(hasOperation(s.opId) && getOperation(s.opId).notOnNewData) && s.opId !== "drop_columns");
  return new Set(steps.flatMap((s) => [...s.columnNames, ...namedIn(s.params)]));
}

/** The input columns that a prediction reads: those of the steps, and those that stay for the model. New data may come without the others. */
export function neededInputs(fitted: FittedPipeline, target: string | null = null): Set<string> {
  const read = readOnNewRows(fitted);
  const kept = new Set(fitted.features ?? fitted.outputColumns.map((c) => c.name).filter((n) => (fitted.inputRoles[n] ?? "feature") === "feature"));
  return new Set(fitted.inputSchema.map((c) => c.name).filter((n) => n !== target && fitted.inputRoles[n] !== "target" && (read.has(n) || kept.has(n))));
}

/** Problems (errors) and notes (warnings) of new data vs the fitted input schema. */
export function checkInputSchema(fitted: FittedPipeline, ds: CanonicalDataset): { errors: string[]; warnings: string[] } {
  const errors: string[] = [];
  const warnings: string[] = [];
  const byName = new Map(ds.columns.map((c) => [c.meta.name, c]));
  // A column that neither the steps nor the model read can be anything, or absent.
  const needed = neededInputs(fitted);
  const isTarget = (n: string) => fitted.inputRoles[n] === "target";
  const read = readOnNewRows(fitted);
  for (const c of fitted.inputSchema) {
    const got = byName.get(c.name);
    if (!got) {
      if (needed.has(c.name)) errors.push(`Column "${c.name}" is missing.`);
      continue;
    }
    if (!needed.has(c.name) && !read.has(c.name)) continue;
    const type = got.meta.storedType;
    // A column without a value has no type of its own.
    if (c.type === "Boolean" && isNumericType(type) && !columnAs(got, "Boolean")) errors.push(`Column "${c.name}" was true or false in the training data, and holds other numbers here.`);
    else if (!alike(c.type, type) && got.valid.some(Boolean)) errors.push(`Column "${c.name}" is ${type}; the pipeline was fitted on ${c.type}.`);
    if (c.categories && got.meta.categories) {
      const known = new Set(c.categories);
      const fresh = got.meta.categories.filter((v) => !known.has(v));
      if (fresh.length) warnings.push(`Column "${c.name}" has ${fresh.length} category(ies) unseen at fit time (${fresh.slice(0, 5).join(", ")}).`);
    }
  }
  const meaning = meaningOf(fitted.inputSchema, ds, (n) => needed.has(n) || isTarget(n));
  errors.push(...meaning.errors);
  warnings.push(...meaning.warnings);
  return { errors, warnings };
}

/** Steps whose result for a row depends on the rows around it. */
export const READS_NEIGHBOURS: ReadonlySet<string> = new Set(["fill_forward", "interpolate_linear", "lag", "diff", "rolling"]);

/** Apply a fitted pipeline to new data (no learning). Training-only steps are skipped. */
export async function applyFitted(
  exports: EngineExports,
  fitted: FittedPipeline,
  input: CanonicalDataset,
  opts: { datasets?: ReadonlyMap<string, CanonicalDataset>; /** Evaluation rows: the steps that choose rows (filter_rows) apply to them too. */ everyStep?: boolean } = {},
): Promise<{ dataset: CanonicalDataset; warnings: string[]; skipped: string[] }> {
  const check = checkInputSchema(fitted, input);
  if (check.errors.length) throw new FittedSchemaError(check.errors);
  const warnings = [...check.warnings];
  const skipped: string[] = [];
  const standIn = await withTarget(fitted, await conform(input, fitted.inputSchema));
  const absent = new Set(standIn.columns.map((c) => c.meta.name));
  let ds = standIn.dataset;
  const rolesFor = (d: CanonicalDataset): RoleMap => {
    const base = defaultRoles(d);
    const out: Record<string, Role> = {};
    for (const c of d.columns) out[c.meta.id] = fitted.inputRoles[c.meta.name] ?? base[c.meta.id]!;
    return out;
  };
  for (const s of fitted.steps) {
    const op = getOperation(s.opId);
    if (op.version !== s.opVersion) throw new Error(`Fitted step ${s.stepId} uses "${s.opId}" v${s.opVersion}; this build has v${op.version}.`);
    if (s.trainingOnly) {
      skipped.push(s.stepId);
      warnings.push(`Step "${op.label}" changes training rows only; skipped on new data.`);
      continue;
    }
    if (op.notOnNewData && !opts.everyStep) {
      skipped.push(s.stepId);
      warnings.push(`Step "${op.label}" is skipped on new data: every row gets its prediction.`);
      continue;
    }
    if (s.columnNames.length && s.columnNames.every((n) => absent.has(n) || (fitted.inputRoles[n] === "target" && !input.columns.some((c) => c.meta.name === n)))) {
      skipped.push(s.stepId);
      warnings.push(`Step "${op.label}" works on the target, absent from the new data: skipped.`);
      continue;
    }
    if (READS_NEIGHBOURS.has(s.opId)) warnings.push(`Step "${op.label}" reads the rows before or after each row: give the new rows in order, together with those just before them.`);
    const byName = new Map(ds.columns.map((c) => [c.meta.name, c]));
    const missing = s.columnNames.filter((n) => !byName.has(n));
    const dropping = s.opId === "drop_columns";
    if (dropping && missing.length === s.columnNames.length) continue;
    if (missing.length && !dropping) {
      throw new FittedSchemaError([`Step "${op.label}" needs ${missing.map((n) => `"${n}"`).join(", ")}.`]);
    }
    const cols = s.columnNames.filter((n) => byName.has(n)).map((n) => byName.get(n)!);
    const params = resolveParams(op.params, s.params);
    // The columns that the settings name, by the ids they have here: a name can look like the id of another column.
    const idOf = (v: unknown) => (typeof v === "string" ? (byName.get(v)?.meta.id ?? v) : v);
    for (const p of op.params) {
      if (p.type === "column") params[p.name] = idOf(params[p.name]) as (typeof params)[string];
      else if (p.type === "columns" && Array.isArray(params[p.name])) params[p.name] = (params[p.name] as unknown[]).map(idOf) as (typeof params)[string];
    }
    const roles = rolesFor(ds);
    const ctx: OpContext = {
      exports,
      roles,
      seed: 0n,
      fitRows: ds.rowIds.map((_, i) => i),
      hasSplit: false,
      partitions: null,
      datasets: opts.datasets ?? new Map(),
    };
    const res = await op.apply(ds, cols, params, s.state, ctx);
    ds = res.dataset;
    warnings.push(...(res.warnings ?? []));
  }
  return { dataset: absent.size ? await rebuild(ds, { remove: new Set(standIn.columns.map((c) => c.meta.id)) }) : ds, warnings, skipped };
}

/**
 * New rows come without the answer. When a step was fitted on the target together with other columns ("keep_columns"
 * must name it, "every numeric column" includes it), an empty column takes its place while the steps run.
 */
async function withTarget(fitted: FittedPipeline, input: CanonicalDataset): Promise<{ dataset: CanonicalDataset; columns: ColumnData[] }> {
  const has = new Set(input.columns.map((c) => c.meta.name));
  const columns = fitted.inputSchema
    .filter((c) => fitted.inputRoles[c.name] === "target" && !has.has(c.name) && fitted.steps.some((s) => !s.trainingOnly && s.columnNames.length > 1 && s.columnNames.includes(c.name)))
    .map((c, i): ColumnData => {
      const n = input.rowIds.length;
      const known = c.categories?.[0];
      const meta = { id: `absent_target_${i}`, name: c.name, storedType: c.type, identifierLike: false, ...(c.categories ? { categories: [...c.categories] } : {}) };
      // A class that the steps know: a missing one could be refused by an encoder.
      return known === undefined ? emptyColumnLike(meta, n) : ({ meta, values: Array<string>(n).fill(known), valid: Array<boolean>(n).fill(true) } as ColumnData);
    });
  return { dataset: columns.length ? await rebuild(input, { insertAfter: new Map([["", columns]]) }) : input, columns };
}
