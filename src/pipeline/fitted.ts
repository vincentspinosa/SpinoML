/**
 * Fitted pipeline (engines plan 5.4): ordered fitted steps + input schema,
 * serializable, re-applied to new data with no re-fit (prediction on raw data,
 * embedded in model files). Columns are matched by NAME (new data gets new ids).
 */
import type { CanonicalDataset, StoredColumnType } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { resolveParams } from "../core/params";
import { defaultRoles, type Role, type RoleMap } from "../workspace/roles";
import { getOperation } from "./registry";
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
  inputSchema: Array<{ name: string; type: StoredColumnType; categories?: string[] }>;
  inputRoles: Record<string, Role>;
  outputColumns: Array<{ name: string; type: StoredColumnType }>;
  steps: FittedStep[];
}

export class FittedSchemaError extends Error {
  constructor(readonly problems: string[]) {
    super(`New data does not match the fitted pipeline: ${problems.join(" ")}`);
    this.name = "FittedSchemaError";
  }
}

const NUMERIC: ReadonlySet<StoredColumnType> = new Set(["Integer", "Float", "Boolean"]);
const TEXTUAL: ReadonlySet<StoredColumnType> = new Set(["Categorical", "Text"]);

function compatible(a: StoredColumnType, b: StoredColumnType): boolean {
  if (a === b) return true;
  if (NUMERIC.has(a) && NUMERIC.has(b)) return true;
  if (TEXTUAL.has(a) && TEXTUAL.has(b)) return true;
  return false;
}

/** Problems (errors) and notes (warnings) of new data vs the fitted input schema. */
export function checkInputSchema(fitted: FittedPipeline, ds: CanonicalDataset): { errors: string[]; warnings: string[] } {
  const errors: string[] = [];
  const warnings: string[] = [];
  const byName = new Map(ds.columns.map((c) => [c.meta.name, c]));
  const used = new Set(fitted.steps.flatMap((s) => s.columnNames));
  for (const c of fitted.inputSchema) {
    const role = fitted.inputRoles[c.name] ?? "feature";
    const got = byName.get(c.name);
    if (!got) {
      if (role === "target" || role === "exclude" || role === "id") continue;
      if (role === "feature" || used.has(c.name)) errors.push(`Column "${c.name}" is missing.`);
      continue;
    }
    if (!compatible(c.type, got.meta.storedType)) {
      errors.push(`Column "${c.name}" is ${got.meta.storedType}; the pipeline was fitted on ${c.type}.`);
    }
    if (c.categories && got.meta.categories) {
      const known = new Set(c.categories);
      const fresh = got.meta.categories.filter((v) => !known.has(v));
      if (fresh.length) warnings.push(`Column "${c.name}" has ${fresh.length} category(ies) unseen at fit time (${fresh.slice(0, 5).join(", ")}).`);
    }
  }
  return { errors, warnings };
}

/** Apply a fitted pipeline to new data (no learning). Training-only steps are skipped. */
export async function applyFitted(
  exports: EngineExports,
  fitted: FittedPipeline,
  input: CanonicalDataset,
  opts: { datasets?: ReadonlyMap<string, CanonicalDataset> } = {},
): Promise<{ dataset: CanonicalDataset; warnings: string[]; skipped: string[] }> {
  const check = checkInputSchema(fitted, input);
  if (check.errors.length) throw new FittedSchemaError(check.errors);
  const warnings = [...check.warnings];
  const skipped: string[] = [];
  let ds = input;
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
    const byName = new Map(ds.columns.map((c) => [c.meta.name, c]));
    const missing = s.columnNames.filter((n) => !byName.has(n));
    if (missing.length) {
      const allTarget = missing.every((n) => fitted.inputRoles[n] === "target");
      if (allTarget && missing.length === s.columnNames.length) {
        skipped.push(s.stepId);
        warnings.push(`Step "${op.label}" works on the target, absent from the new data: skipped.`);
        continue;
      }
      throw new FittedSchemaError([`Step "${op.label}" needs ${missing.map((n) => `"${n}"`).join(", ")}.`]);
    }
    const cols = s.columnNames.map((n) => byName.get(n)!);
    const params = resolveParams(op.params, s.params);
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
  return { dataset: ds, warnings, skipped };
}

export function serializeFitted(f: FittedPipeline): string {
  return `${JSON.stringify(f, (_k, v) => (typeof v === "bigint" ? v.toString() : v))}\n`;
}

export function parseFitted(text: string): FittedPipeline {
  const f = JSON.parse(text) as FittedPipeline;
  if (f.kind !== "spinoml-fitted-pipeline") throw new Error('Not a fitted pipeline (kind must be "spinoml-fitted-pipeline").');
  if (String(f.schemaVersion).split(".")[0] !== FITTED_SCHEMA_VERSION.split(".")[0]) {
    throw new Error(`Unsupported fitted pipeline schema ${f.schemaVersion}.`);
  }
  for (const s of f.steps) getOperation(s.opId);
  return f;
}
