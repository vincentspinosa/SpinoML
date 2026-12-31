/**
 * Shared parameter schema: operations, algorithms, metrics and charts declare their parameters with it. The
 * options of the package are checked with it, a search derives its spaces from it, the Documentation and the
 * reports read it.
 */

export type ParamType = "number" | "int" | "enum" | "bool" | "string" | "columns" | "column" | "list" | "seed" | "dataset" | "datasets";

export interface ParamSpec {
  name: string;
  type: ParamType;
  /** Default value (references the FACTORY_* constant it comes from). */
  default: unknown;
  label?: string;
  doc?: string;
  /** number / int bounds (inclusive unless exclusiveMin / exclusiveMax). */
  min?: number;
  max?: number;
  exclusiveMin?: boolean;
  exclusiveMax?: boolean;
  /** enum choices. */
  choices?: readonly (string | number | boolean | null)[];
  /** list: element type. */
  items?: "number" | "string";
  /** It only applies when another parameter has one of these values. */
  dependsOn?: { name: string; values: readonly unknown[] };
  /** true: one of the settings to show first. */
  basic?: boolean;
  /** null allowed (e.g. "no limit"). */
  nullable?: boolean;
  /** Changes only what the report shows (inference tables, interval level), not the fitted model: never searched. */
  reportOnly?: boolean;
}

export type ParamValues = Record<string, unknown>;

export class ParamError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ParamError";
  }
}

export function defaultsOf(specs: readonly ParamSpec[]): ParamValues {
  const out: ParamValues = {};
  for (const s of specs) out[s.name] = structuredClone(s.default);
  return out;
}

/** The parameter applies (its `dependsOn` condition holds on these effective values). */
export function isActive(spec: ParamSpec, values: ParamValues): boolean {
  if (!spec.dependsOn) return true;
  return spec.dependsOn.values.includes(values[spec.dependsOn.name]);
}

/** One message per invalid parameter (empty when valid). Unknown names are errors. */
export function validateParams(specs: readonly ParamSpec[], values: ParamValues): string[] {
  const errors: string[] = [];
  const byName = new Map(specs.map((s) => [s.name, s]));
  for (const k of Object.keys(values)) if (!byName.has(k)) errors.push(`Unknown parameter "${k}".`);
  // dependsOn is judged on the effective values (defaults filled in).
  const effective: ParamValues = { ...defaultsOf(specs) };
  for (const [k, v] of Object.entries(values)) if (v !== undefined) effective[k] = v;
  for (const s of specs) {
    if (!isActive(s, effective)) continue;
    const v = values[s.name];
    if (v === undefined) continue; // default applies
    if (v === null) {
      if (!s.nullable) errors.push(`"${s.name}" cannot be empty.`);
      continue;
    }
    switch (s.type) {
      case "number":
      case "int": {
        if (typeof v !== "number" || !Number.isFinite(v)) {
          errors.push(`"${s.name}" must be a number.`);
          break;
        }
        if (s.type === "int" && !Number.isInteger(v)) errors.push(`"${s.name}" must be an integer.`);
        if (s.min !== undefined && (s.exclusiveMin ? v <= s.min : v < s.min)) errors.push(`"${s.name}" must be ${s.exclusiveMin ? ">" : "≥"} ${s.min}.`);
        if (s.max !== undefined && (s.exclusiveMax ? v >= s.max : v > s.max)) errors.push(`"${s.name}" must be ${s.exclusiveMax ? "<" : "≤"} ${s.max}.`);
        break;
      }
      case "seed":
        if (typeof v !== "bigint" && !(typeof v === "number" && Number.isInteger(v) && v >= 0) && !(typeof v === "string" && /^\d+$/.test(v))) {
          errors.push(`"${s.name}" must be a non-negative integer seed.`);
        }
        break;
      case "enum":
        if (!(s.choices ?? []).includes(v as never)) errors.push(`"${s.name}" must be one of ${(s.choices ?? []).map(String).join(", ")}.`);
        break;
      case "bool":
        if (typeof v !== "boolean") errors.push(`"${s.name}" must be true or false.`);
        break;
      case "string":
      case "column":
      case "dataset":
        if (typeof v !== "string") errors.push(`"${s.name}" must be text.`);
        break;
      case "datasets":
      case "columns":
        if (!Array.isArray(v) || v.some((x) => typeof x !== "string")) errors.push(`"${s.name}" must be a list of columns.`);
        break;
      case "list":
        if (!Array.isArray(v) || v.some((x) => (s.items === "number" ? typeof x !== "number" || !Number.isFinite(x) : typeof x !== "string"))) {
          errors.push(`"${s.name}" must be a list of ${s.items ?? "string"}s.`);
        }
        break;
    }
  }
  return errors;
}

/** Defaults filled in, validated; throws ParamError listing every problem. */
export function resolveParams(specs: readonly ParamSpec[], values: ParamValues = {}): ParamValues {
  const errors = validateParams(specs, values);
  if (errors.length) throw new ParamError(errors.join(" "));
  const out = defaultsOf(specs);
  for (const [k, v] of Object.entries(values)) if (v !== undefined) out[k] = v;
  return out;
}

/** JSON-safe form (bigint seeds → decimal strings). */
export function serializeParams(values: ParamValues): Record<string, unknown> {
  return JSON.parse(JSON.stringify(values, (_k, v) => (typeof v === "bigint" ? v.toString() : v))) as Record<string, unknown>;
}

export function seedOf(v: unknown): bigint {
  if (typeof v === "bigint") return v;
  if (typeof v === "number") return BigInt(v);
  if (typeof v === "string") return BigInt(v);
  return 0n;
}
