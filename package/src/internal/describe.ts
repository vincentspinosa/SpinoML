/**
 * What the registries say about every setting (types, defaults, limits, choices, help), as plain
 * JSON under the package's names: an application builds its own forms from it.
 */
import type { ParamSpec } from "../../../src/core/params";

export interface ParameterInfo {
  /** The option's name. */
  name: string;
  label: string;
  /** What it does (null: the label says it all). */
  help: string | null;
  /** "number", "int", "bool", "enum", "string", "list", "seed", "column", "columns", … */
  type: string;
  /** The value used when the option is omitted. */
  default: unknown;
  /** The allowed values (null: not a choice). */
  choices: Array<string | number | boolean | null> | null;
  min: number | null;
  max: number | null;
  /** `min` and `max` themselves are refused. */
  exclusiveMin: boolean;
  exclusiveMax: boolean;
  /** `null` is allowed. */
  nullable: boolean;
  /** Lists: the type of their values. */
  items: "number" | "string" | null;
  /** It only applies when another option has one of these values. */
  dependsOn: { name: string; values: unknown[] } | null;
  /** One of the settings to show first. */
  basic: boolean;
}

/** JSON values: a 64-bit integer becomes a text of digits, an infinite limit null. */
const plain = (v: unknown): unknown => (v === undefined ? null : JSON.parse(JSON.stringify(v, (_k, x) => (typeof x === "bigint" ? x.toString() : x))));

export function parameterInfo(p: ParamSpec): ParameterInfo {
  return {
    name: p.name,
    label: p.label ?? p.name,
    help: p.doc || null,
    type: p.type,
    default: plain(p.default),
    choices: p.choices ? [...p.choices] : null,
    min: p.min ?? null,
    max: p.max ?? null,
    exclusiveMin: !!p.exclusiveMin,
    exclusiveMax: !!p.exclusiveMax,
    nullable: !!p.nullable,
    items: p.items ?? null,
    dependsOn: p.dependsOn ? { name: p.dependsOn.name, values: plain(p.dependsOn.values) as unknown[] } : null,
    basic: !!p.basic,
  };
}
