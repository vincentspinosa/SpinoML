/**
 * Column selector: include or exclude, explicit columns
 * plus rules. Columns with role target, id or exclude are never selected by
 * rules or by exclude mode — only when listed explicitly in include mode.
 */
import type { StoredColumnType } from "../dataset/types";
import type { Role, RoleMap } from "../dataset/roles";
import type { ColumnSchema, DatasetSchema } from "./schema";
import { CATEGORICAL_TYPES, NUMERIC_TYPES, TEMPORAL_TYPES, TEXT_TYPES } from "./schema";

export type TypeGroup = StoredColumnType | "numeric" | "categorical" | "text" | "temporal";

export type SelectorRule =
  | { by: "type"; types: TypeGroup[] }
  | { by: "role"; roles: Role[] }
  | {
      by: "name";
      match: "equals" | "prefix" | "suffix" | "contains" | "regex";
      value: string;
      caseSensitive?: boolean;
    }
  | { by: "missingPct" | "cardinality"; op: "<" | "<=" | ">" | ">=" | "=="; value: number };

export interface ColumnSelector {
  mode: "include" | "exclude";
  /** Column ids. */
  explicit: string[];
  rules: SelectorRule[];
  /** How rules combine: a column matches if ANY (default) or ALL rules match. */
  combine?: "any" | "all";
}

export interface ResolvedSelection {
  columns: ColumnSchema[];
  /** Columns a rule matched but the role protection kept out. */
  protectedByRole: string[];
  /** Explicit ids that are not in the schema. */
  unknownExplicit: string[];
  /** Stat rules that could not be evaluated (schema without statistics). */
  unresolvedRules: string[];
}

export const PROTECTED_ROLES: ReadonlySet<Role> = new Set(["target", "id", "exclude"]);
/** A rule ("every number") leaves these out too, unless it names the role: scaled weights would no longer be weights. */
const ROW_ROLES: ReadonlySet<Role> = new Set(["weight", "group", "time", "stratify"]);

export function selectColumns(ids: string[]): ColumnSelector {
  return { mode: "include", explicit: [...ids], rules: [] };
}

/** Nothing was chosen: no name, no rule. */
export const isEmptySelector = (s: ColumnSelector): boolean => s.mode === "include" && !s.explicit.length && !s.rules.length;

export const NO_COLUMNS: ColumnSelector = { mode: "include", explicit: [], rules: [] };

function typeMatches(t: StoredColumnType, g: TypeGroup): boolean {
  switch (g) {
    case "numeric":
      return NUMERIC_TYPES.includes(t);
    case "categorical":
      return CATEGORICAL_TYPES.includes(t);
    case "text":
      return TEXT_TYPES.includes(t);
    case "temporal":
      return TEMPORAL_TYPES.includes(t);
    default:
      return t === g;
  }
}

function ruleMatches(
  rule: SelectorRule,
  c: ColumnSchema,
  roles: RoleMap,
  unresolved: Set<string>,
): boolean {
  switch (rule.by) {
    case "type":
      return rule.types.some((g) => typeMatches(c.type, g));
    case "role":
      return rule.roles.includes(roles[c.id] ?? "feature");
    case "name": {
      const cs = rule.caseSensitive ?? false;
      const name = cs ? c.name : c.name.toLowerCase();
      const v = cs ? rule.value : rule.value.toLowerCase();
      switch (rule.match) {
        case "equals":
          return name === v;
        case "prefix":
          return name.startsWith(v);
        case "suffix":
          return name.endsWith(v);
        case "contains":
          return name.includes(v);
        case "regex":
          return new RegExp(rule.value, cs ? "" : "i").test(c.name);
      }
      return false;
    }
    case "missingPct":
    case "cardinality": {
      const x = rule.by === "missingPct" ? c.missingPct : c.cardinality;
      if (x === undefined) {
        unresolved.add(`${rule.by} ${rule.op} ${rule.value}`);
        return false;
      }
      switch (rule.op) {
        case "<":
          return x < rule.value;
        case "<=":
          return x <= rule.value;
        case ">":
          return x > rule.value;
        case ">=":
          return x >= rule.value;
        case "==":
          return x === rule.value;
      }
    }
  }
}

/** `asListed`: the columns given by name come in the order they were given (then those found by the rules, in table order). */
export function resolveSelector(sel: ColumnSelector, schema: DatasetSchema, roles: RoleMap, asListed = false): ResolvedSelection {
  const byId = new Map(schema.columns.map((c) => [c.id, c]));
  const unknownExplicit = sel.explicit.filter((id) => !byId.has(id));
  const explicit = new Set(sel.explicit.filter((id) => byId.has(id)));
  const unresolved = new Set<string>();
  const protectedByRole: string[] = [];
  const matchesRules = (c: ColumnSchema): boolean => {
    if (sel.rules.length === 0) return false;
    const hits = sel.rules.map((r) => ruleMatches(r, c, roles, unresolved));
    return (sel.combine ?? "any") === "all" ? hits.every(Boolean) : hits.some(Boolean);
  };
  const out: ColumnSchema[] = [];
  for (const c of schema.columns) {
    const role = roles[c.id] ?? "feature";
    const isProtected = PROTECTED_ROLES.has(role) || (ROW_ROLES.has(role) && !sel.rules.some((r) => r.by === "role" && r.roles.includes(role)));
    let chosen: boolean;
    if (sel.mode === "include") {
      if (explicit.has(c.id)) chosen = true;
      else chosen = matchesRules(c);
      if (chosen && isProtected && !explicit.has(c.id)) {
        protectedByRole.push(c.id);
        chosen = false;
      }
    } else {
      chosen = !(explicit.has(c.id) || matchesRules(c));
      if (chosen && isProtected) {
        protectedByRole.push(c.id);
        chosen = false;
      }
    }
    if (chosen) out.push(c);
  }
  if (asListed && sel.mode === "include") {
    const at = (c: ColumnSchema) => (explicit.has(c.id) ? sel.explicit.indexOf(c.id) : Infinity);
    out.sort((a, b) => (at(a) === at(b) ? 0 : at(a) - at(b)));
  }
  return { columns: out, protectedByRole, unknownExplicit, unresolvedRules: [...unresolved] };
}
