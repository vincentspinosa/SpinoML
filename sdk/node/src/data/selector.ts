/**
 * Column selector input (SDK Implementation §18.6): a list of column names (or 0-based indexes,
 * when a dataset is known), or `{ mode: "include" | "exclude", explicit, rules, combine }` as the
 * engine's ColumnSelector (rule keys in snake_case: `case_sensitive`). Scripts keep the NAMES and
 * are bound to a dataset's column ids when they run (`rebindColumns`), as No-Code binds a script
 * file opened on another dataset.
 */
import type { ColumnSelector, SelectorRule } from "../../../../src/pipeline/selector";
import { NO_COLUMNS } from "../../../../src/pipeline/selector";
import { OptionError } from "../internal/errors";

export type ColumnRef = string | number;
export type ColumnSelectorInput =
  | ReadonlyArray<ColumnRef>
  | { mode?: "include" | "exclude"; explicit?: ReadonlyArray<ColumnRef>; rules?: ReadonlyArray<Record<string, unknown>>; combine?: "any" | "all" };

/** A column reference → its name (indexes need the dataset's column names). */
export function columnName(ref: unknown, names: readonly string[] | null, where: string): string {
  if (typeof ref === "string" && ref) return ref;
  if (typeof ref === "number") {
    if (!names) throw new OptionError(`${where}: column ${ref} is an index; a script without a dataset names its columns (give the name).`, { column: ref });
    if (!Number.isInteger(ref) || ref < 0 || ref >= names.length) throw new OptionError(`${where}: column index ${ref} is outside the dataset (0 to ${names.length - 1}).`, { column: ref });
    return names[ref]!;
  }
  throw new OptionError(`${where}: a column is a name or a 0-based index (got ${JSON.stringify(ref)}).`, { column: String(ref) });
}

const RULE_KEYS: Record<string, readonly string[]> = {
  type: ["by", "types"],
  role: ["by", "roles"],
  name: ["by", "match", "value", "case_sensitive"],
  missingPct: ["by", "op", "value"],
  cardinality: ["by", "op", "value"],
};

function rule(r: Record<string, unknown>, where: string): SelectorRule {
  if (!r || typeof r !== "object" || typeof r.by !== "string" || !RULE_KEYS[r.by]) throw new OptionError(`${where}: a rule has "by": "type", "role", "name", "missingPct" or "cardinality".`, { rule: r });
  const bad = Object.keys(r).filter((k) => !RULE_KEYS[r.by as string]!.includes(k));
  if (bad.length) throw new OptionError(`${where}: unknown key${bad.length > 1 ? "s" : ""} ${bad.map((k) => `"${k}"`).join(", ")} in a "${r.by}" rule (keys: ${RULE_KEYS[r.by]!.join(", ")}).`, { rule: r });
  const { case_sensitive, ...rest } = r;
  return { ...rest, ...(case_sensitive !== undefined ? { caseSensitive: case_sensitive } : {}) } as unknown as SelectorRule;
}

/** The engine selector, with column NAMES in `explicit`. */
export function selectorOf(input: unknown, names: readonly string[] | null, where: string): ColumnSelector {
  if (input === undefined || input === null) return { ...NO_COLUMNS, explicit: [], rules: [] };
  if (Array.isArray(input)) return { mode: "include", explicit: input.map((c) => columnName(c, names, where)), rules: [] };
  if (typeof input !== "object") throw new OptionError(`${where}: "columns" is a list of columns or { mode, explicit, rules }.`, {});
  const o = input as Record<string, unknown>;
  const bad = Object.keys(o).filter((k) => !["mode", "explicit", "rules", "combine"].includes(k));
  if (bad.length) throw new OptionError(`${where}: unknown key${bad.length > 1 ? "s" : ""} ${bad.map((k) => `"${k}"`).join(", ")} in "columns" (keys: mode, explicit, rules, combine).`, {});
  const mode = o.mode ?? "include";
  if (mode !== "include" && mode !== "exclude") throw new OptionError(`${where}: "columns.mode" is "include" or "exclude".`, {});
  if (o.combine !== undefined && o.combine !== "any" && o.combine !== "all") throw new OptionError(`${where}: "columns.combine" is "any" or "all".`, {});
  if (o.explicit !== undefined && !Array.isArray(o.explicit)) throw new OptionError(`${where}: "columns.explicit" is a list of columns.`, {});
  if (o.rules !== undefined && !Array.isArray(o.rules)) throw new OptionError(`${where}: "columns.rules" is a list of rules.`, {});
  return {
    mode,
    explicit: ((o.explicit as unknown[]) ?? []).map((c) => columnName(c, names, where)),
    rules: ((o.rules as Array<Record<string, unknown>>) ?? []).map((r) => rule(r, where)),
    ...(o.combine ? { combine: o.combine as "any" | "all" } : {}),
  };
}

/** A selector for display: rule keys back in snake_case. */
export function selectorView(sel: ColumnSelector, nameOf: (id: string) => string): Record<string, unknown> {
  return {
    mode: sel.mode,
    explicit: sel.explicit.map(nameOf),
    rules: sel.rules.map((r) => {
      const { caseSensitive, ...rest } = r as SelectorRule & { caseSensitive?: boolean };
      return { ...rest, ...(caseSensitive !== undefined ? { case_sensitive: caseSensitive } : {}) };
    }),
    ...(sel.combine ? { combine: sel.combine } : {}),
  };
}
