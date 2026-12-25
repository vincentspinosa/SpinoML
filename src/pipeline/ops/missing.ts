/** Missing-value operations (Audit 01 MISS-*). */
import type { ColumnData } from "../../dataset/types";
import * as pre from "../../engine/preprocess-api";
import type { OperationSpec } from "../spec";
import { NUMERIC_TYPES, isNumericType } from "../schema";
import type { ColumnSchema } from "../schema";
import {
  derivedId,
  floatColumn,
  gather,
  newColumn,
  numericOf,
  py,
  pyList,
  rebuild,
  schemaInsertAfter,
  uniqueName,
} from "./util";

type Fill = { kind: "number"; value: number } | { kind: "string"; value: string } | { kind: "bool"; value: boolean };

function modeNumeric(values: number[], valid: boolean[]): number | null {
  const counts = new Map<number, number>();
  values.forEach((v, i) => {
    if (valid[i]) counts.set(v, (counts.get(v) ?? 0) + 1);
  });
  let best: number | null = null;
  let bc = -1;
  for (const [v, c] of counts) if (c > bc || (c === bc && v < best!)) {
    best = v;
    bc = c;
  }
  return best; // ties → smallest value (sklearn most_frequent)
}

function modeString(values: string[], valid: boolean[]): string | null {
  const counts = new Map<string, number>();
  values.forEach((v, i) => {
    if (valid[i]) counts.set(v, (counts.get(v) ?? 0) + 1);
  });
  let best: string | null = null;
  let bc = -1;
  for (const [v, c] of counts) if (c > bc || (c === bc && v < best!)) {
    best = v;
    bc = c;
  }
  return best;
}

function indicatorCol(c: ColumnData, taken: Set<string>): ColumnData {
  const name = uniqueName(`${c.meta.name}_missing`, taken);
  taken.add(name);
  return newColumn(derivedId(c.meta.id, "missing"), name, "Float", c.valid.map((v) => (v ? 0 : 1)), c.valid.map(() => true));
}

function indicatorSchema(c: ColumnSchema, taken: Set<string>): ColumnSchema {
  const name = uniqueName(`${c.name}_missing`, taken);
  taken.add(name);
  return { id: derivedId(c.id, "missing"), name, type: "Float", missingPct: 0 };
}

/** Integer columns stay Integer only for most_frequent / integer constants (type known before data). */
function keepsInteger(strategy: string, fillValue: string): boolean {
  return strategy === "most_frequent" || (strategy === "constant" && Number.isInteger(Number(fillValue)));
}

function fillColumn(c: ColumnData, fill: Fill, keepInt: boolean): ColumnData {
  const t = c.meta.storedType;
  if (isNumericType(t) && t !== "Boolean") {
    if (fill.kind !== "number") throw new Error(`Column "${c.meta.name}" is numeric; the fill value must be a number.`);
    const { values, valid } = numericOf(c);
    const out = values.map((v, i) => (valid[i] ? v : fill.value));
    return t === "Integer" && keepInt && Number.isInteger(fill.value)
      ? { meta: c.meta, values: (c.values as bigint[]).map((v, i) => (valid[i] ? v : BigInt(fill.value))), valid: c.valid.map(() => true) }
      : floatColumn(c.meta, out, c.valid.map(() => true));
  }
  if (t === "Boolean") {
    const b = fill.kind === "bool" ? fill.value : fill.kind === "number" ? fill.value !== 0 : fill.value === "true";
    return { meta: c.meta, values: (c.values as boolean[]).map((v, i) => (c.valid[i] ? v : b)), valid: c.valid.map(() => true) };
  }
  if (t === "Categorical" || t === "Text") {
    const s = fill.kind === "string" ? fill.value : String(fill.value);
    const values = (c.values as string[]).map((v, i) => (c.valid[i] ? v : s));
    const meta = t === "Categorical" && c.meta.categories && !c.meta.categories.includes(s) ? { ...c.meta, categories: [...c.meta.categories, s] } : c.meta;
    return { meta, values, valid: c.valid.map(() => true) };
  }
  throw new Error(`Cannot fill ${t} column "${c.meta.name}" with this strategy.`);
}

const imputeSimple: OperationSpec = {
  id: "impute_simple",
  version: 1,
  family: "missing",
  label: "Impute missing values",
  doc: {
    summary: "Replace missing values by a statistic learned on training rows, or by a constant.",
    formula: "mean / median (numeric), most frequent (ties → smallest), constant",
    reference: "sklearn.impute.SimpleImputer",
    notes: "An all-missing column cannot use a statistic: use constant or drop it.",
  },
  params: [
    { name: "strategy", type: "enum", default: "mean", choices: ["mean", "median", "most_frequent", "constant"], basic: true },
    { name: "fillValue", type: "string", default: "0", dependsOn: { name: "strategy", values: ["constant"] }, basic: true, doc: "Parsed as a number for numeric columns." },
    { name: "addIndicator", type: "bool", default: false, basic: true, doc: "Add a 0/1 <column>_missing column." },
  ],
  columns: { min: 1 },
  kind: "fitted",
  fit(_ds, cols, p, ctx) {
    return cols.map((c): Fill => {
      const strategy = p.strategy as string;
      const numeric = isNumericType(c.meta.storedType) && c.meta.storedType !== "Boolean";
      if (strategy === "constant") {
        const raw = p.fillValue as string;
        if (numeric) {
          const v = Number(raw);
          if (!Number.isFinite(v)) throw new Error(`Fill value "${raw}" is not a number (column "${c.meta.name}").`);
          return { kind: "number", value: v };
        }
        return { kind: "string", value: raw };
      }
      if ((strategy === "mean" || strategy === "median") && !numeric) {
        throw new Error(`"${strategy}" needs a numeric column; "${c.meta.name}" is ${c.meta.storedType}.`);
      }
      if (numeric) {
        const { values, valid } = numericOf(c);
        const v = gather(values, ctx.fitRows);
        const ok = gather(valid, ctx.fitRows);
        if (!ok.some(Boolean)) throw new Error(`Column "${c.meta.name}" has no training value: use constant or drop it.`);
        if (strategy === "most_frequent") return { kind: "number", value: modeNumeric(v, ok)! };
        return { kind: "number", value: pre.fitImputeStat(ctx.exports, v, ok, strategy as "mean" | "median") };
      }
      const s = (c.values as unknown[]).map((v) => String(v));
      const m = c.meta.storedType === "Boolean" ? modeString(gather(s, ctx.fitRows), gather(c.valid, ctx.fitRows)) : modeString(gather(s, ctx.fitRows), gather(c.valid, ctx.fitRows));
      if (m === null) throw new Error(`Column "${c.meta.name}" has no training value: use constant or drop it.`);
      return c.meta.storedType === "Boolean" ? { kind: "bool", value: m === "true" } : { kind: "string", value: m };
    });
  },
  async apply(ds, cols, p, state) {
    const fills = state as Fill[];
    const replace = new Map<string, ColumnData>();
    const insertAfter = new Map<string, ColumnData[]>();
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    cols.forEach((c, k) => {
      replace.set(c.meta.id, fillColumn(c, fills[k]!, keepsInteger(p.strategy as string, p.fillValue as string)));
      if (p.addIndicator) insertAfter.set(c.meta.id, [indicatorCol(c, taken)]);
    });
    return { dataset: await rebuild(ds, { replace, insertAfter }), diagnostics: { fill: Object.fromEntries(cols.map((c, k) => [c.meta.name, fills[k]!.value])) } };
  },
  schemaEffect(schema, cols, p) {
    const errors: string[] = [];
    const ids = new Set(cols.map((c) => c.id));
    for (const c of cols) {
      if ((p.strategy === "mean" || p.strategy === "median") && !(isNumericType(c.type) && c.type !== "Boolean")) {
        errors.push(`"${p.strategy}" needs numeric columns; "${c.name}" is ${c.type}.`);
      }
    }
    let next = {
      ...schema,
      columns: schema.columns.map((c) =>
        ids.has(c.id)
          ? {
              ...c,
              type:
                c.type === "Integer" && keepsInteger(p.strategy as string, p.fillValue as string)
                  ? c.type
                  : isNumericType(c.type) && c.type !== "Boolean"
                    ? ("Float" as const)
                    : c.type,
              missingPct: 0,
            }
          : c,
      ),
    };
    if (p.addIndicator) {
      const taken = new Set(schema.columns.map((c) => c.name));
      for (const c of cols) next = schemaInsertAfter(next, c.id, [indicatorSchema(c, taken)]);
    }
    return { schema: next, errors };
  },
  codegen: (cols, p) => [
    "from sklearn.impute import SimpleImputer",
    `_cols = ${pyList(cols)}`,
    `_imp = SimpleImputer(strategy=${py(p.strategy as string)}${p.strategy === "constant" ? `, fill_value=${py(p.fillValue as string)}` : ""}, add_indicator=${p.addIndicator ? "True" : "False"}).fit(df.loc[is_train, _cols])`,
    p.addIndicator
      ? "_out = _imp.transform(df[_cols]); df[_cols] = _out[:, :len(_cols)]  # indicator columns: _out[:, len(_cols):] (only for columns with missing training values)"
      : "df[_cols] = _imp.transform(df[_cols])",
  ],
};

const missingIndicator: OperationSpec = {
  id: "missing_indicator",
  version: 1,
  family: "missing",
  label: "Missing-value indicator",
  doc: { summary: "Add a 0/1 column marking where each selected column is missing.", reference: "sklearn.impute.MissingIndicator(features='all')" },
  params: [],
  columns: { min: 1 },
  kind: "stateless",
  async apply(ds, cols) {
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    const insertAfter = new Map<string, ColumnData[]>();
    for (const c of cols) insertAfter.set(c.meta.id, [indicatorCol(c, taken)]);
    return { dataset: await rebuild(ds, { insertAfter }) };
  },
  schemaEffect(schema, cols) {
    const taken = new Set(schema.columns.map((c) => c.name));
    let next = schema;
    for (const c of cols) next = schemaInsertAfter(next, c.id, [indicatorSchema(c, taken)]);
    return { schema: next };
  },
  codegen: (cols) => cols.map((c) => `df[${py(`${c}_missing`)}] = df[${py(c)}].isna().astype(float)`),
};

/** Group slices (row indices in order) by the values of an optional group column. */
function groupSlices(ds: { rowIds: string[]; columns: ColumnData[] }, groupBy: string | null | undefined): number[][] {
  const all = ds.rowIds.map((_, i) => i);
  if (!groupBy) return [all];
  const g = ds.columns.find((c) => c.meta.id === groupBy || c.meta.name === groupBy);
  if (!g) throw new Error(`Group column "${groupBy}" not found.`);
  const m = new Map<string, number[]>();
  for (const i of all) {
    const k = g.valid[i] ? `v${String(g.values[i])}` : "\u0000";
    const l = m.get(k) ?? [];
    l.push(i);
    m.set(k, l);
  }
  return [...m.values()];
}

function fillDirectional(c: ColumnData, slices: number[][], forward: boolean, limit: number | null): ColumnData {
  const values = [...c.values] as unknown[];
  const valid = [...c.valid];
  for (const sl of slices) {
    const order = forward ? sl : [...sl].reverse();
    let last: unknown = undefined;
    let run = 0;
    for (const i of order) {
      if (c.valid[i]) {
        last = c.values[i];
        run = 0;
      } else if (last !== undefined && (limit === null || run < limit)) {
        values[i] = last;
        valid[i] = true;
        run++;
      } else {
        run++;
      }
    }
  }
  return { meta: c.meta, values: values as ColumnData["values"], valid };
}

function directional(forward: boolean): OperationSpec {
  return {
    id: forward ? "fill_forward" : "fill_backward",
    version: 1,
    family: "missing",
    label: forward ? "Forward fill" : "Backward fill",
    doc: {
      summary: `Fill each missing value with the ${forward ? "previous" : "next"} observed value, in the current row order (sort first), optionally within groups.`,
      reference: `pandas.DataFrame.${forward ? "ffill" : "bfill"}(limit) / groupby().${forward ? "ffill" : "bfill"}`,
    },
    params: [
      { name: "limit", type: "int", default: null, nullable: true, min: 1, doc: "Max consecutive fills (empty = no limit)." },
      { name: "groupBy", type: "column", default: null, nullable: true, doc: "Fill within each group of this column." },
    ],
    columns: { min: 1 },
    kind: "stateless",
    async apply(ds, cols, p) {
      const slices = groupSlices(ds, p.groupBy as string | null);
      const replace = new Map(cols.map((c) => [c.meta.id, fillDirectional(c, slices, forward, (p.limit as number | null) ?? null)]));
      return { dataset: await rebuild(ds, { replace }) };
    },
    schemaEffect: (schema, cols) => {
      const ids = new Set(cols.map((c) => c.id));
      return { schema: { ...schema, columns: schema.columns.map((c) => { if (!ids.has(c.id)) return c; const { missingPct: _m, ...rest } = c; return rest; }) } };
    },
    codegen: (cols, p) => {
      const fn = forward ? "ffill" : "bfill";
      const lim = p.limit ? `limit=${p.limit}` : "";
      return [
        `_cols = ${pyList(cols)}`,
        p.groupBy ? `df[_cols] = df.groupby(${py(String(p.groupBy))})[_cols].${fn}(${lim})` : `df[_cols] = df[_cols].${fn}(${lim})`,
      ];
    },
  };
}

/** Interior gaps filled from the nearest present neighbour (ties: the earlier one) or the previous one. */
export function interiorFill(values: number[], valid: boolean[], x: number[] | undefined, method: "nearest" | "pad"): { values: number[]; valid: boolean[] } {
  const out = { values: [...values], valid: [...valid] };
  const pos = (i: number) => (x ? x[i]! : i);
  let prev = -1;
  for (let i = 0; i < values.length; i++) {
    if (!valid[i]) continue;
    if (prev >= 0 && i - prev > 1) {
      for (let k = prev + 1; k < i; k++) {
        const left = pos(k) - pos(prev) <= pos(i) - pos(k) || method === "pad";
        out.values[k] = values[left ? prev : i]!;
        out.valid[k] = true;
      }
    }
    prev = i;
  }
  return out;
}

const interpolate: OperationSpec = {
  id: "interpolate_linear",
  version: 1,
  family: "missing",
  label: "Interpolation",
  doc: {
    summary: "Fill interior gaps between neighbours: linearly (spaced by an order column, or by row position), with the nearest neighbour (the earlier one at equal distance), or with the previous value (pad). Ends stay missing.",
    reference: 'pandas.Series.interpolate(method="values" | "linear" | "nearest", limit_area="inside") / ffill(limit_area="inside")',
  },
  params: [
    { name: "method", type: "enum", default: "linear", choices: ["linear", "nearest", "pad"], basic: true },
    { name: "orderBy", type: "column", default: null, nullable: true, basic: true, doc: "Numeric or date column giving the spacing; rows must already be sorted by it." },
  ],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "stateless",
  async apply(ds, cols, p, _s, ctx) {
    let x: number[] | undefined;
    if (p.orderBy) {
      const o = ds.columns.find((c) => c.meta.id === p.orderBy || c.meta.name === p.orderBy);
      if (!o) throw new Error(`Order column "${String(p.orderBy)}" not found.`);
      if (o.meta.storedType === "Date") x = (o.values as string[]).map((v, i) => (o.valid[i] ? Date.parse(v) : NaN));
      else if (o.meta.storedType === "Datetime") x = (o.values as Array<{ epochMs: number }>).map((v, i) => (o.valid[i] ? v.epochMs : NaN));
      else {
        const n = numericOf(o);
        x = n.values.map((v, i) => (n.valid[i] ? v : NaN));
      }
      for (let i = 1; i < x.length; i++) if (x[i]! < x[i - 1]!) throw new Error(`Rows are not sorted by "${o.meta.name}": add a sort step first.`);
    }
    const replace = new Map<string, ColumnData>();
    for (const c of cols) {
      const { values, valid } = numericOf(c);
      const r = !p.method || p.method === "linear" ? pre.linearInterpolate(ctx.exports, values, valid, x) : interiorFill(values, valid, x, p.method as "nearest" | "pad");
      replace.set(c.meta.id, floatColumn(c.meta, r.values, r.valid));
    }
    return { dataset: await rebuild(ds, { replace }) };
  },
  schemaEffect: (schema, cols) => {
    const ids = new Set(cols.map((c) => c.id));
    return { schema: { ...schema, columns: schema.columns.map((c) => { if (!ids.has(c.id)) return c; const { missingPct: _m, ...rest } = c; return { ...rest, type: "Float" as const }; }) } };
  },
  codegen: (cols, p) => [
    `_cols = ${pyList(cols)}`,
    p.method === "pad"
      ? `df[_cols] = df[_cols].ffill(limit_area="inside")`
      : p.orderBy
        ? `df[_cols] = df.set_index(${py(String(p.orderBy))})[_cols].interpolate(method=${py(p.method === "nearest" ? "nearest" : "values")}, limit_area="inside").to_numpy()`
        : `df[_cols] = df[_cols].interpolate(method=${py(p.method === "nearest" ? "nearest" : "linear")}, limit_area="inside")`,
  ],
};

const dropRowsMissing: OperationSpec = {
  id: "drop_rows_missing",
  version: 1,
  family: "missing",
  label: "Drop rows with missing values",
  doc: {
    summary: "Remove rows whose selected columns are missing: any, all, or more than a threshold.",
    reference: "pandas.DataFrame.dropna(how, thresh, subset)",
    notes: "Replaces the former drop-empty-rows operation (how = all over every column).",
  },
  params: [
    { name: "how", type: "enum", default: "any", choices: ["any", "all", "threshold"], basic: true },
    { name: "maxMissing", type: "int", default: 1, min: 0, dependsOn: { name: "how", values: ["threshold"] }, doc: "Drop rows with MORE missing cells than this among the selected columns." },
  ],
  columns: { min: 1 },
  kind: "stateless",
  trainingOnly: true,
  async apply(ds, cols, p) {
    const keep: number[] = [];
    for (let i = 0; i < ds.rowIds.length; i++) {
      const miss = cols.reduce((n, c) => n + (c.valid[i] ? 0 : 1), 0);
      const drop = p.how === "any" ? miss > 0 : p.how === "all" ? miss === cols.length : miss > (p.maxMissing as number);
      if (!drop) keep.push(i);
    }
    return { dataset: await rebuild(ds, { rows: keep }), diagnostics: { removed: ds.rowIds.length - keep.length } };
  },
  schemaEffect: (schema, cols, p) => {
    if (p.how !== "any") return { schema };
    const ids = new Set(cols.map((c) => c.id));
    return { schema: { ...schema, columns: schema.columns.map((c) => (ids.has(c.id) ? { ...c, missingPct: 0 } : c)) } };
  },
  codegen: (cols, p) => [
    p.how === "threshold"
      ? `df = df.dropna(subset=${pyList(cols)}, thresh=${cols.length - (p.maxMissing as number)})`
      : `df = df.dropna(subset=${pyList(cols)}, how=${py(p.how as string)})`,
    "is_train = is_train.loc[df.index]",
  ],
};

export const missingOps: OperationSpec[] = [imputeSimple, missingIndicator, directional(true), directional(false), interpolate, dropRowsMissing];
