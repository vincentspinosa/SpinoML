/**
 * Operations added to close the pandas gaps (Plan MVP Improvement M5.1, items 2–29): replace values,
 * rows by position, top / bottom N, reorder columns, flag duplicates, more text operations
 * (pad, substring, count, split into columns, normalize), multi-label one-hot, date truncation /
 * shift / formatting, nearest-key join, fill from another dataset, explode to rows. Each one states
 * the pandas call it matches; the accuracy suites compare them with pandas.
 */
import type { CanonicalDataset, ColumnData, DatetimeValue, StoredColumnType } from "../../dataset/types";
import type { OperationSpec, OpContext } from "../spec";
import { TEMPORAL_TYPES, type ColumnSchema, type DatasetSchema } from "../schema";
import { createDataset } from "../../dataset/canonical";
import { derivedId, newColumn, numericOf, py, pyList, rebuild, schemaInsertAfter, stringsOf, uniqueName } from "./util";

const TEXTUAL = ["Categorical", "Text"] as const;
const DAY_MS = 86_400_000;

function findColumn(ds: CanonicalDataset, name: unknown, what = "Column"): ColumnData {
  const c = ds.columns.find((x) => x.meta.id === name || x.meta.name === name);
  if (!c) throw new Error(`${what} "${String(name)}" not found.`);
  return c;
}

function otherDataset(ctx: OpContext, id: unknown): CanonicalDataset {
  const d = ctx.datasets.get(String(id));
  if (!d) throw new Error(`Dataset "${String(id)}" is not in the workspace (or not provided to this run).`);
  return d;
}

const isNumeric = (t: StoredColumnType) => t === "Float" || t === "Integer" || t === "Boolean";

/** Rows of `ds` with new row ids for the repeats (r…#2, r…#3). */
async function withRows(ds: CanonicalDataset, rows: number[], replace?: Map<string, ColumnData>): Promise<CanonicalDataset> {
  const seen = new Map<string, number>();
  const ids = rows.map((r) => {
    const id = ds.rowIds[r]!;
    const c = (seen.get(id) ?? 0) + 1;
    seen.set(id, c);
    return c === 1 ? id : `${id}#${c}`;
  });
  const columns = ds.columns.map((c) => replace?.get(c.meta.id) ?? { meta: c.meta, values: rows.map((r) => c.values[r]!) as ColumnData["values"], valid: rows.map((r) => c.valid[r]!) });
  return createDataset({ id: ds.id, columns, rowCount: rows.length, rowIds: ids, parentFingerprint: ds.fingerprint, version: ds.version + 1, ...(ds.rowProvenance ? { rowProvenance: rows.map((r) => ds.rowProvenance![r]!) } : {}) });
}

// ── values and rows ──────────────────────────────────────────────────────────

/** A typed replacement value for a column, or null (missing). */
function typedValue(col: ColumnData, raw: string | null): { value: unknown; valid: boolean } {
  if (raw === null) return { value: null, valid: false };
  const t = col.meta.storedType;
  if (t === "Float" || t === "Integer") {
    const n = Number(raw.trim());
    if (raw.trim() === "" || !Number.isFinite(n)) throw new Error(`“${raw}” is not a number (column “${col.meta.name}”).`);
    return { value: n, valid: true };
  }
  if (t === "Boolean") {
    const k = raw.trim().toLowerCase();
    if (k === "true" || k === "1") return { value: true, valid: true };
    if (k === "false" || k === "0") return { value: false, valid: true };
    throw new Error(`“${raw}” is not true or false (column “${col.meta.name}”).`);
  }
  if (t === "Date" && !/^\d{4}-\d{2}-\d{2}$/.test(raw)) throw new Error(`“${raw}” is not an ISO date (column “${col.meta.name}”).`);
  return { value: raw, valid: true };
}

const replaceValues: OperationSpec = {
  id: "replace_values",
  version: 1,
  family: "transform",
  label: "Replace values",
  doc: {
    summary: "Replace the listed values of the selected columns by another value, or make them missing. Numbers are compared by value (2 matches 2.0), booleans as true / false, text and dates as written.",
    reference: "pandas.Series.replace(values, value | np.nan)",
  },
  params: [
    { name: "values", type: "list", items: "string", default: [], basic: true, doc: "The values to replace." },
    { name: "replaceWith", type: "string", default: null, nullable: true, basic: true, doc: "Empty = missing." },
  ],
  columns: { min: 1, types: ["Float", "Integer", "Boolean", "Categorical", "Text", "Date"] },
  kind: "stateless",
  async apply(ds, cols, p) {
    const list = (p.values as string[]) ?? [];
    if (!list.length) throw new Error("List the values to replace.");
    const raw = p.replaceWith === "" || p.replaceWith === undefined ? null : (p.replaceWith as string | null);
    const replace = new Map<string, ColumnData>();
    for (const c of cols) {
      const t = c.meta.storedType;
      const to = typedValue(c, raw);
      let matches: (i: number) => boolean;
      if (t === "Float" || t === "Integer") {
        const set = new Set(list.filter((x) => x.trim() !== "").map((x) => Number(x.trim())).filter((x) => !Number.isNaN(x)));
        const { values } = numericOf(c);
        matches = (i) => c.valid[i]! && set.has(values[i]!);
      } else if (t === "Boolean") {
        const set = new Set(list.map((x) => x.trim().toLowerCase()).flatMap((x) => (x === "true" || x === "1" ? [true] : x === "false" || x === "0" ? [false] : [])));
        matches = (i) => c.valid[i]! && set.has(c.values[i] as boolean);
      } else {
        const set = new Set(list);
        matches = (i) => c.valid[i]! && set.has(String(c.values[i]));
      }
      // An Integer column receiving a non-integer becomes Float (as pandas upcasts).
      const toFloat = t === "Integer" && to.valid && !Number.isInteger(to.value as number);
      const valid = c.valid.map((v, i) => (matches(i) ? to.valid : v));
      const values = c.values.map((v, i) => {
        const base = toFloat ? Number(v) : v;
        if (!matches(i)) return base;
        if (!to.valid) return t === "Integer" && !toFloat ? 0n : t === "Float" || toFloat ? 0 : t === "Boolean" ? false : "";
        return t === "Integer" && !toFloat ? BigInt(to.value as number) : to.value;
      });
      const meta = { ...c.meta, ...(toFloat ? { storedType: "Float" as const } : {}) };
      if (t === "Categorical") meta.categories = [...new Set(values.filter((_, i) => valid[i]).map(String))];
      replace.set(c.meta.id, { meta, values: values as ColumnData["values"], valid });
    }
    return { dataset: await rebuild(ds, { replace }) };
  },
  schemaEffect: (schema) => ({ schema }),
  codegen: (cols, p) => [`df[${pyList(cols)}] = df[${pyList(cols)}].replace(${JSON.stringify(p.values)}, ${p.replaceWith === null || p.replaceWith === "" ? "np.nan" : py(String(p.replaceWith))})`],
};

const keepRowsPosition: OperationSpec = {
  id: "keep_rows_position",
  version: 1,
  family: "structure",
  label: "Keep rows by position",
  doc: { summary: "Keep the first N rows, the last N rows, or the rows from position A to position B (1-based, inclusive), in the current order.", reference: "pandas.DataFrame.head(n) / tail(n) / iloc[a − 1 : b]", notes: "Training-only; place it before the split." },
  params: [
    { name: "mode", type: "enum", default: "first", choices: ["first", "last", "range"], basic: true },
    { name: "n", type: "int", default: 100, min: 0, dependsOn: { name: "mode", values: ["first", "last"] }, basic: true },
    { name: "start", type: "int", default: 1, min: 1, dependsOn: { name: "mode", values: ["range"] }, basic: true },
    { name: "end", type: "int", default: null, nullable: true, min: 1, dependsOn: { name: "mode", values: ["range"] }, basic: true, doc: "Empty = to the last row." },
  ],
  columns: null,
  kind: "stateless",
  trainingOnly: true,
  beforeSplitOnly: true,
  async apply(ds, _c, p) {
    const n = ds.rowIds.length;
    const all = ds.rowIds.map((_, i) => i);
    const k = (p.n as number) ?? 0;
    const rows = p.mode === "last" ? all.slice(Math.max(0, n - k)) : p.mode === "range" ? all.slice((p.start as number) - 1, (p.end as number | null) ?? n) : all.slice(0, k);
    return { dataset: await rebuild(ds, { rows }), diagnostics: { removed: n - rows.length } };
  },
  schemaEffect: (schema) => ({ schema }),
  codegen: (_c, p) => [p.mode === "last" ? `df = df.tail(${p.n})` : p.mode === "range" ? `df = df.iloc[${(p.start as number) - 1}:${p.end ?? ""}]` : `df = df.head(${p.n})`],
};

const topNRows: OperationSpec = {
  id: "top_n_rows",
  version: 1,
  family: "structure",
  label: "Top / bottom N rows",
  doc: {
    summary: "Keep the N rows with the largest (or smallest) values of a numeric column, sorted by that value. Ties at the boundary: keep the first rows, the last rows, or all of them. Rows with a missing value come last, only when fewer than N values are present (as pandas); equal values keep their row order.",
    reference: 'pandas.DataFrame.nlargest / nsmallest(n, column, keep="first" | "last" | "all")',
    notes: "Training-only; place it before the split.",
  },
  params: [
    { name: "n", type: "int", default: 10, min: 0, basic: true },
    { name: "order", type: "enum", default: "largest", choices: ["largest", "smallest"], basic: true },
    { name: "keep", type: "enum", default: "first", choices: ["first", "last", "all"] },
  ],
  columns: { min: 1, max: 1, types: ["Float", "Integer"] },
  kind: "stateless",
  trainingOnly: true,
  beforeSplitOnly: true,
  async apply(ds, cols, p) {
    const { values, valid } = numericOf(cols[0]!);
    const k = p.n as number;
    const sign = p.order === "smallest" ? 1 : -1;
    const present = values.map((_, i) => i).filter((i) => valid[i] && !Number.isNaN(values[i]!));
    // Stable: equal values in row order ("first"), or in reverse row order ("last").
    const order = [...present].sort((a, b) => sign * (values[a]! - values[b]!) || (values[a] === values[b] ? (p.keep === "last" ? b - a : a - b) : 0));
    // pandas: when n reaches the number of rows, every row is returned, sorted, missing values last.
    if (k >= values.length) {
      const sorted = [...present].sort((a, b) => sign * (values[a]! - values[b]!) || a - b);
      const rows = [...sorted, ...values.map((_, i) => i).filter((i) => !present.includes(i))];
      return { dataset: await rebuild(ds, { rows }) };
    }
    let rows = order.slice(0, k);
    if (p.keep === "all" && k > 0 && order.length > k) {
      const edge = values[order[k - 1]!]!;
      rows = order.filter((i, j) => j < k || values[i] === edge);
      rows.sort((a, b) => sign * (values[a]! - values[b]!) || a - b);
    }
    // Fewer present values than N: missing rows follow, in row order (all of them with "all").
    if (k > present.length) {
      const missing = values.map((_, i) => i).filter((i) => !present.includes(i));
      rows = [...rows, ...(p.keep === "all" ? missing : missing.slice(0, k - present.length))];
    }
    return { dataset: await rebuild(ds, { rows }), diagnostics: { removed: ds.rowIds.length - rows.length } };
  },
  schemaEffect: (schema) => ({ schema }),
  codegen: (cols, p) => [`df = df.${p.order === "smallest" ? "nsmallest" : "nlargest"}(${p.n}, ${py(cols[0]!)}, keep=${py(p.keep as string)})`],
};

const reorderColumns: OperationSpec = {
  id: "reorder_columns",
  version: 1,
  family: "structure",
  label: "Reorder columns",
  doc: { summary: "Move the listed columns, in the order given, to the start (or the end) of the table; the other columns keep their order.", reference: "df[listed + others] / df[others + listed]" },
  params: [
    { name: "order", type: "list", items: "string", default: [], basic: true, doc: "Column names, in their new order." },
    { name: "position", type: "enum", default: "first", choices: ["first", "last"], basic: true },
  ],
  columns: null,
  kind: "stateless",
  async apply(ds, _c, p) {
    const listed = (p.order as string[]).map((n) => findColumn(ds, n));
    if (new Set(listed.map((c) => c.meta.id)).size !== listed.length) throw new Error("A column is listed twice.");
    const ids = new Set(listed.map((c) => c.meta.id));
    const rest = ds.columns.filter((c) => !ids.has(c.meta.id));
    const columns = p.position === "last" ? [...rest, ...listed] : [...listed, ...rest];
    return { dataset: await createDataset({ id: ds.id, columns, rowCount: ds.rowIds.length, rowIds: ds.rowIds, parentFingerprint: ds.fingerprint, version: ds.version + 1, ...(ds.rowProvenance ? { rowProvenance: ds.rowProvenance } : {}) }) };
  },
  schemaEffect(schema, _c, p) {
    const listed = (p.order as string[]).map((n) => schema.columns.find((c) => c.name === n));
    const errors = (p.order as string[]).filter((_, i) => !listed[i]).map((n) => `Column "${n}" not found.`);
    const ids = new Set(listed.filter(Boolean).map((c) => c!.id));
    const rest = schema.columns.filter((c) => !ids.has(c.id));
    const mine = listed.filter((c): c is ColumnSchema => !!c);
    return { schema: { ...schema, columns: p.position === "last" ? [...rest, ...mine] : [...mine, ...rest] }, ...(errors.length ? { errors } : {}) };
  },
  codegen: (_c, p) => [`_listed = ${pyList(p.order as string[])}`, p.position === "last" ? "df = df[[c for c in df.columns if c not in _listed] + _listed]" : "df = df[_listed + [c for c in df.columns if c not in _listed]]"],
};

const flagDuplicates: OperationSpec = {
  id: "flag_duplicates",
  version: 1,
  family: "structure",
  label: "Flag duplicate rows",
  doc: { summary: "New true / false column: true on rows that repeat the values of the selected columns of an earlier row (first), of a later row (last), or of any other row (none kept). Missing values are equal to each other.", reference: "pandas.DataFrame.duplicated(subset, keep)" },
  params: [
    { name: "keep", type: "enum", default: "first", choices: ["first", "last", "none"], basic: true },
    { name: "name", type: "string", default: "is_duplicate", basic: true },
  ],
  columns: { min: 1 },
  kind: "stateless",
  async apply(ds, cols, p) {
    const s = cols.map(stringsOf);
    const key = (i: number) => cols.map((c, k) => (c.valid[i] ? `v${c.meta.storedType === "Integer" || c.meta.storedType === "Float" ? Number(s[k]![i]) : s[k]![i]}` : "\u0000")).join("\u0001");
    const groups = new Map<string, number[]>();
    ds.rowIds.forEach((_, i) => {
      const k = key(i);
      groups.set(k, [...(groups.get(k) ?? []), i]);
    });
    const flag = new Array<boolean>(ds.rowIds.length).fill(false);
    for (const g of groups.values()) {
      if (g.length < 2) continue;
      const keep = p.keep === "first" ? g[0] : p.keep === "last" ? g[g.length - 1] : -1;
      for (const i of g) if (i !== keep) flag[i] = true;
    }
    const name = uniqueName(p.name as string, ds.columns.map((c) => c.meta.name));
    return { dataset: await rebuild(ds, { insertAfter: new Map([["", [newColumn("dup_flag", name, "Boolean", flag, flag.map(() => true))]]]) }) };
  },
  schemaEffect: (schema, _c, p) => ({ schema: { ...schema, columns: [...schema.columns, { id: "dup_flag", name: uniqueName(p.name as string, schema.columns.map((c) => c.name)), type: "Boolean", missingPct: 0 }] } }),
  codegen: (cols, p) => [`df[${py(p.name as string)}] = df.duplicated(subset=${pyList(cols)}, keep=${p.keep === "none" ? "False" : py(p.keep as string)})`],
};

// ── text ─────────────────────────────────────────────────────────────────────

/** Text operation that rewrites the selected columns in place (missing stays missing). */
function textInPlace(args: { id: string; label: string; doc: OperationSpec["doc"]; params: OperationSpec["params"]; map: (p: Record<string, unknown>) => (s: string) => string; codegen: (c: string, p: Record<string, unknown>) => string }): OperationSpec {
  return {
    id: args.id,
    version: 1,
    family: "text",
    label: args.label,
    doc: args.doc,
    params: args.params,
    columns: { min: 1, types: TEXTUAL },
    kind: "stateless",
    async apply(ds, cols, p) {
      const f = args.map(p);
      const replace = new Map<string, ColumnData>();
      for (const c of cols) {
        const values = (c.values as string[]).map((v, i) => (c.valid[i] ? f(v) : v));
        replace.set(c.meta.id, { meta: { ...c.meta, ...(c.meta.storedType === "Categorical" ? { categories: [...new Set(values.filter((_, i) => c.valid[i]))] } : {}) }, values, valid: [...c.valid] });
      }
      return { dataset: await rebuild(ds, { replace }) };
    },
    schemaEffect: (schema) => ({ schema }),
    codegen: (cols, p) => cols.map((c) => `df[${py(c)}] = ${args.codegen(`df[${py(c)}]`, p)}`),
  };
}

const cps = (s: string) => Array.from(s);

/** Python's str.center / ljust / rjust / zfill, on code points. */
export function padText(s: string, width: number, side: string, fill: string): string {
  const n = cps(s).length;
  const marg = width - n;
  if (marg <= 0) return s;
  if (side === "zeros") {
    const sign = s[0] === "+" || s[0] === "-" ? s[0] : "";
    return sign + "0".repeat(marg) + s.slice(sign.length);
  }
  if (side === "right") return s + fill.repeat(marg);
  if (side === "both") {
    const left = Math.floor(marg / 2) + (marg & width & 1);
    return fill.repeat(left) + s + fill.repeat(marg - left);
  }
  return fill.repeat(marg) + s;
}

/** Python's slice(start, stop, step) on the code points of `s`. */
export function sliceText(s: string, start: number | null, stop: number | null, step: number): string {
  if (step === 0) throw new Error("step cannot be 0.");
  const a = cps(s);
  const n = a.length;
  const norm = (v: number | null, dflt: number, lo: number, hi: number) => {
    if (v === null) return dflt;
    const x = v < 0 ? v + n : v;
    return Math.min(Math.max(x, lo), hi);
  };
  let out = "";
  if (step > 0) {
    const b = norm(start, 0, 0, n);
    const e = norm(stop, n, 0, n);
    for (let i = b; i < e; i += step) out += a[i];
  } else {
    const b = norm(start, n - 1, -1, n - 1);
    const e = norm(stop, -1, -1, n - 1);
    for (let i = b; i > e; i += step) out += a[i];
  }
  return out;
}

const textPad = textInPlace({
  id: "text_pad",
  label: "Pad text",
  doc: { summary: "Pad texts shorter than a width (in characters): on the left (right-align), on the right (left-align), on both sides (centre, as Python), or with zeros after the sign.", reference: 'pandas Series.str.pad(width, side="left" | "right" | "both", fillchar) / str.zfill(width)' },
  params: [
    { name: "width", type: "int", default: 8, min: 0, basic: true },
    { name: "side", type: "enum", default: "left", choices: ["left", "right", "both", "zeros"], basic: true },
    { name: "fillChar", type: "string", default: " ", doc: "One character." },
  ],
  map: (p) => {
    const fill = String(p.fillChar ?? " ");
    if (cps(fill).length !== 1 && p.side !== "zeros") throw new Error("The fill character must be one character.");
    return (s) => padText(s, p.width as number, p.side as string, fill);
  },
  codegen: (src, p) => (p.side === "zeros" ? `${src}.str.zfill(${p.width})` : `${src}.str.pad(${p.width}, side=${py(p.side as string)}, fillchar=${py(String(p.fillChar ?? " "))})`),
});

const textSlice = textInPlace({
  id: "text_slice",
  label: "Substring by position",
  doc: { summary: "Keep the characters from start to stop (0-based, stop excluded; negative positions count from the end), every step-th character, as Python slicing.", reference: "pandas Series.str.slice(start, stop, step)" },
  params: [
    { name: "start", type: "int", default: 0, nullable: true, basic: true },
    { name: "stop", type: "int", default: null, nullable: true, basic: true, doc: "Empty = to the end." },
    { name: "step", type: "int", default: 1 },
  ],
  map: (p) => (s) => sliceText(s, (p.start as number | null) ?? null, (p.stop as number | null) ?? null, (p.step as number) ?? 1),
  codegen: (src, p) => `${src}.str.slice(${p.start ?? "None"}, ${p.stop ?? "None"}, ${p.step ?? 1})`,
});

/** Remove accents: canonical decomposition, combining marks (Mn) dropped, recomposed. */
export function normalizeText(s: string, mode: string): string {
  if (mode === "remove_accents") return s.normalize("NFD").replace(/\p{Mn}/gu, "").normalize("NFC");
  return s.normalize(mode as "NFC");
}

const textNormalize = textInPlace({
  id: "text_normalize",
  label: "Normalize text / remove accents",
  doc: { summary: "Unicode normal form (NFC, NFD, NFKC, NFKD), or remove accents (decompose, drop the combining marks, recompose: “café” → “cafe”).", reference: "pandas Series.str.normalize(form); accents: unicodedata, category Mn removed" },
  params: [{ name: "mode", type: "enum", default: "remove_accents", choices: ["remove_accents", "NFC", "NFD", "NFKC", "NFKD"], basic: true }],
  map: (p) => (s) => normalizeText(s, p.mode as string),
  codegen: (src, p) =>
    p.mode === "remove_accents"
      ? `${src}.map(lambda s: unicodedata.normalize("NFC", "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")) if isinstance(s, str) else s)`
      : `${src}.str.normalize(${py(p.mode as string)})`,
});

const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

const textCount: OperationSpec = {
  id: "text_count",
  version: 1,
  family: "text",
  label: "Count occurrences",
  doc: { summary: "New column: the number of non-overlapping occurrences of a text (or regular expression) in each value.", reference: "pandas Series.str.count(pattern)" },
  params: [
    { name: "pattern", type: "string", default: "", basic: true },
    { name: "regex", type: "bool", default: false },
  ],
  columns: { min: 1, types: TEXTUAL },
  kind: "stateless",
  async apply(ds, cols, p) {
    const pat = p.pattern as string;
    if (!pat) throw new Error("Count occurrences: the pattern cannot be empty.");
    const re = new RegExp(p.regex ? pat : escapeRe(pat), "gu");
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    const insertAfter = new Map<string, ColumnData[]>();
    for (const c of cols) {
      const values = (c.values as string[]).map((v, i) => (c.valid[i] ? [...v.matchAll(re)].length : 0));
      const name = uniqueName(`${c.meta.name}_count`, taken);
      taken.add(name);
      insertAfter.set(c.meta.id, [newColumn(derivedId(c.meta.id, "count"), name, "Float", values, [...c.valid])]);
    }
    return { dataset: await rebuild(ds, { insertAfter }) };
  },
  schemaEffect(schema, cols) {
    const taken = new Set(schema.columns.map((c) => c.name));
    let next = schema;
    for (const c of cols) {
      const name = uniqueName(`${c.name}_count`, taken);
      taken.add(name);
      next = schemaInsertAfter(next, c.id, [{ id: derivedId(c.id, "count"), name, type: "Float" }]);
    }
    return { schema: next };
  },
  codegen: (cols, p) => cols.map((c) => `df[${py(`${c}_count`)}] = df[${py(c)}].str.count(${py(p.regex ? (p.pattern as string) : escapeRe(p.pattern as string))})`),
};

const textSplitColumns: OperationSpec = {
  id: "text_split_columns",
  version: 1,
  family: "text",
  label: "Split into columns",
  doc: { summary: "Split each value at a separator into a fixed number of new columns <column>_1 … <column>_N; the last part keeps the remaining separators, missing parts are missing.", reference: "pandas Series.str.split(sep, n = N − 1, expand=True)" },
  params: [
    { name: "separator", type: "string", default: ",", basic: true },
    { name: "parts", type: "int", default: 2, min: 2, max: 50, basic: true },
  ],
  columns: { min: 1, types: TEXTUAL },
  kind: "stateless",
  async apply(ds, cols, p) {
    const sep = p.separator as string;
    if (!sep) throw new Error("Split into columns: the separator cannot be empty.");
    const k = p.parts as number;
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    const insertAfter = new Map<string, ColumnData[]>();
    for (const c of cols) {
      const pieces = (c.values as string[]).map((v, i) => {
        if (!c.valid[i]) return [];
        const all = v.split(sep);
        return all.length > k ? [...all.slice(0, k - 1), all.slice(k - 1).join(sep)] : all;
      });
      const out: ColumnData[] = [];
      for (let j = 0; j < k; j++) {
        const name = uniqueName(`${c.meta.name}_${j + 1}`, taken);
        taken.add(name);
        out.push(newColumn(derivedId(c.meta.id, `split${j + 1}`), name, "Text", pieces.map((x) => x[j] ?? ""), pieces.map((x) => x[j] !== undefined)));
      }
      insertAfter.set(c.meta.id, out);
    }
    return { dataset: await rebuild(ds, { insertAfter }) };
  },
  schemaEffect(schema, cols, p) {
    const taken = new Set(schema.columns.map((c) => c.name));
    let next = schema;
    for (const c of cols) {
      const add: ColumnSchema[] = [];
      for (let j = 0; j < (p.parts as number); j++) {
        const name = uniqueName(`${c.name}_${j + 1}`, taken);
        taken.add(name);
        add.push({ id: derivedId(c.id, `split${j + 1}`), name, type: "Text" });
      }
      next = schemaInsertAfter(next, c.id, add);
    }
    return { schema: next };
  },
  codegen: (cols, p) => cols.map((c) => `df[[${Array.from({ length: p.parts as number }, (_, j) => py(`${c}_${j + 1}`)).join(", ")}]] = df[${py(c)}].str.split(${py(p.separator as string)}, n=${(p.parts as number) - 1}, expand=True).reindex(columns=range(${p.parts}))`),
};

const multiLabelOneHot: OperationSpec = {
  id: "multi_label_one_hot",
  version: 1,
  family: "encode",
  label: "Multi-label one-hot",
  doc: {
    summary: "Cells holding several labels separated by a separator (“a|b|c”): one 0 / 1 column per label <column>_<label> (labels learned on training rows, sorted; empty labels ignored; a missing cell is 0 everywhere).",
    reference: "pandas Series.str.get_dummies(sep)",
  },
  params: [
    { name: "separator", type: "string", default: "|", basic: true },
    { name: "dropOriginal", type: "bool", default: true, basic: true },
  ],
  columns: { min: 1, types: TEXTUAL },
  kind: "fitted",
  fit(_ds, cols, p, ctx) {
    const sep = p.separator as string;
    if (!sep) throw new Error("The separator cannot be empty.");
    return cols.map((c) => {
      const labels = new Set<string>();
      for (const i of ctx.fitRows) if (c.valid[i]) for (const x of (c.values[i] as string).split(sep)) if (x !== "") labels.add(x);
      return [...labels].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    });
  },
  async apply(ds, cols, p, state) {
    const labels = state as string[][];
    const sep = p.separator as string;
    const taken = new Set(ds.columns.filter((c) => !(p.dropOriginal && cols.some((x) => x.meta.id === c.meta.id))).map((c) => c.meta.name));
    const insertAfter = new Map<string, ColumnData[]>();
    cols.forEach((c, j) => {
      const sets = (c.values as string[]).map((v, i) => (c.valid[i] ? new Set(v.split(sep)) : new Set<string>()));
      insertAfter.set(
        c.meta.id,
        labels[j]!.map((lab) => {
          const name = uniqueName(`${c.meta.name}_${lab}`, taken);
          taken.add(name);
          return newColumn(derivedId(c.meta.id, `ml:${lab}`), name, "Integer", sets.map((s) => (s.has(lab) ? 1n : 0n)), sets.map(() => true));
        }),
      );
    });
    return { dataset: await rebuild(ds, { insertAfter, ...(p.dropOriginal ? { remove: new Set(cols.map((c) => c.meta.id)) } : {}) }) };
  },
  schemaEffect(schema, cols, p) {
    const next: DatasetSchema = p.dropOriginal ? { ...schema, columns: schema.columns.filter((x) => !cols.some((c) => c.id === x.id)) } : schema;
    return { schema: next, warnings: ["New columns depend on the labels found in the training rows."] };
  },
  codegen: (cols, p) => cols.flatMap((c) => [`_d = df[${py(c)}].str.get_dummies(${py(p.separator as string)}).add_prefix(${py(`${c}_`)})`, `df = pd.concat([df${p.dropOriginal ? `.drop(columns=${py(c)})` : ""}, _d], axis=1)`]),
};

// ── dates ────────────────────────────────────────────────────────────────────

/** Wall-clock ms (as UTC) of a Date / Datetime cell, with the offset to put back, or null. */
function wallOf(col: ColumnData, i: number): { wall: number; off: number; v: DatetimeValue | null } | null {
  if (!col.valid[i]) return null;
  const v = col.values[i];
  if (typeof v === "string") return { wall: Date.parse(`${v.slice(0, 10)}T00:00:00Z`), off: 0, v: null };
  const d = v as DatetimeValue;
  const off = d.naive || d.offsetMinutes === null ? 0 : d.offsetMinutes * 60_000;
  return { wall: d.epochMs + off, off, v: d };
}

function cellFromWall(col: ColumnData, w: { off: number; v: DatetimeValue | null }, wall: number): unknown {
  if (col.meta.storedType === "Date") return new Date(wall).toISOString().slice(0, 10);
  return { epochMs: wall - w.off, offsetMinutes: w.v!.offsetMinutes, naive: w.v!.naive };
}

export function truncateWall(wall: number, unit: string): number {
  const d = new Date(wall);
  const y = d.getUTCFullYear();
  const m = d.getUTCMonth();
  switch (unit) {
    case "year":
      return Date.UTC(y, 0, 1);
    case "quarter":
      return Date.UTC(y, m - (m % 3), 1);
    case "month":
      return Date.UTC(y, m, 1);
    case "week": {
      const day = Date.UTC(y, m, d.getUTCDate());
      return day - ((d.getUTCDay() + 6) % 7) * DAY_MS;
    }
    case "day":
      return Date.UTC(y, m, d.getUTCDate());
    case "hour":
      return Math.floor(wall / 3_600_000) * 3_600_000;
    case "minute":
      return Math.floor(wall / 60_000) * 60_000;
    default:
      throw new Error(`Unknown unit "${unit}".`);
  }
}

export function shiftWall(wall: number, amount: number, unit: string): number {
  const d = new Date(wall);
  if (unit === "months" || unit === "years") {
    const months = unit === "years" ? 12 * amount : amount;
    const y = d.getUTCFullYear();
    const total = y * 12 + d.getUTCMonth() + months;
    const ny = Math.floor(total / 12);
    const nm = total - ny * 12;
    const last = new Date(Date.UTC(ny, nm + 1, 0)).getUTCDate();
    const t = new Date(Date.UTC(ny, nm, Math.min(d.getUTCDate(), last)));
    t.setUTCFullYear(ny);
    return t.getTime() + (wall - Date.UTC(y, d.getUTCMonth(), d.getUTCDate()));
  }
  const ms = { weeks: 7 * DAY_MS, days: DAY_MS, hours: 3_600_000, minutes: 60_000, seconds: 1000 }[unit];
  if (ms === undefined) throw new Error(`Unknown unit "${unit}".`);
  return wall + amount * ms;
}

const DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const two = (n: number) => String(n).padStart(2, "0");

/** strftime with the C locale, on the wall clock. */
export function formatWall(wall: number, fmt: string): string {
  const d = new Date(wall);
  const y = d.getUTCFullYear();
  const h = d.getUTCHours();
  return fmt.replace(/%(.)/gs, (_, k: string) => {
    switch (k) {
      case "Y":
        return String(y).padStart(4, "0");
      case "y":
        return two(y % 100);
      case "m":
        return two(d.getUTCMonth() + 1);
      case "d":
        return two(d.getUTCDate());
      case "H":
        return two(h);
      case "I":
        return two(h % 12 === 0 ? 12 : h % 12);
      case "p":
        return h < 12 ? "AM" : "PM";
      case "M":
        return two(d.getUTCMinutes());
      case "S":
        return two(d.getUTCSeconds());
      case "j":
        return String(Math.round((Date.UTC(y, d.getUTCMonth(), d.getUTCDate()) - Date.UTC(y, 0, 1)) / DAY_MS) + 1).padStart(3, "0");
      case "a":
        return DAYS[(d.getUTCDay() + 6) % 7]!.slice(0, 3);
      case "A":
        return DAYS[(d.getUTCDay() + 6) % 7]!;
      case "b":
        return MONTHS[d.getUTCMonth()]!.slice(0, 3);
      case "B":
        return MONTHS[d.getUTCMonth()]!;
      case "%":
        return "%";
      default:
        throw new Error(`Unsupported format code %${k} (use %Y %y %m %d %H %I %p %M %S %j %a %A %b %B %%).`);
    }
  });
}

/** Date operation that adds one column per selected column, right after it. */
function dateDerive(args: { id: string; label: string; doc: OperationSpec["doc"]; params: OperationSpec["params"]; suffix: (p: Record<string, unknown>) => string; type: (src: StoredColumnType) => StoredColumnType; cell: (col: ColumnData, i: number, p: Record<string, unknown>) => unknown; check?: (cols: ColumnData[], p: Record<string, unknown>) => void; codegen: (c: string, p: Record<string, unknown>) => string }): OperationSpec {
  return {
    id: args.id,
    version: 1,
    family: "date",
    label: args.label,
    doc: args.doc,
    params: args.params,
    columns: { min: 1, types: TEMPORAL_TYPES },
    kind: "stateless",
    async apply(ds, cols, p) {
      args.check?.(cols, p);
      const taken = new Set(ds.columns.map((c) => c.meta.name));
      const insertAfter = new Map<string, ColumnData[]>();
      for (const c of cols) {
        const type = args.type(c.meta.storedType);
        const values: unknown[] = [];
        const valid: boolean[] = [];
        ds.rowIds.forEach((_, i) => {
          const v = c.valid[i] ? args.cell(c, i, p) : null;
          valid.push(v !== null);
          values.push(v ?? (type === "Datetime" ? { epochMs: 0, offsetMinutes: null, naive: true } : type === "Date" ? "1970-01-01" : ""));
        });
        const sfx = args.suffix(p);
        const name = uniqueName(`${c.meta.name}_${sfx}`, taken);
        taken.add(name);
        insertAfter.set(c.meta.id, [newColumn(derivedId(c.meta.id, sfx), name, type, values as ColumnData["values"], valid)]);
      }
      return { dataset: await rebuild(ds, { insertAfter }) };
    },
    schemaEffect(schema, cols, p) {
      const taken = new Set(schema.columns.map((c) => c.name));
      let next = schema;
      const sfx = args.suffix(p);
      for (const c of cols) {
        const name = uniqueName(`${c.name}_${sfx}`, taken);
        taken.add(name);
        next = schemaInsertAfter(next, c.id, [{ id: derivedId(c.id, sfx), name, type: args.type(c.type) }]);
      }
      return { schema: next };
    },
    codegen: (cols, p) => cols.map((c) => `df[${py(`${c}_${args.suffix(p)}`)}] = ${args.codegen(`pd.to_datetime(df[${py(c)}])`, p)}`),
  };
}

const TIME_UNITS = new Set(["hour", "minute", "hours", "minutes", "seconds"]);
const noTimeOnDates = (cols: ColumnData[], p: Record<string, unknown>) => {
  const unit = String(p.unit);
  if (TIME_UNITS.has(unit)) for (const c of cols) if (c.meta.storedType === "Date") throw new Error(`“${c.meta.name}” holds dates: ${unit} needs a date-time column.`);
};

const dateTruncate = dateDerive({
  id: "date_truncate",
  label: "Truncate dates",
  doc: { summary: "Start of the period each date falls in: year, quarter, month, week (Monday), day, hour or minute, on the wall clock (offsets kept). With Group and aggregate this resamples a time series.", reference: 'pandas Series.dt.to_period(freq).dt.start_time / dt.floor(freq) ("W" = weeks starting on Monday)' },
  params: [{ name: "unit", type: "enum", default: "month", choices: ["year", "quarter", "month", "week", "day", "hour", "minute"], basic: true }],
  suffix: (p) => String(p.unit),
  type: (t) => t,
  check: noTimeOnDates,
  cell: (c, i, p) => {
    const w = wallOf(c, i)!;
    return cellFromWall(c, w, truncateWall(w.wall, p.unit as string));
  },
  codegen: (src, p) => (["hour", "minute", "day"].includes(p.unit as string) ? `${src}.dt.floor(${py({ hour: "h", minute: "min", day: "D" }[p.unit as "day"])})` : `${src}.dt.to_period(${py({ year: "Y", quarter: "Q", month: "M", week: "W" }[p.unit as "year"])}).dt.start_time`),
});

const dateShift = dateDerive({
  id: "date_shift",
  label: "Shift dates",
  doc: { summary: "Add (or subtract) an amount of years, months, weeks, days, hours, minutes or seconds; months and years keep the day, or the last day of a shorter month (31 January + 1 month = 28 or 29 February).", reference: "pandas Series + pd.DateOffset(years | months | weeks | days | hours | minutes | seconds = n)" },
  params: [
    { name: "amount", type: "int", default: 1, basic: true },
    { name: "unit", type: "enum", default: "days", choices: ["years", "months", "weeks", "days", "hours", "minutes", "seconds"], basic: true },
  ],
  suffix: (p) => `plus${p.amount}${p.unit}`,
  type: (t) => t,
  check: noTimeOnDates,
  cell: (c, i, p) => {
    const w = wallOf(c, i)!;
    return cellFromWall(c, w, shiftWall(w.wall, p.amount as number, p.unit as string));
  },
  codegen: (src, p) => `${src} + pd.DateOffset(${p.unit}=${p.amount})`,
});

const dateToText = dateDerive({
  id: "date_to_text",
  label: "Date to text",
  doc: { summary: "Write each date as text with a format: %Y year, %y two-digit year, %m month, %d day, %H / %I hour (24 / 12), %p AM / PM, %M minute, %S second, %j day of year, %a / %A day name, %b / %B month name (English), %% a percent sign.", reference: "pandas Series.dt.strftime(format) (C locale)" },
  params: [{ name: "format", type: "string", default: "%Y-%m-%d", basic: true }],
  suffix: () => "text",
  type: () => "Text",
  check: (_c, p) => void formatWall(0, String(p.format)),
  cell: (c, i, p) => formatWall(wallOf(c, i)!.wall, p.format as string),
  codegen: (src, p) => `${src}.dt.strftime(${py(p.format as string)})`,
});

// ── combining ────────────────────────────────────────────────────────────────

/** Comparable key of a numeric / temporal cell (dates and date-times in ms), or null. */
function orderKey(c: ColumnData, i: number): number | null {
  if (!c.valid[i]) return null;
  const v = c.values[i];
  if (typeof v === "string") return Date.parse(`${v.slice(0, 10)}T00:00:00Z`);
  if (typeof v === "bigint") return Number(v);
  if (typeof v === "boolean") return v ? 1 : 0;
  if (typeof v === "number") return v;
  return (v as DatetimeValue).epochMs;
}

function eqKey(c: ColumnData, i: number): string | null {
  if (!c.valid[i]) return null;
  const v = c.values[i];
  if (typeof v === "bigint" || typeof v === "number") return `n${Number(v)}`;
  if (typeof v === "boolean") return `n${v ? 1 : 0}`;
  if (typeof v === "string") return `s${v}`;
  return `t${(v as DatetimeValue).epochMs}`;
}

const family = (t: StoredColumnType) => (isNumeric(t) ? "number" : t === "Categorical" || t === "Text" ? "text" : t);

/** The other dataset's columns appended to `ds`, one row of `right` (or none) per row of `ds`. */
function appendRight(ds: CanonicalDataset, right: CanonicalDataset, match: Array<number | null>, skip: Set<string>, suffix: string): ColumnData[] {
  const taken = new Set(ds.columns.map((c) => c.meta.name));
  return right.columns
    .filter((c) => !skip.has(c.meta.id))
    .map((c) => {
      const name = uniqueName(taken.has(c.meta.name) ? `${c.meta.name}${suffix}` : c.meta.name, taken);
      taken.add(name);
      const filler = c.meta.storedType === "Integer" ? 0n : c.meta.storedType === "Float" ? 0 : c.meta.storedType === "Boolean" ? false : c.meta.storedType === "Datetime" ? { epochMs: 0, offsetMinutes: null, naive: true } : c.meta.storedType === "Date" ? "1970-01-01" : "";
      const { identifierLike: _i, ...meta } = c.meta;
      return {
        meta: { ...meta, identifierLike: false, id: `asof:${c.meta.id}`, name },
        values: match.map((j) => (j === null ? filler : c.values[j]!)) as ColumnData["values"],
        valid: match.map((j) => (j === null ? false : c.valid[j]!)),
      };
    });
}

const joinAsof: OperationSpec = {
  id: "join_asof",
  version: 1,
  family: "combine",
  label: "Nearest-key join",
  doc: {
    summary: "For each row, the row of another dataset whose key is the nearest earlier (backward), later (forward) or nearest (equal distance: the earlier) — optionally within the same values of 'by' columns and within a tolerance (in key units; days for dates). Adds that row's other columns; no match → missing. Among equal keys of the other dataset, backward takes the last row and forward the first.",
    reference: "pandas.merge_asof(left_on, right_on, left_by, right_by, direction, tolerance, allow_exact_matches)",
  },
  params: [
    { name: "other", type: "dataset", default: "", basic: true },
    { name: "leftKey", type: "column", default: "", basic: true, doc: "Numeric, date or date-time key of this dataset." },
    { name: "rightKey", type: "string", default: "", basic: true, doc: "Key column of the other dataset." },
    { name: "direction", type: "enum", default: "backward", choices: ["backward", "forward", "nearest"], basic: true },
    { name: "leftBy", type: "list", items: "string", default: [], doc: "Exact-match columns of this dataset." },
    { name: "rightBy", type: "list", items: "string", default: [], doc: "Exact-match columns of the other dataset (same order)." },
    { name: "tolerance", type: "number", default: null, nullable: true, min: 0 },
    { name: "allowExactMatches", type: "bool", default: true },
    { name: "suffix", type: "string", default: "_right" },
  ],
  columns: null,
  kind: "stateless",
  async apply(ds, _c, p, _s, ctx) {
    const right = otherDataset(ctx, p.other);
    const lk = findColumn(ds, p.leftKey, "Key");
    const rk = findColumn(right, p.rightKey, "Key");
    const temporal = (t: StoredColumnType) => t === "Date" || t === "Datetime";
    if (temporal(lk.meta.storedType) !== temporal(rk.meta.storedType) || !(temporal(lk.meta.storedType) || (isNumeric(lk.meta.storedType) && isNumeric(rk.meta.storedType)))) throw new Error("The keys must both be numbers, or both dates / date-times.");
    const lb = (p.leftBy as string[]).map((n) => findColumn(ds, n));
    const rb = (p.rightBy as string[]).map((n) => findColumn(right, n));
    if (lb.length !== rb.length) throw new Error("Give the same number of 'by' columns on both sides.");
    lb.forEach((c, j) => {
      if (family(c.meta.storedType) !== family(rb[j]!.meta.storedType)) throw new Error(`“${c.meta.name}” and “${rb[j]!.meta.name}” have different types.`);
    });
    const tol = p.tolerance === null || p.tolerance === undefined ? Infinity : (p.tolerance as number) * (temporal(lk.meta.storedType) ? DAY_MS : 1);
    const byKey = (cs: ColumnData[], i: number) => cs.map((c) => eqKey(c, i) ?? "\u0000").join("\u0001");
    const groups = new Map<string, Array<{ k: number; j: number }>>();
    for (let j = 0; j < right.rowIds.length; j++) {
      const k = orderKey(rk, j);
      if (k === null) throw new Error(`The key of "${right.id}" has missing values.`);
      const g = byKey(rb, j);
      groups.set(g, [...(groups.get(g) ?? []), { k, j }]);
    }
    for (const l of groups.values()) l.sort((a, b) => a.k - b.k || a.j - b.j);
    const exact = p.allowExactMatches !== false;
    const match = ds.rowIds.map((_, i) => {
      const k = orderKey(lk, i);
      if (k === null) throw new Error("The key of this dataset has missing values.");
      const l = groups.get(byKey(lb, i)) ?? [];
      let back: { k: number; j: number } | null = null;
      let fwd: { k: number; j: number } | null = null;
      for (const x of l) if (x.k < k || (exact && x.k === k)) back = x;
      for (let t = l.length - 1; t >= 0; t--) if (l[t]!.k > k || (exact && l[t]!.k === k)) fwd = l[t]!;
      let pick = p.direction === "forward" ? fwd : p.direction === "nearest" ? (back && fwd ? (k - back.k <= fwd.k - k ? back : fwd) : (back ?? fwd)) : back;
      if (pick && Math.abs(pick.k - k) > tol) pick = null;
      return pick ? pick.j : null;
    });
    const skip = new Set([rk.meta.id, ...rb.map((c) => c.meta.id)]);
    const added = appendRight(ds, right, match, skip, String(p.suffix ?? "_right"));
    return { dataset: await rebuild(ds, { insertAfter: new Map([["", added]]) }), diagnostics: { unmatched: match.filter((m) => m === null).length } };
  },
  schemaEffect: (schema) => ({ schema, warnings: ["Columns from the other dataset are known when the run reads it."] }),
  codegen: (_c, p) => [
    `df = pd.merge_asof(df, other_${String(p.other).replace(/\W/g, "_")}, left_on=${py(String(p.leftKey))}, right_on=${py(String(p.rightKey))}${(p.leftBy as string[]).length ? `, left_by=${pyList(p.leftBy as string[])}, right_by=${pyList(p.rightBy as string[])}` : ""}, direction=${py(p.direction as string)}, tolerance=${p.tolerance ?? "None"}, allow_exact_matches=${p.allowExactMatches === false ? "False" : "True"}, suffixes=("", ${py(String(p.suffix ?? "_right"))}))  # both sorted by the key`,
  ],
};

const fillFromOther: OperationSpec = {
  id: "fill_from_other",
  version: 1,
  family: "combine",
  label: "Fill missing values from another dataset",
  doc: {
    summary: "Fill the missing values of the selected columns with the values of the same-named columns of another dataset, on the row with the same keys (keys must be unique there). Present values are kept.",
    reference: "df.set_index(keys).combine_first(other.set_index(keys)[columns]) on the selected columns (rows of df only)",
  },
  params: [
    { name: "other", type: "dataset", default: "", basic: true },
    { name: "leftKeys", type: "list", items: "string", default: [], basic: true, doc: "Key column names in this dataset." },
    { name: "rightKeys", type: "list", items: "string", default: [], basic: true, doc: "Key column names in the other dataset (same order)." },
  ],
  columns: { min: 1 },
  kind: "stateless",
  async apply(ds, cols, p, _s, ctx) {
    const right = otherDataset(ctx, p.other);
    const lk = (p.leftKeys as string[]).map((n) => findColumn(ds, n, "Key"));
    const rk = (p.rightKeys as string[]).map((n) => findColumn(right, n, "Key"));
    if (!lk.length || lk.length !== rk.length) throw new Error("Give the same number of key columns on both sides.");
    lk.forEach((c, j) => {
      if (family(c.meta.storedType) !== family(rk[j]!.meta.storedType)) throw new Error(`Key types differ: “${c.meta.name}” and “${rk[j]!.meta.name}”.`);
    });
    const key = (cs: ColumnData[], i: number) => {
      const parts = cs.map((c) => eqKey(c, i));
      return parts.some((x) => x === null) ? null : parts.join("\u0001");
    };
    const index = new Map<string, number>();
    for (let j = 0; j < right.rowIds.length; j++) {
      const k = key(rk, j);
      if (k === null) continue;
      if (index.has(k)) throw new Error(`Keys repeat in "${right.id}": each key must appear once.`);
      index.set(k, j);
    }
    const replace = new Map<string, ColumnData>();
    let filled = 0;
    for (const c of cols) {
      const src = right.columns.find((x) => x.meta.name === c.meta.name);
      if (!src) throw new Error(`"${right.id}" has no column “${c.meta.name}”.`);
      const t = c.meta.storedType;
      if (family(t) !== family(src.meta.storedType)) throw new Error(`“${c.meta.name}” has different types in the two datasets.`);
      const values = [...(c.values as unknown[])];
      const valid = [...c.valid];
      ds.rowIds.forEach((_, i) => {
        if (valid[i]) return;
        const k = key(lk, i);
        const j = k === null ? undefined : index.get(k);
        if (j === undefined || !src.valid[j]) return;
        const v = src.values[j];
        values[i] = t === "Integer" ? (typeof v === "bigint" ? v : Number.isInteger(Number(v)) ? BigInt(Number(v)) : (() => { throw new Error(`“${c.meta.name}”: ${String(v)} is not an integer.`); })()) : t === "Float" ? Number(typeof v === "boolean" ? (v ? 1 : 0) : v) : t === "Boolean" ? (typeof v === "boolean" ? v : Number(v) !== 0) : v;
        valid[i] = true;
        filled++;
      });
      const meta = { ...c.meta, ...(t === "Categorical" ? { categories: [...new Set(values.filter((_, i) => valid[i]).map(String))] } : {}) };
      replace.set(c.meta.id, { meta, values: values as ColumnData["values"], valid });
    }
    return { dataset: await rebuild(ds, { replace }), diagnostics: { filled } };
  },
  schemaEffect: (schema) => ({ schema }),
  codegen: (cols, p) => [
    `_o = other_${String(p.other).replace(/\W/g, "_")}.set_index(${pyList(p.rightKeys as string[])})[${pyList(cols)}]`,
    `_o.index.names = ${pyList(p.leftKeys as string[])}`,
    `df[${pyList(cols)}] = df.set_index(${pyList(p.leftKeys as string[])})[${pyList(cols)}].combine_first(_o).reindex(df.set_index(${pyList(p.leftKeys as string[])}).index).to_numpy()`,
  ],
};

const explodeRows: OperationSpec = {
  id: "explode_rows",
  version: 1,
  family: "structure",
  label: "Explode to rows",
  doc: { summary: "Split each value of a text column at a separator and give each part its own row (the other columns repeated). A missing value keeps one row.", reference: "df.assign(c = df[c].str.split(sep)).explode(c)", notes: "Training-only; place it before the split. Repeated rows get ids like r…#2." },
  params: [{ name: "separator", type: "string", default: ",", basic: true }],
  columns: { min: 1, max: 1, types: TEXTUAL },
  kind: "stateless",
  trainingOnly: true,
  beforeSplitOnly: true,
  async apply(ds, cols, p) {
    const c = cols[0]!;
    const sep = p.separator as string;
    if (!sep) throw new Error("Explode: the separator cannot be empty.");
    const rows: number[] = [];
    const values: string[] = [];
    const valid: boolean[] = [];
    ds.rowIds.forEach((_, i) => {
      if (!c.valid[i]) {
        rows.push(i);
        values.push("");
        valid.push(false);
        return;
      }
      for (const part of (c.values[i] as string).split(sep)) {
        rows.push(i);
        values.push(part);
        valid.push(true);
      }
    });
    const { categories: _cat, ...meta } = c.meta;
    const col: ColumnData = { meta: { ...meta, storedType: "Text" }, values, valid };
    return { dataset: await withRows(ds, rows, new Map([[c.meta.id, col]])) };
  },
  schemaEffect: (schema, cols) => ({ schema: { ...schema, columns: schema.columns.map((x) => (x.id === cols[0]?.id ? { id: x.id, name: x.name, type: "Text" as const } : x)) } }),
  codegen: (cols, p) => [`df = df.assign(**{${py(cols[0]!)}: df[${py(cols[0]!)}].str.split(${py(p.separator as string)})}).explode(${py(cols[0]!)})`],
};

export const extendedOps: OperationSpec[] = [
  replaceValues,
  keepRowsPosition,
  topNRows,
  reorderColumns,
  flagDuplicates,
  explodeRows,
  textPad,
  textSlice,
  textCount,
  textSplitColumns,
  textNormalize,
  multiLabelOneHot,
  dateTruncate,
  dateShift,
  dateToText,
  joinAsof,
  fillFromOther,
];
