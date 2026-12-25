/**
 * Combining datasets of the workspace (Audit 01 COMB-*). Other datasets are
 * read from ctx.datasets (active versions, by id). Row ids are preserved when
 * a row appears once, so partitions and lineage stay valid.
 */
import { createDataset } from "../../dataset/canonical";
import type { CanonicalDataset, ColumnData, StoredColumnType } from "../../dataset/types";
import type { OperationSpec, OpContext } from "../spec";
import type { DatasetSchema } from "../schema";
import { py, pyList, uniqueName } from "./util";

function other(ctx: OpContext, id: unknown): CanonicalDataset {
  const d = ctx.datasets.get(String(id));
  if (!d) throw new Error(`Dataset "${String(id)}" is not in the workspace (or not provided to this run).`);
  return d;
}

const NUM: ReadonlySet<StoredColumnType> = new Set(["Integer", "Float", "Boolean"]);
const TXT: ReadonlySet<StoredColumnType> = new Set(["Categorical", "Text"]);

function family(t: StoredColumnType): string {
  return NUM.has(t) ? "number" : TXT.has(t) ? "text" : t;
}

/** Cell key for matching: numbers compare by value whatever the integer/float storage. */
function keyOf(c: ColumnData, i: number): string | null {
  if (!c.valid[i]) return null;
  const v = c.values[i];
  if (typeof v === "bigint") return `n${Number(v)}`;
  if (typeof v === "number") return `n${v}`;
  if (typeof v === "boolean") return `n${v ? 1 : 0}`;
  if (typeof v === "object" && v !== null) return `t${(v as { epochMs: number }).epochMs}`;
  return `s${String(v)}`;
}

function rowKey(cols: ColumnData[], i: number): string | null {
  const parts: string[] = [];
  for (const c of cols) {
    const k = keyOf(c, i);
    if (k === null) return null;
    parts.push(k);
  }
  return parts.join("\u0001");
}

/**
 * Whole-row key for set operations: a missing cell is a value equal to every other missing cell (SQL
 * UNION / INTERSECT / EXCEPT, pandas drop_duplicates). Join keys use rowKey, where a missing key matches
 * nothing (SQL joins).
 */
function setRowKey(cols: ColumnData[], i: number): string {
  return cols.map((c) => keyOf(c, i) ?? "\u0000missing").join("\u0001");
}

/** Union of two column types for stacking (Integer + Float → Float). */
function unify(a: StoredColumnType, b: StoredColumnType, name: string): StoredColumnType {
  if (a === b) return a;
  if (NUM.has(a) && NUM.has(b)) return "Float";
  if (TXT.has(a) && TXT.has(b)) return "Text";
  throw new Error(`Column "${name}" is ${a} in one dataset and ${b} in the other.`);
}

function convertCell(c: ColumnData, i: number, to: StoredColumnType): unknown {
  const v = c.values[i];
  if (to === "Float" && typeof v === "bigint") return Number(v);
  if (to === "Float" && typeof v === "boolean") return v ? 1 : 0;
  return v;
}

const placeholder = (t: StoredColumnType): unknown =>
  t === "Integer" ? 0n : t === "Float" ? 0 : t === "Boolean" ? false : t === "Datetime" ? { epochMs: 0, offsetMinutes: null, naive: true } : "";

// ── vertical concatenation ───────────────────────────────────────────────

const concatRows: OperationSpec = {
  id: "concat_rows",
  version: 1,
  family: "combine",
  label: "Stack datasets (rows)",
  doc: {
    summary: "Append the rows of other datasets, matching columns by NAME (never by position): keep all columns (union, missing where absent) or only the shared ones (intersection). Optionally add a column naming each row's source.",
    reference: 'pandas.concat([...], join="outer" | "inner")',
  },
  params: [
    { name: "others", type: "datasets", default: [], basic: true },
    { name: "columns", type: "enum", default: "union", choices: ["union", "intersection"], basic: true },
    { name: "sourceColumn", type: "string", default: null, nullable: true, doc: "Name of a column holding the source dataset id." },
  ],
  columns: null,
  kind: "stateless",
  beforeSplitOnly: true,
  async apply(ds, _c, p, _s, ctx) {
    const all = [ds, ...(p.others as string[]).map((id) => other(ctx, id))];
    if (all.length < 2) throw new Error("Choose at least one other dataset.");
    const names: string[] = [];
    const seen = new Set<string>();
    for (const d of all) for (const c of d.columns) if (!seen.has(c.meta.name)) (seen.add(c.meta.name), names.push(c.meta.name));
    const keep = p.columns === "union" ? names : names.filter((n) => all.every((d) => d.columns.some((c) => c.meta.name === n)));
    if (!keep.length) throw new Error("The datasets share no column.");
    const types = new Map<string, StoredColumnType>();
    for (const n of keep) {
      let t: StoredColumnType | null = null;
      for (const d of all) {
        const c = d.columns.find((x) => x.meta.name === n);
        if (c) t = t ? unify(t, c.meta.storedType, n) : c.meta.storedType;
      }
      types.set(n, t!);
    }
    const rowIds: string[] = [];
    all.forEach((d, k) => d.rowIds.forEach((id) => rowIds.push(k === 0 ? id : `${d.id}:${id}`)));
    const columns: ColumnData[] = keep.map((n) => {
      const t = types.get(n)!;
      const values: unknown[] = [];
      const valid: boolean[] = [];
      let meta = ds.columns.find((c) => c.meta.name === n)?.meta;
      for (const d of all) {
        const c = d.columns.find((x) => x.meta.name === n);
        meta ??= c?.meta;
        for (let i = 0; i < d.rowIds.length; i++) {
          if (c) {
            values.push(convertCell(c, i, t));
            valid.push(c.valid[i]!);
          } else {
            values.push(placeholder(t));
            valid.push(false);
          }
        }
      }
      const cats = t === "Categorical" ? [...new Set(values.filter((_, i) => valid[i]).map(String))] : undefined;
      const { categories: _c, ...m } = meta!;
      return { meta: { ...m, storedType: t, ...(cats ? { categories: cats } : {}) }, values: values as ColumnData["values"], valid };
    });
    if (p.sourceColumn) {
      const name = uniqueName(p.sourceColumn as string, keep);
      const src: string[] = [];
      all.forEach((d) => d.rowIds.forEach(() => src.push(d.id)));
      columns.push({ meta: { id: "concat:source", name, storedType: "Categorical", identifierLike: false, categories: all.map((d) => d.id) }, values: src, valid: src.map(() => true) });
    }
    return {
      dataset: await createDataset({ id: ds.id, columns, rowCount: rowIds.length, rowIds, parentFingerprint: ds.fingerprint, version: ds.version + 1 }),
      diagnostics: { rows: all.map((d) => [d.id, d.rowIds.length]) },
    };
  },
  schemaEffect: (schema) => ({ schema, warnings: ["Columns of the other datasets are known when the run reads them."] }),
  codegen: (_c, p) => [`df = pd.concat([df, ${(p.others as string[]).map((o) => `pd.read_csv(${py(`${o}.csv`)})`).join(", ")}], join=${py(p.columns === "union" ? "outer" : "inner")}, ignore_index=True)`],
};

// ── joins ────────────────────────────────────────────────────────────────

type JoinHow = "inner" | "left" | "right" | "full" | "semi" | "anti" | "cross";

const join: OperationSpec = {
  id: "join",
  version: 1,
  family: "combine",
  label: "Join with another dataset",
  doc: {
    summary: "Add columns of another dataset by matching key columns: inner, left, right, full, semi (keep matched rows), anti (keep unmatched rows) or cross. Checks key types, optionally the expected cardinality, and reports unmatched rows.",
    reference: "pandas.merge(how, left_on, right_on, validate, indicator) — semi/anti as isin filters",
    notes: "A missing key matches nothing, as in SQL (pandas.merge matches missing keys with each other). Row order: this dataset's rows in order (each followed by its matches), then unmatched rows of the other dataset (full); a right join follows the other dataset's order. pandas sorts the keys of a full join. After a split, a join may not add or repeat rows (use left / inner / semi / anti with a many-to-one key).",
  },
  params: [
    { name: "other", type: "dataset", default: "", basic: true },
    { name: "how", type: "enum", default: "left", choices: ["inner", "left", "right", "full", "semi", "anti", "cross"], basic: true },
    { name: "leftKeys", type: "list", items: "string", default: [], basic: true, doc: "Key column names in this dataset." },
    { name: "rightKeys", type: "list", items: "string", default: [], basic: true, doc: "Key column names in the other dataset (same order)." },
    { name: "validate", type: "enum", default: "none", choices: ["none", "one_to_one", "one_to_many", "many_to_one", "many_to_many"] },
    { name: "suffix", type: "string", default: "_right", doc: "Added to other-dataset column names that collide." },
  ],
  columns: null,
  kind: "stateless",
  async apply(ds, _c, p, _s, ctx) {
    const right = other(ctx, p.other);
    const how = p.how as JoinHow;
    const lk = (p.leftKeys as string[]).map((n) => ds.columns.find((c) => c.meta.name === n) ?? (() => { throw new Error(`Key "${n}" not in this dataset.`); })());
    const rk = (p.rightKeys as string[]).map((n) => right.columns.find((c) => c.meta.name === n) ?? (() => { throw new Error(`Key "${n}" not in "${right.id}".`); })());
    if (how !== "cross") {
      if (!lk.length || lk.length !== rk.length) throw new Error("Give the same number of key columns on both sides.");
      lk.forEach((c, j) => {
        if (family(c.meta.storedType) !== family(rk[j]!.meta.storedType)) {
          throw new Error(`Key types differ: "${c.meta.name}" is ${c.meta.storedType}, "${rk[j]!.meta.name}" is ${rk[j]!.meta.storedType}.`);
        }
      });
    }
    const index = new Map<string, number[]>();
    for (let r = 0; r < right.rowIds.length; r++) {
      const k = how === "cross" ? "" : rowKey(rk, r);
      if (k === null) continue;
      const l = index.get(k) ?? [];
      l.push(r);
      index.set(k, l);
    }
    const leftCount = new Map<string, number>();
    for (let i = 0; i < ds.rowIds.length; i++) {
      const k = how === "cross" ? "" : rowKey(lk, i);
      if (k !== null) leftCount.set(k, (leftCount.get(k) ?? 0) + 1);
    }
    const v = p.validate as string;
    if (v !== "none" && v !== "many_to_many" && how !== "cross") {
      if ((v === "one_to_one" || v === "one_to_many") && [...leftCount.values()].some((n) => n > 1)) throw new Error(`Validation ${v}: keys repeat in this dataset.`);
      if ((v === "one_to_one" || v === "many_to_one") && [...index.values()].some((l) => l.length > 1)) throw new Error(`Validation ${v}: keys repeat in "${right.id}".`);
    }
    // Output pairs (left row | null, right row | null)
    const pairs: Array<[number | null, number | null]> = [];
    const matchedRight = new Set<number>();
    let unmatchedLeft = 0;
    for (let i = 0; i < ds.rowIds.length; i++) {
      const k = how === "cross" ? "" : rowKey(lk, i);
      const hits = k === null ? [] : (index.get(k) ?? []);
      if (hits.length === 0) unmatchedLeft++;
      if (how === "semi") {
        if (hits.length) pairs.push([i, null]);
      } else if (how === "anti") {
        if (!hits.length) pairs.push([i, null]);
      } else if (hits.length) {
        for (const r of hits) {
          pairs.push([i, r]);
          matchedRight.add(r);
        }
      } else if (how === "left" || how === "full") pairs.push([i, null]);
    }
    if (how === "full") {
      for (let r = 0; r < right.rowIds.length; r++) if (!matchedRight.has(r)) pairs.push([null, r]);
    }
    if (how === "right") {
      // pandas order: by right row, each with its left matches in left order.
      const byLeft = new Map<string, number[]>();
      for (let i = 0; i < ds.rowIds.length; i++) {
        const k = rowKey(lk, i);
        if (k === null) continue;
        const l = byLeft.get(k) ?? [];
        l.push(i);
        byLeft.set(k, l);
      }
      pairs.length = 0;
      for (let r = 0; r < right.rowIds.length; r++) {
        const k = rowKey(rk, r);
        const hits = k === null ? [] : (byLeft.get(k) ?? []);
        if (hits.length) for (const l of hits) pairs.push([l, r]);
        else pairs.push([null, r]);
      }
    }
    const unmatchedRight = right.rowIds.length - matchedRight.size;
    const leftSeen = new Map<number, number>();
    for (const [l] of pairs) if (l !== null) leftSeen.set(l, (leftSeen.get(l) ?? 0) + 1);
    if (ctx.hasSplit && (how === "right" || how === "full" || how === "cross" || [...leftSeen.values()].some((n) => n > 1))) {
      throw new Error("After a split, a join must keep each row at most once: use left / inner / semi / anti with a many-to-one key, or join before the split.");
    }
    // Row ids
    const rep = new Map<number, number>();
    const rowIds = pairs.map(([l, r]) => {
      if (l === null) return `${right.id}:${right.rowIds[r!]}`;
      const k = (rep.get(l) ?? 0) + 1;
      rep.set(l, k);
      return k === 1 ? ds.rowIds[l]! : `${ds.rowIds[l]}#j${k}`;
    });
    // Columns: left columns, then right non-key columns (keys merged for full/right).
    const leftKeyNames = new Set(lk.map((c) => c.meta.name));
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    const cols: ColumnData[] = ds.columns.map((c) => {
      const kIdx = lk.indexOf(c);
      const values: unknown[] = [];
      const valid: boolean[] = [];
      for (const [l, r] of pairs) {
        if (l !== null) {
          values.push(c.values[l]);
          valid.push(c.valid[l]!);
        } else if (kIdx >= 0) {
          const rc = rk[kIdx]!;
          values.push(convertCell(rc, r!, c.meta.storedType === "Integer" && rc.meta.storedType === "Float" ? "Float" : c.meta.storedType));
          valid.push(rc.valid[r!]!);
        } else {
          values.push(placeholder(c.meta.storedType));
          valid.push(false);
        }
      }
      return { meta: c.meta, values: values as ColumnData["values"], valid };
    });
    if (how !== "semi" && how !== "anti") {
      const rightKeyIds = new Set(rk.map((c) => c.meta.id));
      for (const c of right.columns) {
        if (rightKeyIds.has(c.meta.id) && how !== "cross" && leftKeyNames.has(c.meta.name)) continue;
        const name = uniqueName(taken.has(c.meta.name) ? `${c.meta.name}${p.suffix}` : c.meta.name, taken);
        taken.add(name);
        const values = pairs.map(([, r]) => (r === null ? placeholder(c.meta.storedType) : c.values[r]));
        const valid = pairs.map(([, r]) => (r === null ? false : c.valid[r]!));
        cols.push({ meta: { ...c.meta, id: `join:${right.id}:${c.meta.id}`, name }, values: values as ColumnData["values"], valid });
      }
    }
    const warnings: string[] = [];
    if (how !== "cross" && unmatchedLeft) warnings.push(`${unmatchedLeft} row(s) of this dataset have no match in "${right.id}".`);
    if (how !== "cross" && unmatchedRight) warnings.push(`${unmatchedRight} row(s) of "${right.id}" match no row here.`);
    return {
      dataset: await createDataset({ id: ds.id, columns: cols, rowCount: rowIds.length, rowIds, parentFingerprint: ds.fingerprint, version: ds.version + 1 }),
      warnings,
      diagnostics: { unmatchedLeft, unmatchedRight, rowsOut: rowIds.length, otherFingerprint: right.fingerprint },
    };
  },
  schemaEffect: (schema: DatasetSchema) => ({ schema, warnings: ["Columns from the other dataset are known when the run reads it."] }),
  codegen: (_c, p) =>
    p.how === "semi" || p.how === "anti"
      ? [`_r = pd.read_csv(${py(`${p.other}.csv`)})`, `_m = df.set_index(${pyList(p.leftKeys as string[])}).index.isin(_r.set_index(${pyList(p.rightKeys as string[])}).index)`, `df = df[${p.how === "semi" ? "_m" : "~_m"}]`]
      : [`df = df.merge(pd.read_csv(${py(`${p.other}.csv`)}), how=${py(p.how === "full" ? "outer" : (p.how as string))}${p.how === "cross" ? "" : `, left_on=${pyList(p.leftKeys as string[])}, right_on=${pyList(p.rightKeys as string[])}`}${p.validate !== "none" ? `, validate=${py(p.validate as string)}` : ""}, suffixes=("", ${py(p.suffix as string)}))`],
};

// ── horizontal concatenation, set operations ─────────────────────────────

const concatColumns: OperationSpec = {
  id: "concat_columns",
  version: 1,
  family: "combine",
  label: "Add columns side by side",
  doc: { summary: "Add every column of another dataset with the same number of rows, aligned by row POSITION. Use a join to align by key.", reference: "pandas.concat([df, other], axis=1)" },
  params: [
    { name: "other", type: "dataset", default: "", basic: true },
    { name: "suffix", type: "string", default: "_right" },
  ],
  columns: null,
  kind: "stateless",
  async apply(ds, _c, p, _s, ctx) {
    const o = other(ctx, p.other);
    if (o.rowIds.length !== ds.rowIds.length) throw new Error(`Row counts differ (${ds.rowIds.length} vs ${o.rowIds.length}): use a join.`);
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    const extra = o.columns.map((c) => {
      const name = uniqueName(taken.has(c.meta.name) ? `${c.meta.name}${p.suffix}` : c.meta.name, taken);
      taken.add(name);
      return { ...c, meta: { ...c.meta, id: `cc:${o.id}:${c.meta.id}`, name } };
    });
    return { dataset: await createDataset({ id: ds.id, columns: [...ds.columns, ...extra], rowCount: ds.rowIds.length, rowIds: ds.rowIds, parentFingerprint: ds.fingerprint, version: ds.version + 1 }) };
  },
  schemaEffect: (schema) => ({ schema }),
  codegen: (_c, p) => [`df = pd.concat([df, pd.read_csv(${py(`${p.other}.csv`)})], axis=1)`],
};

const setOps: OperationSpec = {
  id: "row_set_operation",
  version: 1,
  family: "combine",
  label: "Row set operation",
  doc: { summary: "Compare whole rows with another dataset having the same column names: keep the union (distinct rows), the intersection, or the rows absent from the other dataset (difference)." },
  params: [
    { name: "other", type: "dataset", default: "", basic: true },
    { name: "operation", type: "enum", default: "difference", choices: ["union", "intersection", "difference"], basic: true },
  ],
  columns: null,
  kind: "stateless",
  beforeSplitOnly: true,
  async apply(ds, _c, p, _s, ctx) {
    const o = other(ctx, p.other);
    const names = ds.columns.map((c) => c.meta.name);
    const oc = names.map((n) => o.columns.find((c) => c.meta.name === n));
    if (oc.some((c) => !c) || o.columns.length !== names.length) throw new Error("Both datasets must have the same column names.");
    const oKeys = new Set(o.rowIds.map((_, i) => setRowKey(oc as ColumnData[], i)));
    const own = new Set<string>();
    const keep: number[] = [];
    for (let i = 0; i < ds.rowIds.length; i++) {
      const k = setRowKey(ds.columns, i);
      const inOther = oKeys.has(k);
      if (p.operation === "intersection" && !inOther) continue;
      if (p.operation === "difference" && inOther) continue;
      if (p.operation !== "difference" && own.has(k)) continue;
      own.add(k);
      keep.push(i);
    }
    const extra: number[] = [];
    if (p.operation === "union") {
      for (let i = 0; i < o.rowIds.length; i++) {
        const k = setRowKey(oc as ColumnData[], i);
        if (!own.has(k)) {
          own.add(k);
          extra.push(i);
        }
      }
    }
    const columns = ds.columns.map((c, j) => {
      const occ = oc[j]!;
      const t = unify(c.meta.storedType, occ.meta.storedType, c.meta.name);
      return {
        meta: { ...c.meta, storedType: t },
        values: [...keep.map((i) => convertCell(c, i, t)), ...extra.map((i) => convertCell(occ, i, t))] as ColumnData["values"],
        valid: [...keep.map((i) => c.valid[i]!), ...extra.map((i) => occ.valid[i]!)],
      };
    });
    const rowIds = [...keep.map((i) => ds.rowIds[i]!), ...extra.map((i) => `${o.id}:${o.rowIds[i]}`)];
    return { dataset: await createDataset({ id: ds.id, columns, rowCount: rowIds.length, rowIds, parentFingerprint: ds.fingerprint, version: ds.version + 1 }) };
  },
  schemaEffect: (schema) => ({ schema }),
};

/** Schema comparison report (not a transformation). */
export function compareSchemas(a: CanonicalDataset, b: CanonicalDataset): {
  onlyInA: string[];
  onlyInB: string[];
  typeDifferences: Array<{ name: string; a: StoredColumnType; b: StoredColumnType }>;
  categoryDifferences: Array<{ name: string; onlyInA: string[]; onlyInB: string[] }>;
} {
  const an = new Map(a.columns.map((c) => [c.meta.name, c]));
  const bn = new Map(b.columns.map((c) => [c.meta.name, c]));
  const typeDifferences: Array<{ name: string; a: StoredColumnType; b: StoredColumnType }> = [];
  const categoryDifferences: Array<{ name: string; onlyInA: string[]; onlyInB: string[] }> = [];
  for (const [n, ca] of an) {
    const cb = bn.get(n);
    if (!cb) continue;
    if (ca.meta.storedType !== cb.meta.storedType) typeDifferences.push({ name: n, a: ca.meta.storedType, b: cb.meta.storedType });
    if (ca.meta.categories && cb.meta.categories) {
      const sa = new Set(ca.meta.categories);
      const sb = new Set(cb.meta.categories);
      const oa = [...sa].filter((x) => !sb.has(x));
      const ob = [...sb].filter((x) => !sa.has(x));
      if (oa.length || ob.length) categoryDifferences.push({ name: n, onlyInA: oa, onlyInB: ob });
    }
  }
  return {
    onlyInA: [...an.keys()].filter((n) => !bn.has(n)),
    onlyInB: [...bn.keys()].filter((n) => !an.has(n)),
    typeDifferences,
    categoryDifferences,
  };
}

export const combineOps: OperationSpec[] = [concatRows, join, concatColumns, setOps];
