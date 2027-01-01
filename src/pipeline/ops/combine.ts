/**
 * Combining datasets. The other datasets are read from ctx.datasets (by id). Row ids are preserved when a
 * row appears once, so partitions and lineage stay valid.
 */
import { createDataset } from "../../dataset/canonical";
import type { CanonicalDataset, ColumnData, StoredColumnType } from "../../dataset/types";
import { isLong } from "../../dataset/types";
import type { OperationSpec, OpContext } from "../spec";
import type { DatasetSchema } from "../schema";
import { SINGLE_COLUMN_ROLES, type Role } from "../../dataset/roles";
import { meaningOf, trainedColumn } from "../conform";
import { uniqueName } from "./util";

function other(ctx: OpContext, id: unknown): CanonicalDataset {
  const d = ctx.datasets.get(String(id));
  if (!d) throw new Error(`Dataset "${String(id)}" was not given to this run.`);
  // Under its own id in this run: two datasets made from rows have the same one, and each has its roles and its name.
  return { ...d, id: String(id) };
}

/** The special roles (weight, group…) of columns that come from another dataset, for the columns they become here. */
function rolesFrom(ctx: OpContext, from: ReadonlyArray<{ dataset: string; column: string; here: string }>): Record<string, Role> {
  const out: Record<string, Role> = {};
  const taken = new Set(Object.values(ctx.roles));
  for (const f of from) {
    const role = ctx.otherRoles?.get(f.dataset)?.[f.column];
    if (!role || role === "feature" || (SINGLE_COLUMN_ROLES.has(role) && taken.has(role))) continue;
    out[f.here] = role;
    taken.add(role);
  }
  return out;
}

const NUM: ReadonlySet<StoredColumnType> = new Set(["Integer", "Float", "Boolean"]);
const TXT: ReadonlySet<StoredColumnType> = new Set(["Categorical", "Text"]);

function family(t: StoredColumnType): string {
  return NUM.has(t) ? "number" : TXT.has(t) ? "text" : t;
}

/** Cell key for matching: numbers compare by value whatever the integer/float storage, and a whole number keeps all its digits. */
function keyOf(c: ColumnData, i: number): string | null {
  if (!c.valid[i]) return null;
  const v = c.values[i];
  if (typeof v === "bigint") return `n${v}`;
  if (typeof v === "number") return `n${Number.isInteger(v) ? BigInt(v) : v}`;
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

/** Union of two column types for stacking (Integer + Float → Float). */
function unify(a: StoredColumnType, b: StoredColumnType, name: string): StoredColumnType {
  if (a === b) return a;
  if (NUM.has(a) && NUM.has(b)) return "Float";
  if (TXT.has(a) && TXT.has(b)) return "Text";
  throw new Error(`Column "${name}" is ${a} in one dataset and ${b} in the other.`);
}

function convertCell(c: ColumnData, i: number, to: StoredColumnType): unknown {
  const v = c.values[i];
  if (to === "Float" && typeof v === "bigint") {
    if (isLong(v)) throw new Error(`Column "${c.meta.name}" holds whole numbers of more than 15 digits in one dataset, and decimal numbers in the other: together, they would be rounded. Cast both columns to Text.`);
    return Number(v);
  }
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
    { name: "sourceColumn", type: "string", default: null, nullable: true, doc: "The name of a new column that says which dataset each row comes from. null: no such column." },
  ],
  columns: null,
  kind: "stateless",
  beforeSplitOnly: true,
  async apply(ds, _c, p, _s, ctx) {
    const others = p.others as string[];
    const all = [ds, ...others.map((id) => other(ctx, id))];
    if (all.length < 2) throw new Error("Choose at least one other dataset.");
    const nameOf = (k: number) => ctx.names?.get(k === 0 ? "" : others[k - 1]!) ?? all[k]!.id;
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
    // The same column in kg and in lb, or its hours in two time zones: one column cannot hold both.
    const warnings: string[] = [];
    const firstWith = new Map<string, number>();
    all.forEach((d, k) => d.columns.forEach((c) => keep.includes(c.meta.name) && c.valid.some(Boolean) && !firstWith.has(c.meta.name) && firstWith.set(c.meta.name, k)));
    for (let k = 1; k < all.length; k++) {
      for (let j = 0; j < k; j++) {
        const m = meaningOf(all[j]!.columns.filter((c) => firstWith.get(c.meta.name) === j).map(trainedColumn), all[k]!, () => true, `in “${nameOf(j)}”`, `in “${nameOf(k)}”`);
        if (m.errors.length) throw new Error(m.errors.join(" "));
        warnings.push(...m.warnings);
      }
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
      // Two files number their columns alike: a column that the first one doesn't have gets an id of its own.
      const id = ds.columns.some((c) => c.meta.name === n) ? m.id : `concat:${n}`;
      return { meta: { ...m, id, storedType: t, ...(cats ? { categories: cats } : {}) }, values: values as ColumnData["values"], valid };
    });
    if (p.sourceColumn) {
      const name = uniqueName(p.sourceColumn as string, keep);
      const src: string[] = [];
      const labels: string[] = [];
      for (const k of all.keys()) {
        const base = nameOf(k);
        let name = base;
        for (let k = 2; labels.includes(name); k++) name = `${base} (${k})`;
        labels.push(name);
      }
      all.forEach((d, k) => d.rowIds.forEach(() => src.push(labels[k]!)));
      columns.push({ meta: { id: `concat:~${name}`, name, storedType: "Categorical", identifierLike: false, categories: labels }, values: src, valid: src.map(() => true) });
    }
    const mine = new Set(ds.columns.map((c) => c.meta.name));
    return {
      dataset: await createDataset({ id: ds.id, columns, rowCount: rowIds.length, rowIds, parentFingerprint: ds.fingerprint, version: ds.version + 1 }),
      warnings,
      roles: rolesFrom(ctx, all.slice(1).flatMap((d) => d.columns.filter((c) => !mine.has(c.meta.name) && keep.includes(c.meta.name)).map((c) => ({ dataset: d.id, column: c.meta.id, here: `concat:${c.meta.name}` })))),
      diagnostics: { rows: all.map((d) => [d.id, d.rowIds.length]) },
    };
  },
  schemaEffect: (schema) => ({ schema: { ...schema, open: true }, warnings: ["Columns of the other datasets are known when the run reads them."] }),
};

// ── joins ────────────────────────────────────────────────────────────────

type JoinHow = "inner" | "left" | "right" | "full" | "semi" | "anti" | "cross";

const join: OperationSpec = {
  id: "join",
  version: 1,
  family: "combine",
  label: "Join with another dataset",
  doc: {
    summary: "Add the columns of another dataset to the rows with the same key. By default (how: \"left\") the rows of this dataset all stay, and those found only in the other one are left out: how: \"full\" keeps the rows of both, \"inner\" only those found in both. A key that appears twice in the other dataset gives two rows.",
    reference: "pandas.merge(how, left_on, right_on, validate, indicator) — semi/anti as isin filters",
    notes: "A missing key matches nothing, as in SQL (pandas.merge matches missing keys with each other). Row order: this dataset's rows in order (each followed by its matches), then unmatched rows of the other dataset (full); a right join follows the other dataset's order. pandas sorts the keys of a full join. After a split, a join may not add or repeat rows (use left / inner / semi / anti with a many-to-one key).",
  },
  params: [
    { name: "other", type: "dataset", default: "", basic: true },
    { name: "how", type: "enum", default: "left", choices: ["inner", "left", "right", "full", "semi", "anti", "cross"], basic: true },
    { name: "leftKeys", type: "list", items: "string", default: [], basic: true, doc: "The columns of this dataset that hold the key." },
    { name: "rightKeys", type: "list", items: "string", default: [], basic: true, doc: "The columns of the other dataset that hold the key, in the same order." },
    { name: "validate", type: "enum", default: "none", choices: ["none", "one_to_one", "one_to_many", "many_to_one", "many_to_many"] },
    { name: "suffix", type: "string", default: "_right", doc: "Added to the name of a column of the other dataset when this one has the same name." },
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
    const rightName = ctx.names?.get(right.id) ?? right.id;
    if (how !== "cross" && unmatchedLeft) warnings.push(`${unmatchedLeft} row(s) of this dataset have no match in "${rightName}".`);
    if (how !== "cross" && unmatchedRight) warnings.push(`${unmatchedRight} row(s) of "${rightName}" match no row here.`);
    return {
      dataset: await createDataset({ id: ds.id, columns: cols, rowCount: rowIds.length, rowIds, parentFingerprint: ds.fingerprint, version: ds.version + 1 }),
      warnings,
      roles: rolesFrom(ctx, right.columns.map((c) => ({ dataset: right.id, column: c.meta.id, here: `join:${right.id}:${c.meta.id}` }))),
      diagnostics: { unmatchedLeft, unmatchedRight, rowsOut: rowIds.length, otherFingerprint: right.fingerprint },
    };
  },
  schemaEffect: (schema: DatasetSchema) => ({ schema: { ...schema, open: true }, warnings: ["Columns from the other dataset are known when the run reads it."] }),
};

export const combineOps: OperationSpec[] = [concatRows, join];
