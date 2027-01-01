/** Helpers shared by operation implementations (no numerics here — those stay in Wasm). */
import { alloc } from "../../engine/memory";
import { createDataset } from "../../dataset/canonical";
import type { CanonicalDataset, ColumnData, ColumnMeta, StoredColumnType } from "../../dataset/types";
import type { ColumnSchema, DatasetSchema } from "../schema";

export class OpError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "OpError";
  }
}

const EXACT_INT = 2 ** 53;

/** Numeric view of a column (Integer/Float/Boolean); missing → value 0, valid false. */
export function numericOf(col: ColumnData): { values: number[]; valid: boolean[] } {
  const t = col.meta.storedType;
  if (t !== "Float" && t !== "Integer" && t !== "Boolean") {
    throw new OpError(`Column "${col.meta.name}" is ${t}, not numeric.`);
  }
  const values: number[] = new Array(col.values.length);
  for (let i = 0; i < col.values.length; i++) {
    if (!col.valid[i]) {
      values[i] = 0;
      continue;
    }
    const v = col.values[i];
    if (typeof v === "bigint") {
      if (v > BigInt(EXACT_INT) || v < -BigInt(EXACT_INT)) {
        throw new OpError(`Integer column "${col.meta.name}" exceeds the exact float range.`);
      }
      values[i] = Number(v);
    } else if (typeof v === "boolean") values[i] = v ? 1 : 0;
    else values[i] = v as number;
  }
  return { values, valid: [...col.valid] };
}

export function gather<T>(arr: readonly T[], rows: readonly number[]): T[] {
  return rows.map((i) => arr[i]!);
}

/** What tells the cells apart, as text: a time by its instant (`cellText` gives the text to show); missing → "". */
export function stringsOf(col: ColumnData): string[] {
  return col.values.map((v, i) => {
    if (!col.valid[i]) return "";
    if (typeof v === "bigint") return v.toString();
    if (typeof v === "object" && v !== null) return String((v as { epochMs: number }).epochMs);
    return String(v);
  });
}

/** Row indices of each group of a column, in order (no column: one group). The rows without a value make a group. */
export function groupSlices(ds: CanonicalDataset, groupBy: unknown): number[][] {
  const all = ds.rowIds.map((_, i) => i);
  if (!groupBy) return [all];
  const g = columnOf(ds, groupBy);
  if (!g) throw new Error(`Group column "${String(groupBy)}" not found.`);
  const keys = stringsOf(g);
  const m = new Map<string, number[]>();
  for (const i of all) {
    const k = g.valid[i] ? `v${keys[i]}` : "\u0000";
    const l = m.get(k) ?? [];
    l.push(i);
    m.set(k, l);
  }
  return [...m.values()];
}

export function floatColumn(meta: ColumnMeta, values: number[], valid: boolean[]): ColumnData {
  const { categories: _c, numericAffix: _a, inferenceLabel: _i, ...rest } = meta;
  return { meta: { ...rest, storedType: "Float", inferenceLabel: "Numeric" }, values, valid };
}

export function newColumn(
  id: string,
  name: string,
  type: StoredColumnType,
  values: ColumnData["values"],
  valid: boolean[],
  categories?: string[],
): ColumnData {
  return {
    meta: { id, name, storedType: type, identifierLike: false, ...(categories ? { categories } : {}) },
    values,
    valid,
  };
}

/** The column a parameter names: by its id first, because a user's column can be named like an id. */
export function columnOf(ds: { columns: ColumnData[] }, ref: unknown): ColumnData | undefined {
  return ds.columns.find((c) => c.meta.id === ref) ?? ds.columns.find((c) => c.meta.name === ref);
}

/** Deterministic id for a column derived from `baseId` (same on validation and run). */
export function derivedId(baseId: string, suffix: string): string {
  return `${baseId}~${suffix}`;
}

/** `base`, or `base_2`, `base_3`… — unique among `taken` (names are case-sensitive). */
export function uniqueName(base: string, taken: Iterable<string>): string {
  const set = new Set(taken);
  if (!set.has(base)) return base;
  for (let k = 2; ; k++) if (!set.has(`${base}_${k}`)) return `${base}_${k}`;
}

/** An id that no other column has (the name of a new column is unique). */
function freeId(id: string, name: string, taken: ReadonlySet<string>): string {
  return taken.has(id) ? `${id}:${name}` : id;
}

export interface Rebuild {
  /** Replace these columns (by id) with new data. */
  replace?: Map<string, ColumnData>;
  /** Insert these columns right after the given column id ("" = at the end). */
  insertAfter?: Map<string, ColumnData[]>;
  /** Remove these column ids. */
  remove?: Set<string>;
  /** Keep only these row indices (in this order). */
  rows?: number[];
}

/** New version of `ds` (id kept, version + 1, parent fingerprint, row ids preserved). */
export async function rebuild(ds: CanonicalDataset, r: Rebuild): Promise<CanonicalDataset> {
  const cols: ColumnData[] = [];
  for (const c of ds.columns) {
    if (!r.remove?.has(c.meta.id)) cols.push(r.replace?.get(c.meta.id) ?? c);
    for (const extra of r.insertAfter?.get(c.meta.id) ?? []) cols.push(extra);
  }
  for (const extra of r.insertAfter?.get("") ?? []) cols.push(extra);
  // The same operation used twice on a column (two words searched in a text, two groups) makes two columns.
  const added = new Set([...(r.insertAfter?.values() ?? [])].flat());
  const taken = new Set(cols.filter((c) => !added.has(c)).map((c) => c.meta.id));
  cols.forEach((c, i) => {
    if (!added.has(c)) return;
    const id = freeId(c.meta.id, c.meta.name, taken);
    if (id !== c.meta.id) cols[i] = { ...c, meta: { ...c.meta, id } };
    taken.add(id);
  });
  const ids = new Set<string>();
  const names = new Set<string>();
  for (const c of cols) {
    if (ids.has(c.meta.id)) throw new OpError(`Duplicate column id ${c.meta.id}`);
    if (names.has(c.meta.name)) throw new OpError(`Duplicate column name "${c.meta.name}"`);
    ids.add(c.meta.id);
    names.add(c.meta.name);
  }
  let columns = cols;
  let rowIds = ds.rowIds;
  let provenance = ds.rowProvenance;
  if (r.rows) {
    const keep = r.rows;
    columns = cols.map((c) => ({
      meta: c.meta,
      valid: keep.map((i) => c.valid[i]!),
      values: keep.map((i) => c.values[i]!) as ColumnData["values"],
    }));
    rowIds = keep.map((i) => ds.rowIds[i]!);
    provenance = ds.rowProvenance ? keep.map((i) => ds.rowProvenance![i]!) : undefined;
  }
  return createDataset({
    id: ds.id,
    columns,
    rowCount: rowIds.length,
    parentFingerprint: ds.fingerprint,
    version: ds.version + 1,
    rowIds,
    ...(provenance ? { rowProvenance: provenance } : {}),
  });
}

// ── schema helpers (mirror rebuild without data) ───────────────────────────

export function schemaReplaceType(schema: DatasetSchema, ids: Iterable<string>, type: StoredColumnType): DatasetSchema {
  const set = new Set(ids);
  return {
    ...schema,
    columns: schema.columns.map((c) => {
      if (!set.has(c.id)) return c;
      const { categories: _c, ...rest } = c;
      return { ...rest, type };
    }),
  };
}

export function schemaInsertAfter(schema: DatasetSchema, after: string, cols: ColumnSchema[]): DatasetSchema {
  const taken = new Set(schema.columns.map((c) => c.id));
  cols = cols.map((c) => ({ ...c, id: freeId(c.id, c.name, taken) }));
  const out: ColumnSchema[] = [];
  let placed = false;
  for (const c of schema.columns) {
    out.push(c);
    if (c.id === after) {
      out.push(...cols);
      placed = true;
    }
  }
  if (!placed) out.push(...cols);
  return { ...schema, columns: out };
}

export function schemaRemove(schema: DatasetSchema, ids: Iterable<string>): DatasetSchema {
  const set = new Set(ids);
  return { ...schema, columns: schema.columns.filter((c) => !set.has(c.id)) };
}

/** Values (valid entries only) sorted ascending through the Wasm argsort. */
export function sortedValid(exports: import("../../engine/types").EngineExports, values: number[], valid: boolean[]): number[] {
  const v = values.filter((_, i) => valid[i]);
  if (v.length === 0) return [];
  const mem = exports;
  const ptr = allocF64(mem, v);
  const idx = alloc(mem, v.length * 4);
  const rc = mem.argsort(ptr, v.length, idx);
  if (rc !== 0) throw new OpError(`argsort failed (${rc})`);
  const order = new Int32Array(mem.memory.buffer, idx, v.length);
  return Array.from(order, (i) => v[i]!);
}

function allocF64(exports: import("../../engine/types").EngineExports, v: number[]): number {
  const ptr = alloc(exports, v.length * 8);
  new Float64Array(exports.memory.buffer, ptr, v.length).set(v);
  return ptr;
}
