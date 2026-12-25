/**
 * Data-table model (UI plan U4.3): cell text, display-only filtering and sorting (an index
 * permutation — the dataset is never changed), per-column statistics. Numeric order and statistics
 * come from Wasm; text order uses the browser's collation (display only).
 */
import type { CanonicalDataset, ColumnData, DatetimeValue } from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import { argsortWasm } from "../../engine/chart-stats-api";
import { apiMax, apiMean, apiMin } from "../../preprocessing/ops/agg-wasm";

export const MISSING_TEXT = "—";

export { datetimeText } from "../../dataset/datetime-text";
import { datetimeText } from "../../dataset/datetime-text";

export function cellText(col: ColumnData, row: number): string {
  if (!col.valid[row]) return MISSING_TEXT;
  const v = col.values[row];
  if (col.meta.storedType === "Datetime") return datetimeText(v as DatetimeValue);
  if (typeof v === "bigint") return v.toString();
  if (typeof v === "boolean") return v ? "true" : "false";
  return String(v);
}

function numericValue(col: ColumnData, row: number): number | null {
  if (!col.valid[row]) return null;
  const v = col.values[row];
  if (typeof v === "number") return v;
  if (typeof v === "bigint") return Number(v);
  if (typeof v === "boolean") return v ? 1 : 0;
  if (col.meta.storedType === "Datetime") return (v as DatetimeValue).epochMs;
  return null;
}

export function isNumericColumn(col: ColumnData): boolean {
  return col.meta.storedType === "Integer" || col.meta.storedType === "Float";
}

/**
 * Column filter. Numeric columns accept `>3`, `>=3`, `<3`, `<=3`, `=3`, `!=3` or a range `1..5`;
 * every column accepts text (case-insensitive "contains"); `missing` / `!missing` filter missing cells.
 */
export function filterMatcher(col: ColumnData, query: string): (row: number) => boolean {
  const q = query.trim();
  if (!q) return () => true;
  if (q === "missing") return (r) => !col.valid[r];
  if (q === "!missing") return (r) => !!col.valid[r];
  if (isNumericColumn(col) || col.meta.storedType === "Datetime") {
    const range = /^(-?[\d.eE+]+)\s*\.\.\s*(-?[\d.eE+]+)$/.exec(q);
    if (range) {
      const lo = Number(range[1]);
      const hi = Number(range[2]);
      if (Number.isFinite(lo) && Number.isFinite(hi))
        return (r) => {
          const v = numericValue(col, r);
          return v !== null && v >= lo && v <= hi;
        };
    }
    const cmp = /^(>=|<=|!=|>|<|=)\s*(-?[\d.eE+]+)$/.exec(q);
    if (cmp && isNumericColumn(col)) {
      const x = Number(cmp[2]);
      if (Number.isFinite(x)) {
        const op = cmp[1];
        return (r) => {
          const v = numericValue(col, r);
          if (v === null) return false;
          return op === ">" ? v > x : op === ">=" ? v >= x : op === "<" ? v < x : op === "<=" ? v <= x : op === "=" ? v === x : v !== x;
        };
      }
    }
  }
  const needle = q.toLocaleLowerCase();
  return (r) => cellText(col, r).toLocaleLowerCase().includes(needle);
}

export interface ViewSpec {
  search: string;
  filters: Record<string, string>;
  sort: { column: string; dir: "asc" | "desc" } | null;
  visible: string[];
}

const collator = typeof Intl !== "undefined" ? new Intl.Collator(undefined, { numeric: true, sensitivity: "base" }) : null;

/** Row indices to display, in display order. Missing values sort last in both directions. */
export function viewRows(ds: CanonicalDataset, ex: EngineExports | null, spec: ViewSpec): number[] {
  const n = ds.rowIds.length;
  const byId = new Map(ds.columns.map((c) => [c.meta.id, c]));
  const matchers: Array<(r: number) => boolean> = [];
  for (const [id, q] of Object.entries(spec.filters)) {
    const c = byId.get(id);
    if (c && q.trim()) matchers.push(filterMatcher(c, q));
  }
  const s = spec.search.trim().toLocaleLowerCase();
  const searchCols = spec.visible.map((id) => byId.get(id)).filter((c): c is ColumnData => !!c);
  let rows: number[] = [];
  for (let r = 0; r < n; r++) {
    if (!matchers.every((m) => m(r))) continue;
    if (s && !ds.rowIds[r]!.toLocaleLowerCase().includes(s) && !searchCols.some((c) => cellText(c, r).toLocaleLowerCase().includes(s))) continue;
    rows.push(r);
  }
  const sort = spec.sort;
  const col = sort ? byId.get(sort.column) : undefined;
  if (!sort || !col) return rows;
  const present = rows.filter((r) => col.valid[r]);
  const missing = rows.filter((r) => !col.valid[r]);
  let ordered: number[];
  const numeric = isNumericColumn(col) || col.meta.storedType === "Datetime" || col.meta.storedType === "Boolean";
  if (numeric && ex) {
    const keys = present.map((r) => numericValue(col, r)!);
    ordered = argsortWasm(ex, keys).map((i) => present[i]!);
  } else if (numeric) {
    ordered = [...present].sort((a, b) => numericValue(col, a)! - numericValue(col, b)!);
  } else {
    const keys = new Map(present.map((r) => [r, cellText(col, r)]));
    ordered = [...present].sort((a, b) => (collator ? collator.compare(keys.get(a)!, keys.get(b)!) : keys.get(a)! < keys.get(b)! ? -1 : 1) || a - b);
  }
  if (sort.dir === "desc") ordered.reverse();
  rows = [...ordered, ...missing];
  return rows;
}

export interface ColumnStats {
  type: string;
  count: number;
  missing: number;
  distinct?: number;
  min?: number;
  max?: number;
  mean?: number;
}

/** Statistics shown on header hover (Wasm for the numeric ones). */
export function columnStats(col: ColumnData, ex: EngineExports | null): ColumnStats {
  const n = col.valid.length;
  let missing = 0;
  for (const v of col.valid) if (!v) missing++;
  const out: ColumnStats = { type: col.meta.storedType, count: n, missing };
  if (isNumericColumn(col) && ex) {
    const vals: number[] = [];
    for (let r = 0; r < n; r++) {
      const v = numericValue(col, r);
      if (v !== null && Number.isFinite(v)) vals.push(v);
    }
    if (vals.length) {
      out.min = apiMin(ex, vals);
      out.max = apiMax(ex, vals);
      out.mean = apiMean(ex, vals);
    }
  } else {
    const seen = new Set<string>();
    for (let r = 0; r < n; r++) if (col.valid[r]) seen.add(cellText(col, r));
    out.distinct = seen.size;
  }
  return out;
}
