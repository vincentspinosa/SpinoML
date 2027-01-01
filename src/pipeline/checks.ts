/**
 * Checks attached to the executor.
 * - After a split: identical rows, shared groups or ids across partitions.
 * - Before evaluation, target leakage: |r| ≈ 1 or an exact mapping to the target, features whose lineage
 *   includes the target, identifier-like columns used as features.
 */
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { pearsonTest } from "../engine/stats-api";
import type { RoleMap } from "../dataset/roles";
import type { Partitions } from "./spec";

export interface CheckFinding {
  id:
    | "contamination_rows"
    | "contamination_groups"
    | "contamination_ids"
    | "leak_correlation"
    | "leak_mapping"
    | "leak_lineage"
    | "leak_id_like"
    | "row_order";
  severity: "error" | "warning" | "info";
  message: string;
  columns?: string[];
  details?: Record<string, unknown>;
}

export const LEAK_CORRELATION_THRESHOLD = 0.99;

/**
 * What the caller must read: one message for each kind of finding and column (each fold finds the same thing, with its
 * own count: the largest one is said). A strong correlation alone is not a mistake: only an almost exact one is said.
 */
export function checkMessages(checks: readonly CheckFinding[]): string[] {
  const size = (c: CheckFinding) => Number(c.details?.rows ?? c.details?.shared ?? 0);
  const worst = new Map<string, CheckFinding>();
  for (const c of checks) {
    if (c.severity === "info" || c.id === "leak_id_like" || (c.id === "leak_correlation" && Math.abs(Number(c.details?.r)) < 0.999)) continue;
    const key = [c.id, ...(c.columns ?? [])].join("|");
    const known = worst.get(key);
    if (!known || size(c) > size(known)) worst.set(key, c);
  }
  return [...worst.values()].map((c) => c.message);
}

/** The column that gives the order of the rows: the one with the role "time", the protocol's, or the only date. */
export function timeOf(ds: CanonicalDataset, roles: RoleMap, given?: string | null): ColumnData | null {
  const dates = ds.columns.filter((c) => c.meta.storedType === "Date" || c.meta.storedType === "Datetime");
  return ds.columns.find((c) => c.meta.id === given) ?? ds.columns.find((c) => roles[c.meta.id] === "time") ?? (dates.length === 1 ? dates[0]! : null);
}

/** The rows go back in time (inside each group, with `group`): a step that reads the row before would read another one. */
export function outOfOrder(time: ColumnData, group: ColumnData | null): boolean {
  const last = new Map<string, number | bigint | string>();
  return time.valid.some((ok, i) => {
    if (!ok) return false;
    const v = time.values[i]!;
    const at = typeof v === "object" ? v.epochMs : typeof v === "boolean" ? Number(v) : v;
    const g = group ? cellKey(group, i) : "";
    const before = last.get(g);
    last.set(g, at);
    return before !== undefined && at < before;
  });
}

function cellKey(col: ColumnData, i: number): string {
  if (!col.valid[i]) return "\u0000NA";
  const v = col.values[i];
  if (typeof v === "bigint") return `i${v}`;
  if (typeof v === "object" && v !== null) return `d${JSON.stringify(v)}`;
  return `${typeof v}${String(v)}`;
}

/** The value of a cell that is present, as a key of a Map: two cells have the same one exactly when they have the same `cellKey`. */
const valueKey = (col: ColumnData, i: number): unknown => {
  const v = col.values[i];
  return typeof v === "object" ? cellKey(col, i) : v;
};

function partitionOfRow(p: Partitions): Map<string, string> {
  const m = new Map<string, string>();
  for (const [name, ids] of Object.entries(p.rowIds)) for (const id of ids) m.set(id, name);
  return m;
}

/** The same rows in two parts: run right after the split step. */
export function contaminationCheck(ds: CanonicalDataset, roles: RoleMap, p: Partitions): CheckFinding[] {
  const out: CheckFinding[] = [];
  const part = partitionOfRow(p);
  const fit = p.fitPartition;
  const rowsOf = (name: string) => ds.rowIds.map((id, i) => (part.get(id) === name ? i : -1)).filter((i) => i >= 0);
  const fitRows = rowsOf(fit);
  const others = p.names.filter((n) => n !== fit);

  // Identical content (every column except id / exclude roles).
  const contentCols = ds.columns.filter((c) => roles[c.meta.id] !== "id" && roles[c.meta.id] !== "exclude");
  if (contentCols.length) {
    const keyOf = (cols: readonly ColumnData[]) => (i: number) => cols.map((c) => cellKey(c, i)).join("\u0001");
    const key = keyOf(contentCols);
    // Most rows differ by their first decimal numbers: the other columns are read only for the rows that have the same ones.
    const isFloat = (c: ColumnData) => Number(c.meta.storedType === "Float");
    const start = keyOf([...contentCols].sort((a, b) => isFloat(b) - isFloat(a)).slice(0, 3));
    const fitStarts = fitRows.map(start);
    const trainStarts = new Set(fitStarts);
    for (const name of others) {
      const alike = rowsOf(name).filter((i) => trainStarts.has(start(i)));
      const starts = new Set(alike.map(start));
      const trainKeys = new Set(fitRows.filter((_, k) => starts.has(fitStarts[k]!)).map(key));
      const dup = alike.filter((i) => trainKeys.has(key(i))).length;
      if (dup > 0) {
        out.push({
          id: "contamination_rows",
          severity: "warning",
          message: `${dup} row(s) of "${name}" are identical to training rows: scores on "${name}" will be optimistic. Remove duplicates before the split.`,
          details: { partition: name, rows: dup },
        });
      }
    }
  }
  for (const role of ["group", "id"] as const) {
    const col = ds.columns.find((c) => roles[c.meta.id] === role);
    if (!col) continue;
    const trainVals = new Set(fitRows.filter((i) => col.valid[i]).map((i) => cellKey(col, i)));
    for (const name of others) {
      const shared = new Set(rowsOf(name).filter((i) => col.valid[i] && trainVals.has(cellKey(col, i))).map((i) => cellKey(col, i)));
      if (shared.size) {
        out.push({
          id: role === "group" ? "contamination_groups" : "contamination_ids",
          severity: role === "group" ? "error" : "warning",
          message:
            role === "group"
              ? `${shared.size} group(s) of "${col.meta.name}" appear in both training and "${name}": use a group split.`
              : `${shared.size} id value(s) of "${col.meta.name}" appear in both training and "${name}" (repeated entities).`,
          columns: [col.meta.id],
          details: { partition: name, shared: shared.size },
        });
      }
    }
  }
  return out;
}

function numeric(col: ColumnData): number[] | null {
  const t = col.meta.storedType;
  if (t !== "Float" && t !== "Integer" && t !== "Boolean") return null;
  return col.values.map((v) => (typeof v === "bigint" ? Number(v) : typeof v === "boolean" ? (v ? 1 : 0) : (v as number)));
}

/** Target-leakage warnings on the pipeline output. */
export function leakageWarnings(
  exports: EngineExports,
  ds: CanonicalDataset,
  roles: RoleMap,
  lineage: Record<string, string[]>,
  partitions: Partitions | null,
  past: ReadonlySet<string> = new Set(),
): CheckFinding[] {
  const out: CheckFinding[] = [];
  const targets = ds.columns.filter((c) => roles[c.meta.id] === "target");
  const features = ds.columns.filter((c) => (roles[c.meta.id] ?? "feature") === "feature");
  for (const f of features) {
    if (f.meta.identifierLike) {
      out.push({
        id: "leak_id_like",
        severity: "warning",
        message: `"${f.meta.name}" looks like an identifier but is used as a feature: set its role to id if it carries no information.`,
        columns: [f.meta.id],
      });
    }
  }
  if (!targets.length) return out;
  // Statistics on the training rows when a split exists (what a model would see).
  let rows = ds.rowIds.map((_, i) => i);
  if (partitions) {
    const train = new Set(partitions.rowIds[partitions.fitPartition] ?? []);
    rows = rows.filter((i) => train.has(ds.rowIds[i]!));
  }
  for (const t of targets) {
    const tn = numeric(t);
    for (const f of features) {
      if (!past.has(f.meta.id) && (lineage[f.meta.id] ?? []).includes(t.meta.id)) {
        out.push({
          id: "leak_lineage",
          severity: "error",
          message: `Feature "${f.meta.name}" was computed from the target "${t.meta.name}".`,
          columns: [f.meta.id, t.meta.id],
        });
        continue;
      }
      const both = rows.filter((i) => f.valid[i] && t.valid[i]);
      if (both.length < 3) continue;
      const fn = numeric(f);
      if (fn && tn) {
        try {
          const r = pearsonTest(exports, both.map((i) => fn[i]!), both.map((i) => tn[i]!));
          if (Math.abs(r.coefficient) >= LEAK_CORRELATION_THRESHOLD) {
            out.push({
              id: "leak_correlation",
              severity: "warning",
              message: `"${f.meta.name}" has |r| = ${Math.abs(r.coefficient).toFixed(4)} with the target "${t.meta.name}": possible leakage.`,
              columns: [f.meta.id, t.meta.id],
              details: { r: r.coefficient },
            });
            continue;
          }
        } catch {
          // constant column: no correlation
        }
      }
      // Exact mapping feature value → one target value, with at least two rows for each value on average.
      const map = new Map<unknown, unknown>();
      const exact = both.every((i) => {
        const k = valueKey(f, i);
        const v = valueKey(t, i);
        if (map.has(k)) return Object.is(map.get(k), v) || map.get(k) === v;
        map.set(k, v);
        return map.size <= 0.5 * both.length;
      });
      if (exact && map.size >= 2 && new Set(map.values()).size > 1) {
        out.push({
          id: "leak_mapping",
          severity: "warning",
          message: `Each value of "${f.meta.name}" maps to exactly one value of the target "${t.meta.name}": possible leakage.`,
          columns: [f.meta.id, t.meta.id],
          details: { distinct: map.size },
        });
      }
    }
  }
  return out;
}
