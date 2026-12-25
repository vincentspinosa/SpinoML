/**
 * Row selection (SDK Implementation §18.8): `null` = all rows; a list of 0-based data-row indexes
 * (negative from the end, duplicates kept in the order given, out of range refused); or
 * `{ start, stop, step }` with Python slice semantics exactly. An empty selection is refused.
 */
import { RowSelectionError } from "../internal/errors";

export type RowSelection = null | undefined | readonly number[] | { start?: number | null; stop?: number | null; step?: number | null };

const isInt = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v);

/** The 0-based row indexes a selection names, out of `n` rows. */
export function resolveRowSelection(sel: RowSelection, n: number): number[] {
  if (sel === null || sel === undefined) {
    if (n === 0) throw new RowSelectionError("Empty selection: the dataset has no rows.", { n_rows: 0 });
    return Array.from({ length: n }, (_, i) => i);
  }
  if (Array.isArray(sel)) {
    if (!sel.length) throw new RowSelectionError("Empty selection: give at least one row index (or null for all rows).", { n_rows: n });
    return sel.map((v, k) => {
      if (!isInt(v)) throw new RowSelectionError(`Row selection [${k}] must be an integer (got ${JSON.stringify(v)}).`, { index: k });
      if (v < -n || v >= n) throw new RowSelectionError(`Row ${v} is outside the dataset (${n} rows: valid indexes are ${-n} to ${n - 1}).`, { row: v, n_rows: n });
      return v < 0 ? n + v : v;
    });
  }
  if (typeof sel !== "object") throw new RowSelectionError("A row selection is null, a list of row indexes, or { start, stop, step }.", {});
  const o = sel as Record<string, unknown>;
  const bad = Object.keys(o).filter((k) => !["start", "stop", "step"].includes(k));
  if (bad.length) throw new RowSelectionError(`Unknown row selection key${bad.length > 1 ? "s" : ""} ${bad.map((k) => `"${k}"`).join(", ")} (keys: start, stop, step).`, { unknown: bad });
  for (const k of ["start", "stop", "step"]) if (o[k] !== undefined && o[k] !== null && !isInt(o[k])) throw new RowSelectionError(`"${k}" must be an integer.`, { key: k });
  const step = (o.step as number | null | undefined) ?? 1;
  if (step === 0) throw new RowSelectionError('"step" cannot be 0.', { step });
  // Python's slice.indices(n).
  const norm = (v: number | null | undefined, lo: number, hi: number, dflt: number) => {
    if (v === null || v === undefined) return dflt;
    const x = v < 0 ? v + n : v;
    return Math.min(Math.max(x, lo), hi);
  };
  const out: number[] = [];
  if (step > 0) {
    const start = norm(o.start as number | null | undefined, 0, n, 0);
    const stop = norm(o.stop as number | null | undefined, 0, n, n);
    for (let i = start; i < stop; i += step) out.push(i);
  } else {
    const start = norm(o.start as number | null | undefined, -1, n - 1, n - 1);
    const stop = norm(o.stop as number | null | undefined, -1, n - 1, -1);
    for (let i = start; i > stop; i += step) out.push(i);
  }
  if (!out.length) throw new RowSelectionError(`Empty selection: ${JSON.stringify(sel)} selects no row of ${n}.`, { selection: sel, n_rows: n });
  return out;
}
