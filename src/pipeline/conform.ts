/**
 * New data read as the training data were. Each file is typed alone, from its own values: a column of 0 and 1 is
 * "true / false" when a file holds both, and a number when it holds one of them (one row, for example); a column
 * without any value has no type. What converts exactly is converted; the rest is left as it is, and refused.
 */
import { createDataset } from "../dataset/canonical";
import type { CanonicalDataset, ColumnData, StoredColumnType } from "../dataset/types";
import { emptyColumnLike } from "../preprocessing/ops/helpers";

/** What a training column was, kept in the model file. */
export interface TrainedColumn {
  name: string;
  type: StoredColumnType;
  categories?: string[];
  /** The unit read beside the numbers of the training file ("kg", "€", "%"). */
  unit?: string;
  /** Dates and times: the UTC offsets of the training data, in minutes (null: written without one). */
  offsets?: Array<number | null>;
  /** Numbers: the smallest value, those that 10 %, 20 %… 90 % of the values are below, and the largest one. */
  deciles?: number[];
  /** The share of missing values, when there are some. */
  missing?: number;
}

/** The unit written beside the numbers of a column ("" for none). */
export const unitOf = (c: ColumnData): string => (c.meta.numericAffix ? `${c.meta.numericAffix.prefix.trim()}${c.meta.numericAffix.suffix.trim()}` : "");

/** The UTC offsets of a column of dates and times (null: written without one). */
export function offsetsOf(c: ColumnData): Array<number | null> {
  if (c.meta.storedType !== "Datetime") return [];
  const out = new Set<number | null>();
  c.values.forEach((v, i) => c.valid[i] && out.add((v as { offsetMinutes: number | null }).offsetMinutes ?? null));
  return [...out];
}

/** The smallest and the largest value of a column of numbers (null: another type, or no value). */
function rangeOf(c: ColumnData): [number, number] | null {
  if (c.meta.storedType !== "Integer" && c.meta.storedType !== "Float") return null;
  let [lo, hi] = [Infinity, -Infinity];
  for (let i = 0; i < c.valid.length; i++) {
    if (!c.valid[i]) continue;
    const v = Number(c.values[i]);
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return Number.isFinite(lo) && Number.isFinite(hi) ? [lo, hi] : null;
}

/** The smallest value, nine deciles, and the largest one (the deciles on 2,000 values, spread over the column). */
function decilesOf(c: ColumnData): number[] | null {
  const range = rangeOf(c);
  if (!range) return null;
  const step = Math.max(1, Math.floor(c.valid.length / 2000));
  const some: number[] = [];
  for (let i = 0; i < c.valid.length; i += step) if (c.valid[i] && Number.isFinite(Number(c.values[i]))) some.push(Number(c.values[i]));
  some.sort((x, y) => x - y);
  const at = (q: number) => (some.length ? some[Math.round(q * (some.length - 1))]! : range[0]);
  return [range[0], ...Array.from({ length: 9 }, (_, i) => at((i + 1) / 10)), range[1]];
}

/** What new data are compared with. */
export function trainedColumn(c: ColumnData): TrainedColumn {
  const unit = unitOf(c);
  const offsets = offsetsOf(c);
  const deciles = decilesOf(c);
  const missing = c.valid.reduce((n, v) => n + (v ? 0 : 1), 0) / Math.max(1, c.valid.length);
  return { name: c.meta.name, type: c.meta.storedType, ...(c.meta.categories ? { categories: [...c.meta.categories] } : {}), ...(unit ? { unit } : {}), ...(offsets.length && offsets.length <= 8 ? { offsets } : {}), ...(deciles ? { deciles } : {}), ...(missing ? { missing: Number(missing.toFixed(4)) } : {}) };
}

/** The columns after the steps, with the range of the numbers that were there before them (`before`). */
export function columnsAfter(ds: CanonicalDataset, before: ReadonlyArray<{ name: string }>): Array<{ name: string; type: StoredColumnType; range?: [number, number] }> {
  const there = new Set(before.map((c) => c.name));
  return ds.columns.map((c) => {
    const range = there.has(c.meta.name) ? rangeOf(c) : null;
    return { name: c.meta.name, type: c.meta.storedType, ...(range ? { range } : {}) };
  });
}

const NUMBERS: ReadonlySet<string> = new Set(["Integer", "Float", "Boolean"]);
const TEXTS: ReadonlySet<string> = new Set(["Categorical", "Text"]);
/** Two types that hold the same kind of values: numbers (true and false too), or texts. */
export const alike = (a: string, b: string): boolean => a === b || (NUMBERS.has(a) && NUMBERS.has(b)) || (TEXTS.has(a) && TEXTS.has(b));

const isTrue = (v: ColumnData["values"][number]) => v === true || Number(v) === 1;

/** The column in the type `to`, when every value converts exactly; null otherwise. */
export function columnAs(c: ColumnData, to: StoredColumnType): ColumnData | null {
  const from = c.meta.storedType;
  if (from === to) return c;
  const { categories: _c, inferenceLabel: _i, ...meta } = c.meta;
  if (!c.valid.some(Boolean)) return emptyColumnLike({ ...meta, storedType: to }, c.valid.length);
  if (to === "Boolean" && (from === "Integer" || from === "Float")) {
    if (!c.values.every((v, i) => !c.valid[i] || Number(v) === 0 || Number(v) === 1)) return null;
    return { meta: { ...meta, storedType: to }, valid: c.valid, values: c.values.map(isTrue) };
  }
  if (from === "Boolean" && (to === "Integer" || to === "Float")) return { meta: { ...meta, storedType: to }, valid: c.valid, values: c.values.map((v) => (to === "Integer" ? (isTrue(v) ? 1n : 0n) : isTrue(v) ? 1 : 0)) as ColumnData["values"] };
  return null;
}

/**
 * The offset to write a time with, for its clock to be the one of the training data: theirs, when they have only one.
 * An hour apart, it can be the summer time of the same place, where the clock is right as it is: null.
 */
function trainedOffset(offsets: TrainedColumn["offsets"], o: number | null): number | null {
  const only = offsets?.length === 1 ? offsets[0]! : null;
  return only === null || o === null || Math.abs(only - o) === 60 ? null : only;
}

/** Times written in another zone than those of the training: the same instants, with the clock of the training. */
function clockOf(c: ColumnData, offsets: TrainedColumn["offsets"]): ColumnData | null {
  if (c.meta.storedType !== "Datetime") return null;
  let changed = false;
  const values = c.values.map((v, i) => {
    const t = v as { epochMs: number; offsetMinutes: number | null; naive: boolean };
    const to = c.valid[i] && !t.naive ? trainedOffset(offsets, t.offsetMinutes) : null;
    if (to === null || to === t.offsetMinutes) return t;
    changed = true;
    return { ...t, offsetMinutes: to };
  });
  return changed ? { ...c, values: values as ColumnData["values"] } : null;
}

/** `ds` with the columns that convert exactly in the types of the training (the same object when there is nothing to do). */
export async function conform(ds: CanonicalDataset, trained: readonly TrainedColumn[]): Promise<CanonicalDataset> {
  const known = new Map(trained.map((c) => [c.name, c]));
  let changed = false;
  const columns = ds.columns.map((c) => {
    const t = known.get(c.meta.name);
    const as = !t ? null : t.type !== c.meta.storedType ? columnAs(c, t.type) : clockOf(c, t.offsets);
    if (as) changed = true;
    return as ?? c;
  });
  return changed ? createDataset({ id: ds.id, columns, rowCount: ds.rowIds.length, rowIds: ds.rowIds, version: ds.version, parentFingerprint: ds.parentFingerprint, ...(ds.rowProvenance ? { rowProvenance: ds.rowProvenance } : {}) }) : ds;
}

const clock = (m: number | null) => (m === null ? "no time zone" : `UTC${m < 0 ? "-" : "+"}${String(Math.floor(Math.abs(m) / 60)).padStart(2, "0")}:${String(Math.abs(m) % 60).padStart(2, "0")}`);

/** What makes values of `ds` mean something else than those of the training (or of another table, `there`): errors (another unit), and notes (one unit missing, another time zone). */
export function meaningOf(trained: readonly TrainedColumn[], ds: CanonicalDataset, used: (name: string) => boolean = () => true, there = "in the training data", here = "here"): { errors: string[]; warnings: string[] } {
  const errors: string[] = [];
  const warnings: string[] = [];
  const byName = new Map(ds.columns.map((c) => [c.meta.name, c]));
  for (const t of trained) {
    const c = byName.get(t.name);
    if (!c || !used(t.name)) continue;
    const unit = unitOf(c);
    if (unit && t.unit && unit !== t.unit) errors.push(`Column "${t.name}" is in "${unit}" ${here} and in "${t.unit}" ${there}: convert it first, with fixData for example (units: { ${JSON.stringify(t.name)}: { ${JSON.stringify(t.unit)}: 1, ${JSON.stringify(unit)}: … } }).`);
    else if (unit && !t.unit && (t.type === "Integer" || t.type === "Float")) warnings.push(`Column "${t.name}": the numbers are written with "${unit}" ${here}, and without a unit ${there}. They are read as they are.`);
    else if (t.unit === "%" && !unit && (c.meta.storedType === "Integer" || c.meta.storedType === "Float") && c.valid.some(Boolean)) warnings.push(`Column "${t.name}" is in % ${there} (45% is 45), and written without % ${here}: 0.45 would be read as 0.45%.`);
    if (t.offsets) {
      const { offsets } = t;
      const summer = (o: number | null) => offsets.some((x) => !!x && !!o && Math.abs(x - o) === 60);
      const other = offsetsOf(c).filter((o) => !offsets.includes(o) && trainedOffset(offsets, o) === null && !summer(o));
      if (other.length) warnings.push(`Column "${t.name}" is written with ${other.map(clock).join(", ")} ${here}, and with ${t.offsets.map(clock).join(", ")} ${there}: the hours and the days are read as they are written, so they can differ. Write the times alike.`);
    }
  }
  return { errors, warnings };
}
