/**
 * Was this data already prepared? What the data shows, when nothing says where it comes from (a file, the rows of a
 * request). No computation can answer in every case: 0.4 can be a raw rate, and a prepared age. With what the training
 * saw of each column, before and after its preparation, three signs answer in nearly all of them:
 * - a column that only the preparation makes (city_Paris);
 * - a number, in a column that was a text;
 * - values that the column had after the preparation and never before (an age of -0.53).
 * A value that the column had before the preparation and never after (an age of 42) says the contrary.
 */
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import { columnsAfter, trainedColumn } from "./conform";
import type { FittedPipeline } from "./fitted";
import { decidePrep, type PrepDecision, type VersionPrep } from "./lineage";
import { isNumericType } from "./schema";

/** The data to look at: the names of its columns, and the values of one of them (null or undefined: missing). */
export interface Shown {
  rows: number;
  names: readonly string[];
  values(name: string): Iterable<unknown>;
}

export interface Signs {
  says: "raw" | "prepared" | "nothing";
  /** The columns that say it. */
  columns: string[];
  /** Already prepared, or perhaps: why, in words. */
  because: string | null;
}

/** New values go a little past those of the training: a quarter of their range. */
const MARGIN = 0.25;
/** The values looked at in each column. */
const LOOKED_AT = 5000;
/**
 * How sure the values must be, as a power of ten: "prepared" is 10,000 times more likely than "raw" (a million times when
 * something else in the data is raw). A doubt is said from 100 times.
 */
const [SURE, SURE_AGAINST_RAW, DOUBT] = [4, 6, 2];
/** A raw value goes out of the range of the training once in 20, and is cut in a column of whole numbers once in 50. */
const [OUTSIDE, CUT] = [Math.log10(20), Math.log10(50)];

/** A column without any missing value has less than this chance to be as the training data were: it was filled before. */
const UNLIKELY = 0.02;

const isNumeral = (v: unknown) => typeof v === "number" || (typeof v === "string" && v.trim() !== "" && Number.isFinite(Number(v)));
const isText = (type: string) => type === "Categorical" || type === "Text";
const short = (v: number) => String(Number(v.toPrecision(4)));

export function shownBy(ds: CanonicalDataset): Shown {
  const at = new Map(ds.columns.map((c) => [c.meta.name, c]));
  return {
    rows: ds.rowIds.length,
    names: [...at.keys()],
    *values(name) {
      const c = at.get(name)!;
      for (let i = 0; i < c.valid.length; i++) if (c.valid[i]) yield c.values[i];
    },
  };
}

/** The steps that move every value of a column. The others leave the ordinary values as they are (a missing value filled, an extreme one cut). */
const MOVES: ReadonlySet<string> = new Set(["scale_standard", "scale_minmax", "scale_robust", "log", "yeo_johnson", "binning", "cast", "encode_ordinal", "target_encode"]);
/** The columns whose values the preparation moves, or whose name it gives to another column. */
const moved = (fitted: FittedPipeline) => new Set(fitted.steps.flatMap((s) => (MOVES.has(s.opId) ? s.columnNames : s.opId === "rename_column" ? [String(s.params.newName)] : [])));

type Range = readonly [number, number];
const away = (v: number, [lo, hi]: Range) => Math.max(lo - v, v - hi, 0);

const isHere = (name: string, v: number, lo: number, hi: number) => `“${name}” is ${short(v)} here, and from ${short(lo)} to ${short(hi)} in the training data`;

export interface TrainedRange {
  name: string;
  lo: number;
  hi: number;
}

/** The ranges of the features that are numbers (`roles` by column name). */
export const rangesOf = (columns: FittedPipeline["inputSchema"], roles: Readonly<Record<string, string>>): TrainedRange[] => columns.flatMap((c) => (c.deciles && (roles[c.name] ?? "feature") === "feature" ? [{ name: c.name, lo: c.deciles[0]!, hi: c.deciles[c.deciles.length - 1]! }] : []));

/** The columns that are, in at least half of the rows, away from the range of the training by more than `times` this range: what is seen, in words. */
export function farColumns(ranges: readonly TrainedRange[], data: Shown, times: number): string[] {
  return ranges.flatMap(({ name, lo, hi }) => {
    if (!data.names.includes(name)) return [];
    const values: number[] = [];
    for (const v of data.values(name)) if (v !== null && v !== undefined && Number.isFinite(Number(v)) && values.push(Number(v)) >= LOOKED_AT) break;
    const far = values.filter((v) => away(v, [lo, hi]) > times * (hi - lo || Math.abs(hi) || 1));
    return far.length && far.length * 2 >= values.length ? [isHere(name, far[0]!, lo, hi)] : [];
  });
}

/** The share of the training values below `v`, from the deciles. */
function below(deciles: readonly number[], v: number): number {
  const i = deciles.findIndex((d) => d > v);
  if (i <= 0) return i < 0 ? 1 : 0;
  return (i - 1 + (v - deciles[i - 1]!) / (deciles[i]! - deciles[i - 1]!)) / (deciles.length - 1);
}

/**
 * How much more likely the values of a numeric column are after its preparation than before it, as a power of ten, and
 * whether one of them can only be raw. An income of 0.3, where the training had 15,000 to 95,000, says much more than a
 * temperature of 1.2 where it had 2 to 35: the first range is thousands of times wider than the prepared one.
 */
function weigh(values: Iterable<unknown>, whole: boolean, deciles: readonly number[], after: Range): { raw: boolean; weight: number; doubt: number; example: number | null } {
  const nothing = { raw: false, weight: 0, doubt: 0, example: null };
  const before: Range = [deciles[0]!, deciles[deciles.length - 1]!];
  const [wide, narrow] = [before[1] - before[0], after[1] - after[0]];
  if (!wide || !narrow) return nothing;
  const [seen, out, cut] = [new Set<number>(), new Set<number>(), new Set<number>()];
  let [n, strange, distance] = [0, 0, 0];
  for (const x of values) {
    const v = typeof x === "bigint" ? Number(x) : x;
    if (typeof v !== "number" || !Number.isFinite(v)) continue;
    if (++n > LOOKED_AT) break;
    if (away(v, after) > MARGIN * narrow) {
      if (!away(v, before)) return { ...nothing, raw: true };
      strange++;
      // 0 and -1 are written without any preparation: none, unknown.
    } else if (v !== 0 && v !== -1) {
      if (seen.size < 100) seen.add(v);
      if (whole && !Number.isInteger(v)) cut.add(v);
      if (away(v, before) > 2 * away(v, after) + 0.05 * Math.min(wide, narrow) && !out.has(v)) {
        out.add(v);
        distance += Math.min(5, away(v, before) / wide);
      }
    }
  }
  // Values that are neither raw nor prepared: the data are simply unlike those of the training.
  if (strange > n / 10 || !seen.size) return nothing;
  // Every value is one that the prepared column can have: how rare is it for raw ones?
  const doubt = -seen.size * Math.log10(Math.max(0.001, below(deciles, after[1] + MARGIN * narrow) - below(deciles, after[0] - MARGIN * narrow)));
  if (!out.size && !cut.size) return { ...nothing, doubt, example: [...seen][0]! };
  // The rows of one day are alike: many of them out of the range say little more than one. Many cut numbers say more.
  const more = (size: number, most: number) => Math.min(most, (size - 1) / 4);
  const weight = Math.log10(wide / narrow) + (out.size ? OUTSIDE + (distance / out.size) * Math.LOG10E + more(out.size, 1) : 0) + (cut.size ? CUT + more(cut.size, 2.5) : 0);
  return { raw: false, weight: Math.max(0, weight), doubt, example: [...(out.size ? out : cut)][0]! };
}

/**
 * The columns whose missing values the steps fill: one of them is missing here (the data are raw), or none, where the
 * training had many (they were perhaps filled before, with other values than those of the model).
 */
function filling(fitted: FittedPipeline, data: Shown, before: ReadonlyMap<string, { missing?: number }>): { raw: string[]; because: string | null } {
  const raw: string[] = [];
  let because: string | null = null;
  for (const name of new Set(fitted.steps.flatMap((s) => (/^impute_/.test(s.opId) ? s.columnNames : [])))) {
    if (!before.has(name) || !data.names.includes(name)) continue;
    let n = 0;
    for (const v of data.values(name)) if (v !== null && v !== undefined) n++;
    const missing = before.get(name)!.missing ?? 0;
    if (n < data.rows) raw.push(name);
    else if (missing && (1 - missing) ** data.rows < UNLIKELY) because ??= `“${name}” has no missing value in ${data.rows} rows, and ${Math.max(1, Math.round(100 * missing))} % of the training values were missing`;
  }
  return { raw, because };
}

export function signsOf(fitted: FittedPipeline, data: Shown): Signs {
  const features = <T extends { name: string }>(columns: readonly T[]) => new Map(columns.filter((c) => fitted.inputRoles[c.name] !== "target").map((c) => [c.name, c]));
  const [before, after] = [features(fitted.inputSchema), features(fitted.outputColumns)];
  const changed = moved(fitted);
  const cast = new Set(fitted.steps.flatMap((s) => (s.opId === "cast" ? s.columnNames : [])));
  const made = data.names.filter((n) => after.has(n) && !before.has(n));
  if (made.length) return { says: "prepared", columns: made, because: `the data has columns that only the preparation makes (${made.slice(0, 4).join(", ")}${made.length > 4 ? "…" : ""})` };
  const filled = filling(fitted, data, before);
  const raw = [...filled.raw];
  const prepared: Array<{ name: string; weight: number; doubt: number; text: string }> = [];
  for (const name of data.names) {
    const [b, a] = [before.get(name), after.get(name)];
    if (!b) continue;
    if (!a) raw.push(name);
    else if (isText(b.type)) {
      if (!isNumericType(a.type)) continue;
      const values: unknown[] = [];
      for (const v of data.values(name)) if (v !== null && v !== undefined && values.push(v) >= LOOKED_AT) break;
      const known = b.categories ?? [];
      const words = known.length > 0 && !known.some(isNumeral);
      // Classes can be written with numbers (postcodes): only a decimal number is then a sign. In a text that the steps cast, no number is.
      const strange = cast.has(name) ? undefined : values.find((v) => (words ? isNumeral(v) : typeof v === "number" && !Number.isInteger(v) && !known.includes(String(v))));
      if (strange !== undefined) prepared.push({ name, weight: SURE_AGAINST_RAW, doubt: 0, text: `“${name}” is ${typeof strange === "number" ? short(strange) : String(strange)} here, and a text in the training data${known.length ? ` (${known.slice(0, 3).join(", ")}${known.length > 3 ? "…" : ""})` : ""}` });
      else if (values.some((v) => typeof v === "string" && !isNumeral(v))) raw.push(name);
    } else if (b.deciles && a.range && changed.has(name)) {
      const w = weigh(data.values(name), b.type === "Integer", b.deciles, a.range);
      if (w.raw) raw.push(name);
      else if (w.weight || w.doubt) prepared.push({ name, weight: w.weight, doubt: w.doubt, text: `${isHere(name, w.example!, b.deciles[0]!, b.deciles[10]!)}${w.weight ? "" : `, with ${short(b.deciles[5]!)} in the middle`}` });
    }
  }
  const weight = prepared.reduce((sum, p) => sum + p.weight, 0);
  const seen = [...prepared].sort((x, y) => y.weight - x.weight || y.doubt - x.doubt).slice(0, 3).map((p) => p.text).join("; ");
  if (weight >= (raw.length ? SURE_AGAINST_RAW : SURE)) return { says: "prepared", columns: prepared.filter((p) => p.weight).map((p) => p.name), because: seen };
  const because = !raw.length && prepared.some((p) => p.doubt >= DOUBT) || weight >= DOUBT ? seen : filled.because;
  return { says: raw.length ? "raw" : "nothing", columns: [...new Set(raw)], because };
}

/**
 * Should the preparation of a model be replayed on this data? What is known of where the data comes from (`decidePrep`),
 * then what the data shows. "refuse" with "looks_prepared": it was prepared, and nothing says with which values.
 */
export function decideData(fitted: FittedPipeline, data: { prep: VersionPrep | undefined; fingerprint?: string; shown: Shown }): PrepDecision & { because: string | null } {
  const known = decidePrep(fitted, { prep: data.prep, columns: data.shown.names, ...(data.fingerprint ? { fingerprint: data.fingerprint } : {}) });
  if (["same_run", "first_steps", "training_data", "other_values"].includes(known.why)) return { ...known, because: null };
  const signs = signsOf(fitted, data.shown);
  if (signs.says === "prepared") return { mode: "refuse", why: "looks_prepared", columns: signs.columns, from: 0, because: signs.because };
  if (known.mode === "apply" || signs.says === "raw") return { mode: "apply", why: "raw_columns", columns: known.mode === "apply" ? known.columns : signs.columns, from: 0, because: signs.because };
  return { ...known, because: signs.because };
}

function onlyRows(ds: CanonicalDataset, ids: ReadonlySet<string>): CanonicalDataset {
  const at = ds.rowIds.flatMap((id, i) => (ids.has(id) ? [i] : []));
  return { ...ds, rowIds: at.map((i) => ds.rowIds[i]!), columns: ds.columns.map((c) => ({ ...c, valid: at.map((i) => c.valid[i]!), values: at.map((i) => (c.values as unknown[])[i]) as ColumnData["values"] })) };
}

/** The validation data of a training with a script, that prepares them like the training rows: were they prepared before? */
export function signsOfValidation(fitted: FittedPipeline, before: CanonicalDataset, after: CanonicalDataset, train: readonly string[]): Signs {
  const ids = new Set(train);
  const rows = onlyRows(before, ids);
  // Joined with the validation rows, a column of whole numbers can have become one of decimal numbers.
  const whole = (c: ColumnData) => c.meta.storedType === "Float" && c.values.every((v, i) => !c.valid[i] || Number.isInteger(v));
  return signsOf({ ...fitted, inputSchema: rows.columns.map((c) => ({ ...trainedColumn(c), ...(whole(c) ? { type: "Integer" as const } : {}) })), outputColumns: columnsAfter(onlyRows(after, ids), fitted.inputSchema) }, shownBy(onlyRows(before, new Set(before.rowIds.filter((id) => !ids.has(id))))));
}
