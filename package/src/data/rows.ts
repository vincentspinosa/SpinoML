/**
 * Rows received as plain objects (JSON). `Dataset.fromRows` reads them exactly as the same table in
 * a CSV file: the types are detected from the values, or given. For a prediction, `rowsForModel`
 * uses the types the model was trained on instead, so that one row is read as the training data was.
 */
import { createDataset } from "../../../src/dataset/canonical";
import { datetimeText } from "../../../src/dataset/datetime-text";
import { isLong, type CanonicalDataset, type ColumnData, type DatetimeValue, type StoredColumnType } from "../../../src/dataset/types";
import { parseDatetimeToken, parseDateWithFormat } from "../../../src/preprocessing/import/dates";
import { FALSE_WORDS, TRUE_WORDS } from "../../../src/preprocessing/import/settings";
import { ColumnTypeError, OptionError, SchemaMismatchError } from "../internal/errors";
import { closest } from "../internal/options";

export type RowValue = string | number | bigint | boolean | Date | null | undefined;
export type Row = Readonly<Record<string, RowValue>>;

export const isRow = (v: unknown): v is Row => !!v && typeof v === "object" && !Array.isArray(v) && (Object.getPrototypeOf(v) === Object.prototype || Object.getPrototypeOf(v) === null);

/** The value of a row (not what every object has: a column can be named "constructor"). */
const at = (r: Row, name: string): RowValue => (Object.hasOwn(r, name) ? r[name] : undefined);

function checkRows(rows: unknown, where: string): Row[] {
  if (!Array.isArray(rows)) throw new OptionError(`${where}: give an array of plain objects, one per row.`, {});
  if (!rows.length) throw new OptionError(`${where}: the array is empty: give at least one row.`, {});
  rows.forEach((r, i) => {
    if (!isRow(r)) throw new OptionError(`${where}: row ${i} is not a plain object { column: value }.`, { row: i });
  });
  return rows as Row[];
}

/** What the CSV text says for a missing value: a text no data has ("" would be an empty text in a column of type Text). */
export const MISSING_TOKEN = "\uE000missing";

/** null, undefined, NaN and "" are missing values; so is a key a row does not have. */
const isMissing = (v: unknown): boolean => v === null || v === undefined || v === "" || (typeof v === "number" && Number.isNaN(v));

const pad = (n: number, width = 2) => String(n).padStart(width, "0");
const isDate = (v: unknown): v is Date => v instanceof Date && !Number.isNaN(v.getTime());
const utcMidnight = (d: Date) => d.getTime() % 86_400_000 === 0;
const localMidnight = (d: Date) => !d.getHours() && !d.getMinutes() && !d.getSeconds() && !d.getMilliseconds();
/** A Date with the clock of this process's time zone. */
const clockHere = (d: Date): DatetimeValue => ({ epochMs: d.getTime(), offsetMinutes: -d.getTimezoneOffset(), naive: false });
/** The day of a Date: `new Date("2024-04-15")` is midnight in UTC, `new Date(2024, 3, 15)` midnight here. With an hour, the day it is here. */
const dayOf = (d: Date): string => (utcMidnight(d) ? d.toISOString().slice(0, 10) : `${pad(d.getFullYear(), 4)}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`);

function textOf(v: unknown, where: string, column: string, row: number): string {
  if (typeof v === "string") return v;
  if (typeof v === "boolean" || typeof v === "bigint") return String(v);
  if (typeof v === "number" && Number.isFinite(v)) return Object.is(v, -0) ? "-0" : String(v);
  if (isDate(v)) return v.toISOString().replace(".000Z", "Z");
  throw new ColumnTypeError(`${where}: row ${row}, column "${column}": a value is a text, a finite number, a boolean, a Date or null.`, { column, row });
}

/** The type of a column whose values are all numbers, or all booleans (null: texts, detected as in a CSV file). */
function valueType(rows: readonly Row[], name: string): StoredColumnType | null {
  const seen = rows.map((r) => at(r, name)).filter((v) => !isMissing(v));
  if (!seen.length) return null;
  if (seen.every((v) => typeof v === "boolean")) return "Boolean";
  if (!seen.every((v) => typeof v === "number" || typeof v === "bigint")) return null;
  return seen.every((v) => typeof v === "bigint" || (Number.isSafeInteger(v) && !Object.is(v, -0))) ? "Integer" : "Float";
}

/** The rows as a CSV text (one line per row, every column) for the importer, and the types their values already have. */
export function rowsToCsv(rows: unknown, where: string): { text: string; types: Record<string, StoredColumnType> } {
  const list = checkRows(rows, where);
  const names: string[] = [];
  const known = new Set<string>();
  for (const r of list) {
    for (const k of Object.keys(r)) {
      if (known.has(k)) continue;
      if (!k.trim()) throw new OptionError(`${where}: a column name is empty.`, {});
      known.add(k);
      names.push(k);
    }
  }
  if (!names.length) throw new OptionError(`${where}: the rows have no column.`, {});
  const q = (s: string) => `"${s.replace(/"/g, '""')}"`;
  // Days made here (`new Date(2024, 3, 15)`): written with the time of here, or in UTC they could be the day before.
  const here = new Set(names.filter((n) => {
    const seen = list.map((r) => at(r, n)).filter((v) => !isMissing(v));
    return seen.length > 0 && seen.every((v) => isDate(v) && localMidnight(v)) && !seen.every((v) => utcMidnight(v as Date));
  }));
  const text = [names.map(q).join(","), ...list.map((r, i) => names.map((n) => (isMissing(at(r, n)) ? MISSING_TOKEN : q(here.has(n) ? datetimeText(clockHere(at(r, n) as Date)) : textOf(at(r, n), where, n, i)))).join(","))].join("\n");
  const types = Object.fromEntries(names.flatMap((n) => {
    const t = valueType(list, n);
    return t ? [[n, t]] : [];
  }));
  return { text, types };
}

export interface ModelColumn {
  name: string;
  type: StoredColumnType;
  /** The prediction reads it. Otherwise (the target, an identifier), when no row has it: left out. */
  needed: boolean;
  /** Dates and times: the UTC offsets of the training data (null: written without one). */
  offsets?: Array<number | null>;
}

const EXPECTED: Record<StoredColumnType, string> = {
  Integer: "a number",
  Float: "a number",
  Boolean: "true or false",
  Categorical: "a text",
  Text: "a text",
  Date: 'a date ("YYYY-MM-DD")',
  Datetime: 'a date and time ("YYYY-MM-DDTHH:MM:SSZ")',
};

/** Times written without a zone in the training data: the hour of a Date is then the one it has here. */
const hereTime = (d: Date) => ({ epochMs: Date.UTC(d.getFullYear(), d.getMonth(), d.getDate(), d.getHours(), d.getMinutes(), d.getSeconds(), d.getMilliseconds()), offsetMinutes: null, naive: true });

/** A whole number given as a bigint, or as a text of 16 digits or more, as `rows()` gives the ones too long for a number. */
const wholeOf = (v: unknown): bigint | null => (typeof v === "bigint" ? v : typeof v === "string" && /^-?\d{16,}$/.test(v) ? BigInt(v) : null);

function cellOf(v: unknown, { type, offsets }: Pick<ModelColumn, "type" | "offsets">): ColumnData["values"][number] | null {
  switch (type) {
    case "Integer": {
      const whole = wholeOf(v) ?? (typeof v === "boolean" || Number.isInteger(v) ? BigInt(v as number) : null);
      return whole !== null && BigInt.asIntN(64, whole) === whole ? whole : null;
    }
    case "Float":
      if (typeof v === "boolean") return v ? 1 : 0;
      return typeof v === "number" ? (Number.isFinite(v) ? v : null) : wholeOf(v) !== null ? Number(wholeOf(v)) : null;
    case "Boolean":
      if (typeof v === "string") return TRUE_WORDS.has(v.trim().toLowerCase()) ? true : FALSE_WORDS.has(v.trim().toLowerCase()) ? false : null;
      return typeof v === "boolean" ? v : v === 0 || v === 1 ? v === 1 : null;
    case "Date":
      if (v instanceof Date) return isDate(v) ? dayOf(v) : null;
      // A Date in JSON: "2024-04-15T00:00:00.000Z".
      return typeof v === "string" ? parseDateWithFormat(v.replace(/T00:00(:00(\.0+)?)?(Z|\+00:00)?$/, ""), "YYYY-MM-DD") : null;
    case "Datetime":
      if (isDate(v)) return offsets?.length === 1 && offsets[0] === null ? hereTime(v) : offsets?.includes(-v.getTimezoneOffset()) ? clockHere(v) : parseDatetimeToken(v.toISOString(), "YYYY-MM-DD");
      return typeof v === "string" ? parseDatetimeToken(v, "YYYY-MM-DD") : null;
    default:
      return typeof v === "string" ? v : typeof v === "number" || typeof v === "bigint" || typeof v === "boolean" ? String(v) : null;
  }
}

const EMPTY: Record<StoredColumnType, ColumnData["values"][number]> = { Integer: 0n, Float: 0, Boolean: false, Categorical: "", Text: "", Date: "", Datetime: { epochMs: 0, offsetMinutes: null, naive: true } };

/** Rows with the columns a model reads, in the types it was trained on. Other keys are ignored. What is worth saying goes to `notes`. */
export function rowsForModel(rows: unknown, columns: readonly ModelColumn[], where: string, notes: string[] = []): Promise<CanonicalDataset> {
  const list = checkRows(rows, where);
  const out: ColumnData[] = [];
  // An absent key is a missing value, that the model can fill: a name written in another way would change the answer in silence.
  const known = new Set(columns.map((c) => c.name));
  const others = [...new Set(list.flatMap((r) => Object.keys(r)))].filter((k) => !known.has(k));
  const letters = (s: string) => s.toLowerCase().replace(/[\s_.-]+/g, "");
  for (const c of columns) {
    if (list.every((r) => at(r, c.name) === undefined)) {
      if (!c.needed) continue;
      const same = others.find((k) => letters(k) === letters(c.name));
      if (same) throw new SchemaMismatchError(`${where}: the model reads "${c.name}", and the rows have "${same}": give the name of the column exactly.`, { column: c.name, found: same });
      const [near] = c.name.length > 3 ? closest(c.name, others, 1) : [];
      notes.push(`No row has "${c.name}": it was read as a missing value${near ? `. Did you mean "${near}"?` : ", that the preparation of the model fills."}`);
    }
    // Numbers are read as decimal numbers, whichever of the two numeric types the training column had; not the whole numbers that they would round.
    const long = list.some((r) => isLong(wholeOf(at(r, c.name)) ?? 0n));
    const type = c.type === "Integer" && !long ? "Float" : c.type;
    const valid: boolean[] = [];
    const values = list.map((r, i) => {
      const v = at(r, c.name);
      const missing = isMissing(v);
      valid.push(!missing);
      if (missing) return EMPTY[type];
      const x = cellOf(v, { ...c, type });
      if (x === null) throw new SchemaMismatchError(`${where}: row ${i}, "${c.name}" must be ${EXPECTED[type]} (got ${typeof v === "bigint" ? String(v) : (JSON.stringify(v) ?? typeof v)}).`, { row: i, column: c.name, type: c.type });
      return x;
    });
    if (type === "Datetime" && c.offsets?.length === 1 && c.offsets[0] === null && list.some((r) => isDate(at(r, c.name)))) {
      notes.push(`Column "${c.name}": the training data have times without a time zone, and a Date has one. Its time here was read (${Intl.DateTimeFormat().resolvedOptions().timeZone}). To choose, give a text: "2024-04-15T10:00:00".`);
    }
    const categories = type === "Categorical" ? [...new Set(values.filter((_, i) => valid[i]) as string[])] : null;
    out.push({ meta: { id: `c_${out.length}`, name: c.name, storedType: type, identifierLike: false, ...(categories ? { categories } : {}) }, valid, values: values as ColumnData["values"] });
  }
  return createDataset({ id: "rows", columns: out, rowCount: list.length });
}
