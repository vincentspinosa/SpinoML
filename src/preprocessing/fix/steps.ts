/**
 * The steps that fix a dataset. A Fix script is a list of steps run on the
 * **raw table**: the file's fields as strings, before any typing, so a file the importer cannot type
 * (ragged rows, mixed number or date spellings…) can be repaired, then scanned again. Every step is a
 * pure function of the table; the cells a step could not handle are listed, never silently dropped.
 *
 * Semantics follow pandas where pandas has the operation (checked in tests/accuracy/preprocessing/annex/fix-steps.test.ts):
 * - "to number" = strip the spelling, then `pd.to_numeric(errors="coerce")`;
 * - "unify dates" = `pd.to_datetime(format=…, errors="coerce")` per format, written as ISO dates;
 * - "unify missing" = `replace(tokens, NaN)`.
 */
import { DATE_FORMATS, parseDateWithFormat, type DateFormatId } from "../import/dates";
import { splitAffix } from "../import/number-format";
import type { StoredColumnType } from "../../dataset/types";

export interface RawTable {
  columns: string[];
  rows: string[][];
}

export type RaggedFix = "pad" | "drop" | "join";

export type FixStep =
  | { op: "dropTitle"; lines: number }
  | { op: "ragged"; mode: RaggedFix }
  | { op: "renameHeaders" }
  | { op: "unifyMissing"; tokens: string[]; column: string | null }
  | { op: "normalizeNumbers"; column: string; decimal: "." | ","; thousands: string | null; mixed?: true }
  | { op: "toNumber"; column: string; decimal: "." | ","; thousands: string | null; mixed?: true }
  | { op: "toText"; column: string }
  | { op: "toDecimal"; column: string }
  | { op: "convertUnits"; column: string; units: Record<string, number>; decimal: "." | ","; thousands: string | null }
  | { op: "unifyDates"; column: string; format: DateFormatId }
  | { op: "unifyBooleans"; column: string; trueTokens: string[]; falseTokens: string[] }
  | { op: "editCell"; row: number; column: string; value: string };

export type FixOp = FixStep["op"];

/** Every step. */
export const FIX_OPS: readonly FixOp[] = ["dropTitle", "ragged", "renameHeaders", "unifyMissing", "normalizeNumbers", "toNumber", "convertUnits", "toDecimal", "toText", "unifyDates", "unifyBooleans", "editCell"];

/** The words of a column of true and false. */
export const TRUE_WORDS: readonly string[] = ["true", "yes", "y", "t", "1", "oui", "vrai"];
export const FALSE_WORDS: readonly string[] = ["false", "no", "n", "f", "0", "non", "faux"];

/** A cell a step could not handle, by 1-based data row of the table as it was read (rows dropped before change nothing). */
export interface FixNote {
  step: number;
  column: string | null;
  row: number | null;
  value: string;
  message: string;
}

export interface FixResult {
  table: RawTable;
  /** Types the steps decided (used when the table is scanned again). */
  types: Record<string, StoredColumnType>;
  /** The unit of the numbers of a column, no longer written beside them ("kg", "€", "%"). */
  units: Record<string, string>;
  notes: FixNote[];
}

export class FixError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "FixError";
  }
}

const isBlank = (s: string | undefined): boolean => s === undefined || s.trim() === "";

function colIndex(t: RawTable, name: string): number {
  const i = t.columns.indexOf(name);
  if (i < 0) throw new FixError(`Column “${name}” is not in the table.`);
  return i;
}

const SPACE = "[ \\u00a0\\u202f]";
const GROUPED: Record<string, RegExp> = Object.fromEntries([[" ", SPACE], [",", ","], [".", "\\."], ["'", "['\u2019]"]].map(([k, sep]) => [k, new RegExp(`^[+-]?\\d{1,3}(?:${sep}\\d{3})+(?!\\d)`)]));

/**
 * Number spelling → plain "1234.5", or null when it is not a number once the spelling is removed.
 * A separator groups thousands only between groups of three digits: "1,2,3" is a list, "01 23 45" a phone
 * number, and "3,5" isn't 35.
 */
export function plainNumber(raw: string, decimal: "." | ",", thousands: string | null): string | null {
  // Currency signs and codes, percent signs and known units go, and the spaces around them.
  let s = raw.trim().replace(/\u2212/g, "-").replace(/^\((.*)\)$/, (_m, x: string) => `(${x.trim()})`);
  const paren = /^\(.*\)$/.test(s);
  if (paren) s = s.slice(1, -1);
  s = (splitAffix(s)?.core ?? s).trim().replace(/^([+-])\s+/, "$1");
  if (paren) s = `(${s})`;
  if (s === "" || s === "()") return null;
  let neg = false;
  if (/^\(.*\)$/.test(s)) {
    neg = true;
    s = s.slice(1, -1);
  }
  for (const sep of new Set([" ", ...(thousands ? [thousands] : [])])) {
    if (GROUPED[sep]?.test(s)) s = s.replace(sep === " " ? /[ \u00a0\u202f]/g : sep === "'" ? /['\u2019]/g : sep === "." ? /\./g : /,/g, "");
  }
  if (/\s/.test(s)) return null;
  if (decimal === ",") {
    if (s.includes(".")) return null;
    s = s.replace(",", ".");
    if (s.includes(",")) return null;
  } else if (s.includes(",")) return null;
  if (!/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(s)) return null;
  const n = Number(s);
  if (!Number.isFinite(n)) return null;
  return neg ? (s.startsWith("-") ? s.slice(1) : `-${s.replace(/^\+/, "")}`) : s.replace(/^\+/, "");
}

/** A number that reads in one way only, whatever the convention of its column: "3,5" and "1.234,56" are, "1,234" isn't. */
export function readsOneWay(raw: string): string | null {
  const readings = new Set([plainNumber(raw, ".", ","), plainNumber(raw, ",", ".")].filter((v): v is string => v !== null));
  return readings.size === 1 ? [...readings][0]! : null;
}

const MONTHS: Record<string, number> = Object.fromEntries(
  [["jan", "january", "janv", "janvier"], ["feb", "february", "fev", "fevr", "fevrier"], ["mar", "march", "mars"], ["apr", "april", "avr", "avril"], ["may", "mai"], ["jun", "june", "juin"], ["jul", "july", "juil", "juillet"], ["aug", "august", "aout"], ["sep", "sept", "september", "septembre"], ["oct", "october", "octobre"], ["nov", "november", "novembre"], ["dec", "december", "decembre"]]
    .flatMap((names, i) => names.map((n) => [n, i + 1] as const)),
);

/** A date cell in a spelling of DATE_FORMATS: "31.12.2024" → "31/12/2024", "1/2/24" → "1/2/2024", "5 Jan 2024" → "2024-01-05". */
export function canonicalDate(cell: string): string {
  const t = cell.trim();
  const year = (y: string) => (y.length === 2 ? String(Number(y) + (Number(y) < 69 ? 2000 : 1900)) : y); // POSIX, as pandas' %y
  const numeric = /^(\d{1,2})([./-])(\d{1,2})\2(\d{4}|\d{2})$/.exec(t);
  if (numeric) return `${numeric[1]}${numeric[2] === "." ? "/" : numeric[2]}${numeric[3]}${numeric[2] === "." ? "/" : numeric[2]}${year(numeric[4]!)}`;
  // The year in the middle: "03/2024/04" is "03/04/2024".
  const middle = /^(\d{1,2})([./-])(\d{4})\2(\d{1,2})$/.exec(t);
  if (middle) return `${middle[1]}/${middle[4]}/${middle[3]}`;
  const word = (w: string) => MONTHS[w.normalize("NFD").replace(/[\u0300-\u036f.]/g, "").toLowerCase()];
  const dmy = /^(\d{1,2})(?:st|nd|rd|th|er)?[ -]([\p{L}.]+)[ -,]+(\d{4}|\d{2})$/u.exec(t);
  const mdy = /^([\p{L}.]+) (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})$/u.exec(t);
  const [d, m, y] = dmy ? [dmy[1]!, word(dmy[2]!), year(dmy[3]!)] : mdy ? [mdy[2]!, word(mdy[1]!), mdy[3]!] : ["", undefined, ""];
  return m ? `${y}-${String(m).padStart(2, "0")}-${d.padStart(2, "0")}` : t;
}

/** The same order of day and month with the other separator. */
const TWIN: Partial<Record<DateFormatId, DateFormatId>> = { "DD/MM/YYYY": "DD-MM-YYYY", "DD-MM-YYYY": "DD/MM/YYYY", "MM/DD/YYYY": "MM-DD-YYYY", "MM-DD-YYYY": "MM/DD/YYYY" };

/** Every format a date cell reads with, as ISO dates (several distinct = ambiguous). */
export function dateReadings(cell: string): Map<DateFormatId, string> {
  const out = new Map<DateFormatId, string>();
  const c = canonicalDate(cell);
  for (const f of DATE_FORMATS) {
    const iso = parseDateWithFormat(c, f);
    if (iso) out.set(f, iso);
  }
  return out;
}

function mapColumn(t: RawTable, column: string, fn: (cell: string, row: number) => string): RawTable {
  const c = colIndex(t, column);
  return { columns: t.columns, rows: t.rows.map((r, i) => (c < r.length ? r.map((v, j) => (j === c ? fn(v, i) : v)) : r)) };
}

export function applyStep(t: RawTable, step: FixStep, index: number, notes: FixNote[], types: Record<string, StoredColumnType>, origin: { rows: number[] } = { rows: t.rows.map((_, i) => i + 1) }, units: Record<string, string> = {}): RawTable {
  const from = origin.rows; // the rows before this step
  const note = (column: string | null, row: number | null, value: string, message: string) => notes.push({ step: index, column, row: row === null ? null : (from[row - 1] ?? row), value, message });
  const n = t.columns.length;
  switch (step.op) {
    case "dropTitle": {
      if (step.lines > t.rows.length) throw new FixError(`There are only ${t.rows.length + 1} lines: ${step.lines} can't be above the names.`);
      const removed = [t.columns, ...t.rows.slice(0, step.lines - 1)];
      const text = (r: string[]) => r.filter((v) => !isBlank(v)).join(" | ");
      notes.push({ step: index, column: null, row: null, value: removed.map(text).join(" / "), message: `Removed above the names: ${removed.map((r) => `“${text(r)}”`).join(", ")}.` });
      origin.rows = origin.rows.slice(step.lines);
      const names = [...t.rows[step.lines - 1]!];
      return { columns: names, rows: t.rows.slice(step.lines) };
    }
    case "ragged": {
      const rows: string[][] = [];
      if (step.mode === "drop") origin.rows = origin.rows.filter((_, i) => t.rows[i]!.length === n);
      t.rows.forEach((r, i) => {
        if (r.length === n) return void rows.push(r);
        if (step.mode === "drop") return void note(null, i + 1, r.join(" | "), `Row dropped: ${r.length} fields for ${n} columns.`);
        if (r.length < n) return void rows.push([...r, ...Array<string>(n - r.length).fill("")]);
        if (step.mode === "join" && n > 0) {
          if (!r.slice(n).every(isBlank)) note(null, i + 1, r.join(" | "), `The row has ${r.length} fields for ${n} columns: the last ones were joined in “${t.columns[n - 1]}”. If the extra comma is elsewhere, correct the row, or use rows: "drop".`);
          return void rows.push([...r.slice(0, n - 1), r.slice(n - 1).join(",")]);
        }
        // pad: extra fields that are empty are dropped; non-empty ones cannot be padded away.
        if (r.slice(n).every(isBlank)) return void rows.push(r.slice(0, n));
        note(null, i + 1, r.slice(n).join(" | "), "The row has more fields than columns: kept whole in the last column.");
        rows.push([...r.slice(0, n - 1), r.slice(n - 1).join(",")]);
      });
      return { columns: t.columns, rows };
    }
    case "renameHeaders": {
      const columns = renamedHeaders(t.columns);
      columns.forEach((name, i) => {
        if (name !== t.columns[i]) note(name, null, t.columns[i]!, `Header “${t.columns[i]}” renamed “${name}”.`);
      });
      return { columns, rows: t.rows };
    }
    case "unifyMissing": {
      const set = new Set(step.tokens.map((x) => x.trim()));
      const c = step.column === null ? -1 : colIndex(t, step.column);
      return { columns: t.columns, rows: t.rows.map((r) => r.map((v, j) => ((c < 0 || j === c) && set.has(v.trim()) ? "" : v))) };
    }
    case "normalizeNumbers":
    case "toNumber": {
      const strict = step.op === "toNumber";
      if (strict) types[step.column] = "Float";
      const beside = new Set<string>();
      const next = mapColumn(t, step.column, (v, i) => {
        if (isBlank(v)) return "";
        const p = plainNumber(v, step.decimal, step.thousands) ?? (step.mixed ? readsOneWay(v) : null);
        if (p !== null) {
          beside.add(affixOf(v));
          return p;
        }
        if (!strict) return v;
        note(step.column, i + 1, v, `“${v}” is not a number: it becomes missing.`);
        return "";
      });
      const [unit] = beside;
      if (beside.size === 1 && unit) units[step.column] = unit;
      return next;
    }
    case "convertUnits": {
      types[step.column] = "Float";
      const names = Object.keys(step.units);
      const base = names.find((u) => step.units[u] === 1);
      if (base) units[step.column] = base;
      return mapColumn(t, step.column, (v, i) => {
        if (isBlank(v)) return "";
        const x = splitUnit(v, names);
        const p = x && plainNumber(x.core, step.decimal, step.thousands);
        if (!p) {
          note(step.column, i + 1, v, `“${v}” is not a number with one of these units (${names.filter(Boolean).join(", ")}): it becomes missing.`);
          return "";
        }
        // Without a unit: it is in the unit that is worth 1.
        const worth = step.units[x.unit] ?? 1;
        return worth === 1 ? p : String(Number((Number(p) * worth).toPrecision(15)));
      });
    }
    case "toDecimal":
      types[step.column] = "Float";
      return mapColumn(t, step.column, (v, i) => {
        if (isBlank(v)) return "";
        const p = plainNumber(v, ".", null);
        if (p === null) {
          note(step.column, i + 1, v, `“${v}” is not a number: it becomes missing.`);
          return "";
        }
        return /[.eE]/.test(p) ? p : `${p}.0`;
      });
    case "toText":
      colIndex(t, step.column);
      types[step.column] = "Text";
      return t;
    case "unifyDates":
      types[step.column] = "Date";
      return mapColumn(t, step.column, (v, i) => {
        if (isBlank(v)) return "";
        const day = v.trim().replace(/[ T]\d{1,2}:\d{2}(:\d{2}([.,]\d+)?)? ?([AaPp][Mm]|Z|[+-]\d{2}:?\d{2})?$/, "");
        const c = canonicalDate(day);
        const twin = TWIN[step.format];
        const readings = new Set(dateReadings(day).values());
        const date = parseDateWithFormat(c, step.format) ?? (twin ? parseDateWithFormat(c, twin) : null) ?? (readings.size === 1 ? [...readings][0]! : null);
        if (date) {
          if (day !== v.trim()) note(step.column, i + 1, v, `“${v}”: the time was left out, because the column holds dates.`);
          return date;
        }
        // Nothing says which number is the month: the one beside the year.
        if (readings.size > 1) return parseDateWithFormat(c, "DD/MM/YYYY") ?? parseDateWithFormat(c, "DD-MM-YYYY")!;
        note(step.column, i + 1, v, `“${v}” is not a date: it becomes missing.`);
        return "";
      });
    case "unifyBooleans": {
      const tr = new Set(step.trueTokens.map((x) => x.trim().toLowerCase()));
      const fa = new Set(step.falseTokens.map((x) => x.trim().toLowerCase()));
      types[step.column] = "Boolean";
      return mapColumn(t, step.column, (v, i) => {
        const k = v.trim().toLowerCase();
        if (k === "") return "";
        if (tr.has(k)) return "true";
        if (fa.has(k)) return "false";
        note(step.column, i + 1, v, `“${v}” is neither true nor false: it becomes missing.`);
        return "";
      });
    }
    case "editCell": {
      const c = colIndex(t, step.column);
      const r = step.row - 1;
      if (r < 0 || r >= t.rows.length) throw new FixError(`Row ${step.row} is not in the table (1 to ${t.rows.length}).`);
      return { columns: t.columns, rows: t.rows.map((row, i) => (i === r ? Object.assign([...row], { [c]: step.value }) : row)) };
    }
  }
}

/** Run the steps in order. A step that cannot run stops the script (FixError, with its number). */
export function runFixSteps(table: RawTable, steps: readonly FixStep[]): FixResult {
  const notes: FixNote[] = [];
  const types: Record<string, StoredColumnType> = {};
  const units: Record<string, string> = {};
  let t: RawTable = { columns: [...table.columns], rows: table.rows.map((r) => [...r]) };
  const origin = { rows: t.rows.map((_, i) => i + 1) };
  steps.forEach((s, i) => {
    try {
      t = applyStep(t, s, i + 1, notes, types, origin, units);
    } catch (e) {
      throw new FixError(`Step ${i + 1}: ${(e as Error).message}`);
    }
  });
  // A renamed or dropped column keeps no type decision.
  for (const k of Object.keys(types)) if (!t.columns.includes(k)) delete types[k];
  return { table: t, types, units, notes };
}

/** The table as CSV (RFC 4180, comma, "." decimals): what the importer scans again. */
export function tableToCsv(t: RawTable): string {
  const q = (v: string) => (/[",\r\n]/.test(v) || v !== v.trim() ? `"${v.replace(/"/g, '""')}"` : v);
  return [t.columns, ...t.rows].map((r) => r.map(q).join(",")).join("\n") + "\n";
}

/** The errors that `fixData` repairs, in the order of the repairs. */
export const FIXABLE_ERRORS = ["title", "rows", "names", "missing", "numbers", "units", "dates", "booleans"] as const;
export type FixableError = (typeof FIXABLE_ERRORS)[number];

/** An error found in the raw table, with the step that fixes it (null: it stays as it is, and the text says what to give). */
export interface FixProposal {
  error: FixableError;
  column: string | null;
  text: string;
  step: FixStep | null;
  /** What to give when the default isn't right: the repair is a guess, or there is none. */
  advice?: string;
}

/** What the caller already decided on the whole table: the errors in the columns are looked for after these repairs. */
export interface FixChoices {
  ignore?: ReadonlySet<FixableError>;
  title?: number;
  rows?: RaggedFix;
  missing?: readonly string[];
  /** The cells are as written in the file (not numbers already read): the decimal mark of the other columns counts. */
  asWritten?: boolean;
}

const NA_SPELLINGS = ["NA", "N/A", "n/a", "na", "NaN", "nan", "null", "NULL", "Null", "-", "--", "?", "#N/A", "<NA>"];
/** Missing in a column of numbers or dates, but often an answer in a column of texts ("alcohol: none"). */
const NA_WORDS = ["None", "none", "NONE", "missing", "Missing", "unknown", "Unknown"];
const BOOL_TOKENS = new Set(["true", "false", "yes", "no", "y", "n", "t", "f", "oui", "non", "vrai", "faux"]);
const HAS_NUMBER = /\d/;

/** The names that "renameHeaders" gives. */
export function renamedHeaders(columns: readonly string[]): string[] {
  const used = new Set<string>();
  return columns.map((name, i) => {
    const base = name.trim() === "" ? `column_${i + 1}` : name.trim();
    let out = base;
    for (let k = 2; used.has(out); k++) out = `${base}_${k}`;
    used.add(out);
    return out;
  });
}

/** Day or month first? What the cells that read in one way only say. */
function dateOrder(cells: readonly string[]): { dmy: number; mdy: number; iso: number; both: number; slash: number } {
  const n = { dmy: 0, mdy: 0, iso: 0, both: 0, slash: 0 };
  for (const v of cells) {
    const r = dateReadings(v);
    const d = r.has("DD/MM/YYYY") || r.has("DD-MM-YYYY");
    const m = r.has("MM/DD/YYYY") || r.has("MM-DD-YYYY");
    if ((d || m) && canonicalDate(v).includes("/")) n.slash++;
    if (d && m) {
      if (new Set(r.values()).size > 1) n.both++; // 05/05/2024 says nothing, and needs nothing
    } else if (d) n.dmy++;
    else if (m) n.mdy++;
    else if (r.size) n.iso++;
  }
  return n;
}

const WIDTH = (r: readonly string[]) => r.filter((v) => !isBlank(v)).length;

/** The number of lines above the names (0: none; -1: there are some, and no line below looks like names). */
function titleLines(t: RawTable): number {
  // One text alone in the first line (the reader names the empty cells beside it "column_2"…).
  if (isBlank(t.columns[0]) || t.columns.slice(1).some((c, i) => !isBlank(c) && c !== `column_${i + 2}`)) return 0;
  // The number of fields of most lines; the names are in the first line that has as many.
  const lengths = new Map<number, number>();
  for (const r of t.rows) if (WIDTH(r) > 1) lengths.set(r.length, (lengths.get(r.length) ?? 0) + 1);
  const usual = [...lengths].sort((a, b) => b[1] - a[1])[0]?.[0] ?? 0;
  const at = t.rows.findIndex((r) => r.length >= usual && WIDTH(r) > 1);
  if (at < 0 || at + 1 >= t.rows.length) return 0;
  const names = t.rows[at]!.filter((v) => !isBlank(v));
  const below = t.rows.slice(at);
  // Most lines below are as wide as the names (a missing value or an extra comma apart), and wider than the title.
  if (below.filter((r) => WIDTH(r) > 1 && Math.abs(r.length - usual) <= 1).length < 0.8 * below.length) return 0;
  if (t.columns.length > 1 && names.length < t.columns.length) return 0;
  return names.every((v) => plainNumber(v, ".", ",") === null && dateReadings(v).size === 0) ? at + 1 : -1;
}

/** The cells that read in one way only, with a decimal dot and with a decimal comma. */
const decimals = (cells: readonly string[]) => {
  const only = (d: "." | ",", th: string) => cells.filter((v) => plainNumber(v, d, th) !== null && plainNumber(v, d === "." ? "," : ".", d) === null).length;
  return { dot: only(".", ","), comma: only(",", ".") };
};

/** The decimal mark and the thousands separator of the cells: what those that read in one way only use, else `usual`. */
export function numberMarks(cells: readonly string[], usual: "." | "," = "."): { decimal: "." | ","; thousands: string; mixed: boolean; guess: boolean } {
  const { dot, comma } = decimals(cells);
  const spaced = comma === dot && !dot && cells.some((v) => /\d[ \u00a0\u202f]\d{3}/.test(v));
  const guess = !dot && !comma && !spaced;
  const decimal: "." | "," = guess ? usual : comma > dot || spaced ? "," : ".";
  const grouped = (sep: string) => cells.some((v) => GROUPED[sep]!.test((splitAffix(v)?.core ?? v).trim()));
  const thousands = [decimal === "," ? "." : ",", "'", " "].find(grouped) ?? (decimal === "," ? " " : ",");
  return { decimal, thousands, mixed: dot > 0 && comma > 0, guess };
}

/** The decimal mark that most numbers of the file show. */
export function usualDecimal(columns: ReadonlyArray<readonly string[]>): "." | "," {
  const n = { dot: 0, comma: 0 };
  for (const cells of columns) {
    if (cells.filter((v) => plainNumber(v, ".", ",") !== null || plainNumber(v, ",", ".") !== null).length < 0.8 * cells.length) continue;
    const { dot, comma } = decimals(cells);
    n.dot += dot;
    n.comma += comma;
  }
  return n.comma > n.dot ? "," : ".";
}

/** The errors of this table, each with its repair, in the order of the repairs; and the table once those of the whole table are repaired. */
export function proposeFixes(table: RawTable, o: FixChoices = {}): { found: FixProposal[]; table: RawTable } {
  const out: FixProposal[] = [];
  let t = table;
  /** An error of the whole table: once repaired, the next ones are looked for. */
  const found = (error: FixableError, text: string, step: FixStep) => {
    out.push({ error, column: null, text, step });
    if (!o.ignore?.has(error)) t = runFixSteps(t, [step]).table;
  };
  const lines = o.title ?? titleLines(t);
  if (lines < 0) out.push({ error: "title", column: null, text: `The first line (“${t.columns[0]}”) isn't the line of the names, and no line below looks like it.`, step: null, advice: "Give title: the number of lines above the names." });
  else if (lines > 0 && lines <= t.rows.length) found("title", `${lines === 1 ? "A line" : `${lines} lines`} above the names: “${t.columns[0]}”.`, { op: "dropTitle", lines });
  const n = t.columns.length;
  // The last column, once the extra fields are joined in it, says nothing about those rows.
  const joined = new Set(o.rows === "drop" ? [] : t.rows.flatMap((r, i) => (r.length > n ? [i] : [])));
  const long = t.rows.filter((r) => r.length > n && !r.slice(n).every(isBlank)).length;
  const other = t.rows.filter((r) => r.length !== n).length;
  if (other) found("rows", `${other} row(s) with a different number of fields than the ${n} columns.`, { op: "ragged", mode: o.rows ?? (long ? "join" : "pad") });
  const seen = new Set<string>();
  const badNames = t.columns.some((c) => c.trim() === "" || seen.size === seen.add(c.trim()).size);
  if (badNames) found("names", "Empty or duplicate column names.", { op: "renameHeaders" });
  if (o.missing) {
    const tokens = new Set(o.missing.map((x) => x.trim()));
    if (t.rows.some((r) => r.some((v) => v.trim() !== "" && tokens.has(v.trim())))) found("missing", `Missing values spelled ${[...tokens].map((x) => `“${x}”`).join(", ")}.`, { op: "unifyMissing", tokens: [...tokens], column: null });
  } else {
    const naFound = new Set<string>();
    for (const r of t.rows) for (const v of r) if (NA_SPELLINGS.includes(v.trim())) naFound.add(v.trim());
    if (naFound.size) found("missing", `Missing values spelled ${[...naFound].map((x) => `“${x}”`).join(", ")}.`, { op: "unifyMissing", tokens: [...naFound], column: null });
  }
  const columns: Array<{ name: string; cells: string[]; dates?: string[] }> = [];
  t.columns.forEach((name, c) => {
    if (t.columns.indexOf(name) !== c) return; // a step can't tell it from its twin
    let cells = t.rows.filter((_, i) => c !== n - 1 || !joined.has(i)).map((r) => (r[c] ?? "").trim()).filter((v) => v !== "");
    const words = new Set(o.missing ? [] : cells.filter((v) => NA_WORDS.includes(v)));
    if (words.size) {
      const others = cells.filter((v) => !words.has(v));
      if (others.length && others.every((v) => dateReadings(v).size > 0 || readsOneWay(v) !== null || plainNumber(v, ".", ",") !== null)) {
        out.push({ error: "missing", column: name, text: `“${name}”: missing values spelled ${[...words].map((x) => `“${x}”`).join(", ")}.`, step: { op: "unifyMissing", tokens: [...words], column: name } });
        cells = others;
      }
    }
    if (!cells.length) return;
    // Dates first: a date is not a number.
    const dates = cells.filter((v) => dateReadings(v).size > 0);
    columns.push({ name, cells, ...(dates.length >= 0.8 * cells.length ? { dates } : {}) });
  });
  const orders = new Map(columns.flatMap((c) => (c.dates ? [[c.name, dateOrder(c.dates)] as const] : [])));
  const usual = o.asWritten ? usualDecimal(columns.filter((c) => !c.dates).map((c) => c.cells)) : ".";
  for (const { name, cells, dates } of columns) {
    if (dates) {
      const p = proposeDates(name, cells, dates, orders);
      if (p) out.push(p);
      continue;
    }
    const lower = new Set(cells.map((v) => v.toLowerCase()));
    if ([...lower].every((v) => BOOL_TOKENS.has(v) || v === "1" || v === "0") && [...lower].some((v) => BOOL_TOKENS.has(v)) && lower.size > 2) {
      out.push({ error: "booleans", column: name, text: `“${name}”: true / false written in several ways.`, step: { op: "unifyBooleans", column: name, trueTokens: [...TRUE_WORDS], falseTokens: [...FALSE_WORDS] } });
      continue;
    }
    const p = proposeNumbers(name, cells, usual);
    if (p) out.push(p);
  }
  return { found: out, table: t };
}

/**
 * The dates of a column. Day or month first: what its own dates say, else those of the other columns of the
 * file, else the month is the number beside the year (03/04/2024 is 3 April), and the advice says it.
 */
function proposeDates(name: string, cells: readonly string[], dates: readonly string[], orders: ReadonlyMap<string, ReturnType<typeof dateOrder>>): FixProposal | null {
  const o = orders.get(name)!;
  const slash = o.slash * 2 >= o.dmy + o.mdy + o.both;
  const [dmy, mdy]: [DateFormatId, DateFormatId] = slash ? ["DD/MM/YYYY", "MM/DD/YYYY"] : ["DD-MM-YYYY", "MM-DD-YYYY"];
  let best: DateFormatId = o.mdy > o.dmy ? mdy : o.dmy ? dmy : dates.every((v) => /^\d{4}\//.test(v)) ? "YYYY/MM/DD" : "YYYY-MM-DD";
  let advice: string | undefined;
  if (o.both && (o.dmy === o.mdy || (o.dmy && o.mdy))) {
    let why = "because most of the others are";
    if (o.dmy === o.mdy) {
      const says = (k: "dmy" | "mdy", not: "dmy" | "mdy") => [...orders].find(([c, x]) => c !== name && x[k] > x[not])?.[0];
      const [day, month] = [says("dmy", "mdy"), says("mdy", "dmy")];
      const like = day !== undefined && month !== undefined ? undefined : (day ?? month);
      best = like !== undefined && like === month ? mdy : dmy;
      why = like === undefined ? "because the file doesn't say which one it is" : `as in “${like}”`;
    }
    const example = dates.find((v) => new Set(dateReadings(v).values()).size > 1)!;
    const [first, second, other] = best === mdy ? ["month", "day", dmy] : ["day", "month", mdy];
    advice = `Dates such as ${example} can be read in two ways: they were read with the ${first} first, ${why}. If the ${second} comes first, give dates: { ${JSON.stringify(name)}: "${other}" }.`;
  }
  if (best === "YYYY-MM-DD" && dates.length === cells.length && dates.every((v) => parseDateWithFormat(v, best))) return null;
  return { error: "dates", column: name, text: `“${name}”: dates in several formats, dates that can be read in two ways, or cells that are not dates.`, step: { op: "unifyDates", column: name, format: best }, ...(advice ? { advice } : {}) };
}

/** The numbers of a column: written with separators, a currency, a percent sign or a unit. */
function proposeNumbers(name: string, cells: readonly string[], usual: "." | ","): FixProposal | null {
  const plain = cells.filter((v) => /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(v)).length;
  const { decimal, thousands, mixed, guess } = numberMarks(cells, usual);
  if (plain === cells.length && (decimal === "." || !cells.some((v) => v.includes(".")))) return null;
  const readable = cells.filter((v) => (plainNumber(v, decimal, thousands) ?? (mixed ? readsOneWay(v) : null)) !== null);
  if (readable.length < 0.8 * cells.length) return null;
  // Different currencies or units in one column: the numbers can't be compared.
  const affixes = new Set(readable.map((v) => affixOf(v)));
  const units = [...affixes].filter((x) => x !== "");
  if (units.length > 1 || (affixes.has("%") && affixes.has(""))) {
    const example = [...affixes].map((u, i) => `${JSON.stringify(u)}: ${i ? "…" : 1}`).join(", ");
    return { error: "units", column: name, text: `“${name}”: numbers in different units (${[...affixes].map((x) => x || "none").join(", ")}).`, step: null, advice: `The column stays a text. To convert them, say what each unit is worth: units: { ${JSON.stringify(name)}: { ${example} } }.` };
  }
  const two = guess ? readable.find((v) => /[.,]/.test(v)) : undefined;
  const [mark, other] = decimal === "," ? ["dot", "."] : ["comma", ","];
  const bad = cells.length - readable.length;
  if (bad && !readable.some((v) => HAS_NUMBER.test(v))) return null;
  return {
    error: "numbers",
    column: name,
    text: bad ? `“${name}”: mostly numbers, ${bad} cell(s) are not.` : `“${name}”: numbers written with separators, currency, percent or spaces.`,
    step: { op: bad ? "toNumber" : "normalizeNumbers", column: name, decimal, thousands, ...(mixed ? { mixed: true as const } : {}) },
    ...(two !== undefined ? { advice: `Numbers such as ${two} can be read in two ways: the ${mark} was read as a thousands separator${usual === "," ? ", as the other columns do" : ""}. If it is the decimal mark, give numbers: { ${JSON.stringify(name)}: { decimal: "${other}" } }.` } : {}),
  };
}

/** A number and its unit among these ("" when it has none): "3 kg", "3kg", "$5", "-$5". null: something else. */
export function splitUnit(cell: string, units: readonly string[]): { unit: string; core: string } | null {
  const t = cell.trim();
  const number = (x: string) => /^[+-]?\s*(?=[.,]?\d)[\d.,'\u2019 \u00a0\u202f]*\d(?:[eE][+-]?\d+)?$/.test(x);
  if (number(t)) return { unit: "", core: t };
  const longest = units.filter(Boolean).sort((a, b) => b.length - a.length);
  const sign = /^[+-]/.exec(t)?.[0] ?? "";
  const rest = t.slice(sign.length).trim();
  // As written, then without looking at the capital letters.
  for (const same of [(a: string, b: string) => a === b, (a: string, b: string) => a.toLowerCase() === b.toLowerCase()]) {
    for (const unit of longest) {
      if (same(rest.slice(-unit.length), unit) && number(rest.slice(0, -unit.length).trim())) return { unit, core: sign + rest.slice(0, -unit.length).trim() };
      if (same(rest.slice(0, unit.length), unit) && number(rest.slice(unit.length).trim())) return { unit, core: sign + rest.slice(unit.length).trim() };
    }
  }
  return null;
}

/** What is written beside the numbers of these cells, when it is none of `units`. */
export function otherUnits(cells: readonly string[], units: readonly string[]): string[] {
  const out = new Set<string>();
  for (const v of cells) {
    if (splitUnit(v, units)) continue;
    const m = /^(\p{L}{0,4}|\p{Sc})\s*[+-]?[\d.,]*\d\s*(\p{L}{1,5}[²³]?|\p{Sc}|%|°\p{L}?)?$/u.exec(v.trim());
    if (m && (m[1] || m[2])) out.add(m[1] || m[2]!);
  }
  return [...out];
}

/** The currency, percent sign or unit of a number ("" when it has none). */
function affixOf(cell: string): string {
  const a = splitAffix(cell.trim().replace(/^\((.*)\)$/, "$1"));
  return a ? `${a.prefix.trim()}${a.suffix.trim()}` : "";
}
