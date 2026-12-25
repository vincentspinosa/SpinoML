/**
 * Fix Dataset steps (Plan MVP Improvement §2.8, M4.3). A Fix script is a list of steps run on the
 * **raw table**: the file's fields as strings, before any typing, so a file the importer cannot type
 * (ragged rows, mixed number or date spellings…) can be repaired, then scanned again. Every step is a
 * pure function of the table; the cells a step could not handle are listed, never silently dropped.
 *
 * Semantics follow pandas where pandas has the operation (checked in tests/unit/fix-steps.test.ts):
 * - "to number" = strip the spelling, then `pd.to_numeric(errors="coerce")`;
 * - "unify dates" = `pd.to_datetime(format=…, errors="coerce")` per format, written as ISO dates;
 * - "unify missing" = `replace(tokens, NaN)`; "drop empty" = `dropna(how="all")` on rows then columns.
 */
import { DATE_FORMATS, parseDateWithFormat, type DateFormatId } from "../import/dates";
import type { StoredColumnType } from "../../dataset/types";

export interface RawTable {
  columns: string[];
  rows: string[][];
}

export type RaggedFix = "pad" | "drop" | "join";

export type FixStep =
  | { op: "ragged"; mode: RaggedFix }
  | { op: "renameHeaders" }
  | { op: "dropEmpty" }
  | { op: "unifyMissing"; tokens: string[]; column: string | null }
  | { op: "normalizeNumbers"; column: string; decimal: "." | ","; thousands: string | null }
  | { op: "toNumber"; column: string; decimal: "." | ","; thousands: string | null }
  | { op: "toText"; column: string }
  | { op: "toDecimal"; column: string }
  | { op: "unifyDates"; column: string; format: DateFormatId; decisions: Record<string, string> }
  | { op: "unifyBooleans"; column: string; trueTokens: string[]; falseTokens: string[] }
  | { op: "redecode"; encoding: string }
  | { op: "editCell"; row: number; column: string; value: string };

export type FixOp = FixStep["op"];

/** The order steps are offered in (and the factory step of each op). */
export const FIX_OPS: readonly FixOp[] = ["ragged", "renameHeaders", "dropEmpty", "unifyMissing", "normalizeNumbers", "toNumber", "toDecimal", "toText", "unifyDates", "unifyBooleans", "redecode", "editCell"];

export function defaultStep(op: FixOp, column = ""): FixStep {
  switch (op) {
    case "ragged":
      return { op, mode: "pad" };
    case "renameHeaders":
    case "dropEmpty":
      return { op };
    case "unifyMissing":
      return { op, tokens: ["NA", "N/A", "n/a", "null", "NULL", "None", "-", "?"], column: null };
    case "normalizeNumbers":
    case "toNumber":
      return { op, column, decimal: ".", thousands: null };
    case "toDecimal":
    case "toText":
      return { op, column };
    case "unifyDates":
      return { op, column, format: "YYYY-MM-DD", decisions: {} };
    case "unifyBooleans":
      return { op, column, trueTokens: ["true", "yes", "y", "1", "oui", "vrai"], falseTokens: ["false", "no", "n", "0", "non", "faux"] };
    case "redecode":
      return { op, encoding: "windows-1252" };
    case "editCell":
      return { op, row: 1, column, value: "" };
  }
}

/** A cell a step could not handle, by 1-based data row. */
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

/** Number spelling → plain "1234.5", or null when it is not a number once the spelling is removed. */
export function plainNumber(raw: string, decimal: "." | ",", thousands: string | null): string | null {
  // Whitespace (also no-break and narrow no-break spaces), currency and percent signs go.
  let s = raw.replace(/[\s\u00a0\u202f]/g, "").replace(/[$€£¥₹%]/g, "");
  if (s === "") return null;
  let neg = false;
  if (/^\(.*\)$/.test(s)) {
    neg = true;
    s = s.slice(1, -1);
  }
  if (thousands && thousands.trim() !== "") s = s.split(thousands).join("");
  if (decimal === ",") {
    if (s.includes(".") && thousands !== ".") return null;
    s = s.replace(",", ".");
    if (s.includes(",")) return null;
  } else if (s.includes(",")) return null;
  if (!/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(s)) return null;
  const n = Number(s);
  if (!Number.isFinite(n)) return null;
  return neg ? (s.startsWith("-") ? s.slice(1) : `-${s.replace(/^\+/, "")}`) : s.replace(/^\+/, "");
}

/** Every format a date cell reads with, as ISO dates (several distinct = ambiguous). */
export function dateReadings(cell: string): Map<DateFormatId, string> {
  const out = new Map<DateFormatId, string>();
  for (const f of DATE_FORMATS) {
    const iso = parseDateWithFormat(cell, f);
    if (iso) out.set(f, iso);
  }
  return out;
}

function mapColumn(t: RawTable, column: string, fn: (cell: string, row: number) => string): RawTable {
  const c = colIndex(t, column);
  return { columns: t.columns, rows: t.rows.map((r, i) => (c < r.length ? r.map((v, j) => (j === c ? fn(v, i) : v)) : r)) };
}

export function applyStep(t: RawTable, step: FixStep, index: number, notes: FixNote[], types: Record<string, StoredColumnType>, source?: { bytes: Uint8Array; decode: (bytes: Uint8Array, encoding: string) => RawTable }): RawTable {
  const note = (column: string | null, row: number | null, value: string, message: string) => notes.push({ step: index, column, row, value, message });
  const n = t.columns.length;
  switch (step.op) {
    case "ragged": {
      const rows: string[][] = [];
      t.rows.forEach((r, i) => {
        if (r.length === n) return void rows.push(r);
        if (step.mode === "drop") return void note(null, i + 1, r.join(" | "), `Row ${i + 1} dropped: ${r.length} fields for ${n} columns.`);
        if (r.length < n) return void rows.push([...r, ...Array<string>(n - r.length).fill("")]);
        if (step.mode === "join" && n > 0) return void rows.push([...r.slice(0, n - 1), r.slice(n - 1).join(",")]);
        // pad: extra fields that are empty are dropped; non-empty ones cannot be padded away.
        if (r.slice(n).every(isBlank)) return void rows.push(r.slice(0, n));
        note(null, i + 1, r.slice(n).join(" | "), `Row ${i + 1} has more fields than columns: kept whole in the last column.`);
        rows.push([...r.slice(0, n - 1), r.slice(n - 1).join(",")]);
      });
      return { columns: t.columns, rows };
    }
    case "renameHeaders": {
      const used = new Set<string>();
      const columns = t.columns.map((name, i) => {
        const base = name.trim() === "" ? `column_${i + 1}` : name.trim();
        let out = base;
        for (let k = 2; used.has(out); k++) out = `${base}_${k}`;
        used.add(out);
        if (out !== name) note(out, null, name, `Header “${name}” renamed “${out}”.`);
        return out;
      });
      return { columns, rows: t.rows };
    }
    case "dropEmpty": {
      const rows = t.rows.filter((r, i) => {
        const empty = r.every(isBlank);
        if (empty) note(null, i + 1, "", `Empty row ${i + 1} dropped.`);
        return !empty;
      });
      const keep = t.columns.map((_, c) => rows.some((r) => !isBlank(r[c])));
      t.columns.forEach((name, c) => {
        if (!keep[c]) note(name, null, "", `Empty column “${name}” dropped.`);
      });
      return { columns: t.columns.filter((_, c) => keep[c]), rows: rows.map((r) => r.filter((_, c) => c >= keep.length || keep[c])) };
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
      return mapColumn(t, step.column, (v, i) => {
        if (isBlank(v)) return "";
        const p = plainNumber(v, step.decimal, step.thousands);
        if (p !== null) return p;
        if (!strict) return v;
        note(step.column, i + 1, v, `“${v}” is not a number: it becomes missing.`);
        return "";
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
        const decided = step.decisions[String(i + 1)];
        if (decided !== undefined) return decided;
        const main = parseDateWithFormat(v, step.format);
        if (main) return main;
        const readings = new Set(dateReadings(v).values());
        if (readings.size === 1) return [...readings][0]!;
        if (readings.size > 1) {
          note(step.column, i + 1, v, `“${v}” reads as ${[...readings].join(" or ")}: choose one.`);
          return v;
        }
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
    case "redecode":
      if (!source) throw new FixError("The original file is no longer in memory: choose it again on Import to decode it with another encoding.");
      return source.decode(source.bytes, step.encoding);
    case "editCell": {
      const c = colIndex(t, step.column);
      const r = step.row - 1;
      if (r < 0 || r >= t.rows.length) throw new FixError(`Row ${step.row} is not in the table (1 to ${t.rows.length}).`);
      return { columns: t.columns, rows: t.rows.map((row, i) => (i === r ? Object.assign([...row], { [c]: step.value }) : row)) };
    }
  }
}

/** Run the steps in order. A step that cannot run stops the script (FixError, with its number). */
export function runFixSteps(table: RawTable, steps: readonly FixStep[], source?: Parameters<typeof applyStep>[5]): FixResult {
  const notes: FixNote[] = [];
  const types: Record<string, StoredColumnType> = {};
  let t: RawTable = { columns: [...table.columns], rows: table.rows.map((r) => [...r]) };
  steps.forEach((s, i) => {
    try {
      t = applyStep(t, s, i + 1, notes, types, source);
    } catch (e) {
      throw new FixError(`Step ${i + 1}: ${(e as Error).message}`);
    }
  });
  // A renamed or dropped column keeps no type decision.
  for (const k of Object.keys(types)) if (!t.columns.includes(k)) delete types[k];
  return { table: t, types, notes };
}

/** The table as CSV (RFC 4180, comma, "." decimals): what the importer scans again. */
export function tableToCsv(t: RawTable): string {
  const q = (v: string) => (/[",\r\n]/.test(v) || v !== v.trim() ? `"${v.replace(/"/g, '""')}"` : v);
  return [t.columns, ...t.rows].map((r) => r.map(q).join(",")).join("\n") + "\n";
}

/** A problem found in the raw table, with the step that fixes it. */
export interface FixProposal {
  id: string;
  text: string;
  step: FixStep;
}

const NA_SPELLINGS = ["NA", "N/A", "n/a", "na", "NaN", "nan", "null", "NULL", "Null", "None", "none", "-", "--", "?", "#N/A", "missing"];
const BOOL_TOKENS = new Set(["true", "false", "yes", "no", "y", "n", "t", "f", "oui", "non", "vrai", "faux"]);

/** What stops this table from importing cleanly, each with its fix pre-filled (shared with the scan's reasons). */
export function proposeFixes(t: RawTable): FixProposal[] {
  const out: FixProposal[] = [];
  const n = t.columns.length;
  const long = t.rows.filter((r) => r.length > n && !r.slice(n).every(isBlank)).length;
  const short = t.rows.filter((r) => r.length < n).length;
  if (long || short) out.push({ id: "ragged", text: `${long + short} row(s) with a different number of fields than the ${n} columns.`, step: { op: "ragged", mode: long ? "join" : "pad" } });
  const seen = new Set<string>();
  if (t.columns.some((c) => c.trim() === "" || seen.size === seen.add(c).size)) out.push({ id: "headers", text: "Empty or duplicate column names.", step: { op: "renameHeaders" } });
  if (t.rows.some((r) => r.every(isBlank)) || t.columns.some((_, c) => t.rows.every((r) => isBlank(r[c])))) out.push({ id: "empty", text: "Empty rows or columns.", step: { op: "dropEmpty" } });
  const naFound = new Set<string>();
  for (const r of t.rows) for (const v of r) if (NA_SPELLINGS.includes(v.trim())) naFound.add(v.trim());
  if (naFound.size) out.push({ id: "missing", text: `Missing values spelled ${[...naFound].map((x) => `“${x}”`).join(", ")}.`, step: { op: "unifyMissing", tokens: [...naFound], column: null } });
  t.columns.forEach((name, c) => {
    const cells = t.rows.map((r) => (r[c] ?? "").trim()).filter((v) => v !== "" && !naFound.has(v));
    if (!cells.length) return;
    // Dates first: a date is not a number.
    const dateHits = cells.filter((v) => dateReadings(v).size > 0);
    if (dateHits.length >= 0.8 * cells.length) {
      const byFormat = new Map<DateFormatId, number>();
      for (const v of dateHits) for (const f of dateReadings(v).keys()) byFormat.set(f, (byFormat.get(f) ?? 0) + 1);
      const best = [...byFormat.entries()].sort((a, b) => b[1] - a[1])[0]![0];
      const mixed = dateHits.some((v) => !parseDateWithFormat(v, best)) || dateHits.length < cells.length || best !== "YYYY-MM-DD";
      if (mixed) out.push({ id: `dates-${name}`, text: `“${name}”: dates in several formats, or cells that are not dates.`, step: { op: "unifyDates", column: name, format: best, decisions: {} } });
      return;
    }
    const lower = new Set(cells.map((v) => v.toLowerCase()));
    if ([...lower].every((v) => BOOL_TOKENS.has(v)) && lower.size > 2) {
      out.push({ id: `bool-${name}`, text: `“${name}”: true / false written in several ways.`, step: defaultStep("unifyBooleans", name) });
      return;
    }
    // A comma (dot) followed by other than exactly three digits can only be a decimal mark.
    const commaDec = cells.filter((v) => /,(\d{1,2}|\d{4,})(?!\d)/.test(v) || /\d[ \u00a0\u202f]\d{3}/.test(v)).length;
    const dotDec = cells.filter((v) => /\.(\d{1,2}|\d{4,})(?!\d)/.test(v)).length;
    const decimal: "." | "," = commaDec > dotDec ? "," : ".";
    const thousands = decimal === "," ? " " : ",";
    const plain = cells.filter((v) => /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(v)).length;
    const readable = cells.filter((v) => plainNumber(v, decimal, thousands) !== null).length;
    if (readable >= 0.8 * cells.length && (plain < cells.length || readable < cells.length)) {
      const bad = cells.length - readable;
      out.push({
        id: `number-${name}`,
        text: bad ? `“${name}”: mostly numbers, ${bad} cell(s) are not.` : `“${name}”: numbers written with separators, currency, percent or spaces.`,
        step: { op: bad ? "toNumber" : "normalizeNumbers", column: name, decimal, thousands },
      });
    }
  });
  return out;
}
