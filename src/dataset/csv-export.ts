/**
 * Dataset → CSV text (UI plan U5.1, export options of audit 8.5): separator, decimal mark, NA
 * token, row ids, UTF-8 BOM. Values are written exactly (Integer as i64 text, Float with the
 * shortest round-trip form, Datetime as ISO 8601 with its offset). Fields that hold the
 * separator, a quote, a line break or edge spaces are quoted (RFC 4180, doubled quotes).
 */
import type { CanonicalDataset, DatetimeValue } from "./types";
import { datetimeText } from "./datetime-text";

export interface CsvExportOptions {
  separator: "," | ";" | "\t" | "|";
  decimal: "." | ",";
  /** Written for missing cells. */
  naToken: string;
  includeRowIds: boolean;
  /** UTF-8 byte-order mark (Excel on Windows reads accents correctly with it). */
  bom: boolean;
  lineEnding: "\n" | "\r\n";
}

export const DEFAULT_CSV_EXPORT: CsvExportOptions = { separator: ",", decimal: ".", naToken: "", includeRowIds: false, bom: false, lineEnding: "\n" };

export function csvExportProblems(o: CsvExportOptions): string[] {
  const out: string[] = [];
  if (o.separator === "," && o.decimal === ",") out.push("The decimal mark and the separator are both a comma: choose “;” as separator.");
  if (o.naToken.includes(o.separator) || /["\r\n]/.test(o.naToken)) out.push("The missing-value token cannot contain the separator, a quote or a line break.");
  return out;
}

function floatText(v: number, decimal: "." | ","): string {
  if (v === Infinity) return "inf";
  if (v === -Infinity) return "-inf";
  if (Number.isNaN(v)) return "nan";
  // An integral float keeps its ".0" (127 → "127.0", −0 → "-0.0"): read back, the column stays Float
  // instead of becoming Integer (export → import round trip, Proving scientific accuracy §3.1).
  // From 1e15 on, an integral float is written in exponent form (shortest round-trip digits) so that no
  // run of padding zeros looks like excess precision on re-import.
  const s = Object.is(v, -0) ? "-0.0" : Number.isInteger(v) && Math.abs(v) >= 1e15 ? v.toExponential() : Number.isInteger(v) ? `${v}.0` : String(v);
  return decimal === "." ? s : s.replace(".", ",");
}

function quote(s: string, sep: string): string {
  if (s.includes(sep) || s.includes('"') || s.includes("\n") || s.includes("\r") || s !== s.trim()) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

export function datasetToCsv(ds: CanonicalDataset, opts: Partial<CsvExportOptions> = {}): string {
  const o = { ...DEFAULT_CSV_EXPORT, ...opts };
  const problems = csvExportProblems(o);
  if (problems.length) throw new Error(problems.join(" "));
  const sep = o.separator;
  const lines: string[] = [];
  const header = ds.columns.map((c) => quote(c.meta.name, sep));
  lines.push((o.includeRowIds ? ["row_id", ...header] : header).join(sep));
  const n = ds.rowIds.length;
  for (let r = 0; r < n; r++) {
    const cells: string[] = o.includeRowIds ? [ds.rowIds[r]!] : [];
    const first = cells.length;
    for (const c of ds.columns) {
      if (!c.valid[r]) {
        // With the empty missing-value token, a missing Text value is written NA: an empty field in a Text
        // column reads back as empty text (P-01), so "" would turn missing into empty text.
        cells.push(o.naToken === "" && c.meta.storedType === "Text" ? "NA" : o.naToken);
        continue;
      }
      const v = c.values[r];
      let s: string;
      switch (c.meta.storedType) {
        case "Float":
          s = floatText(v as number, o.decimal);
          break;
        case "Integer":
          s = (v as bigint).toString();
          break;
        case "Boolean":
          s = v ? "true" : "false";
          break;
        case "Datetime":
          s = datetimeText(v as DatetimeValue);
          break;
        default:
          s = String(v);
      }
      cells.push(quote(s, sep));
    }
    // A line of empty fields reads back as a blank line (skipped): write its missing values as NA.
    if (o.naToken === "" && cells.slice(first).every((x) => x === "")) for (let j = first; j < cells.length; j++) if (!ds.columns[j - first]!.valid[r]) cells[j] = "NA";
    lines.push(cells.join(sep));
  }
  return (o.bom ? "\uFEFF" : "") + lines.join(o.lineEnding) + o.lineEnding;
}

/** Column-level difference of two datasets (compare schema / compare versions, U5.1–U5.2). */
export interface SchemaDiff {
  onlyA: string[];
  onlyB: string[];
  typeChanged: Array<{ name: string; a: string; b: string }>;
  same: string[];
  rowsA: number;
  rowsB: number;
}

export function schemaDiff(a: CanonicalDataset, b: CanonicalDataset): SchemaDiff {
  const tb = new Map(b.columns.map((c) => [c.meta.name, c.meta.storedType as string]));
  const ta = new Map(a.columns.map((c) => [c.meta.name, c.meta.storedType as string]));
  const out: SchemaDiff = { onlyA: [], onlyB: [], typeChanged: [], same: [], rowsA: a.rowIds.length, rowsB: b.rowIds.length };
  for (const [name, type] of ta) {
    const other = tb.get(name);
    if (other === undefined) out.onlyA.push(name);
    else if (other !== type) out.typeChanged.push({ name, a: type, b: other });
    else out.same.push(name);
  }
  for (const name of tb.keys()) if (!ta.has(name)) out.onlyB.push(name);
  return out;
}
