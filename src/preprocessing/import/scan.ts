/**
 * CSV scan: the separator, the header, the rows as texts, and what looks wrong in the file. No type is decided
 * here (commit.ts).
 */

import Papa from "papaparse";
import type { Detection } from "./number-format";
import {
  FACTORY_ESCAPE,
  FACTORY_HEADER_PRESENT,
  FACTORY_MISSING_TOKENS,
  FACTORY_QUOTE,
  FACTORY_TRIM,
} from "./defaults";

export type HeaderMode = "present" | "absent" | "auto";

export interface ScanOptions {
  /** "" = detect. */
  separator: string;
  header: HeaderMode;
  missingTokens?: readonly string[];
  trim?: boolean;
  quoteChar?: string;
  escapeChar?: string;
  /** Physical lines skipped before the header / first data line. */
  skipRows?: number;
  /** Rows dropped at the end of the data. */
  skipFooterRows?: number;
  /** Lines starting with this prefix are ignored. */
  commentPrefix?: string | null;
  /** Rows whose cells are all empty are kept (default: skipped and counted). */
  keepEmptyRows?: boolean;
}

export interface ScanDiagnostics {
  /** Data rows (0-based) with a different number of fields than the header. */
  raggedRows: number[];
  /** Of those: fewer fields (padded with missing values) and more non-empty fields (refused). */
  shortRows: number[];
  longRows: number[];
  /** Empty columns created by trailing separators in the header (no name, no value): dropped. */
  droppedTrailingColumns: number;
  /** Blank lines between data rows, skipped. */
  blankLines: number;
  /** Excel's first line "sep=X" was read and removed. */
  excelSepLine: string | null;
  /** Lines starting with "#" taken as comments (detected), or left as data because they contain separators. */
  commentLines: number;
  hashLinesKeptAsData: number;
  duplicateHeaders: Array<{ original: string; renamed: string }>;
  emptyHeaders: number[];
  parseErrors: string[];
}

export interface ScanResult {
  separator: string;
  headerPresent: boolean;
  columnNames: string[];
  /** Full data rows (trimmed per options); not yet typed. */
  rows: string[][];
  rowCount: number;
  missingTokens: readonly string[];
  trim: boolean;
  diagnostics: ScanDiagnostics;
  /** True when ragged rows stop the import: `raggedRows` says what to do with them. */
  blockedByRagged: boolean;
  /** Why the detected separator / header were chosen (absent when they were given). */
  detections: { separator?: Detection<string>; header?: Detection<boolean> };
  skipRows: number;
  skipFooterRows: number;
  commentPrefix: string | null;
  quoteChar: string;
  escapeChar: string;
}

/** How many different texts of a column are remembered while the file is read. */
const SHARED_CELLS = 1000;

const AUTO_DELIMITERS = [",", ";", "\t", "|"] as const;

/** Lines parsed per candidate when detecting the delimiter. */
const DELIMITER_SAMPLE_LINES = 50;

const DELIM_LABEL: Record<string, string> = { ",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe" };

/** Delimiter with confidence (share of sampled lines with the modal field count) and evidence. */
export function detectDelimiterDetailed(
  text: string,
  quoteChar: string = FACTORY_QUOTE,
  commentPrefix: string | null = null,
): Detection<string> {
  const sample = text.slice(0, 64_000);
  let best: string = ",";
  let bestKey: [number, number, number] = [-1, -1, -1];
  let bestLines = 0;
  for (const d of AUTO_DELIMITERS) {
    const parsed = Papa.parse<string[]>(sample, {
      delimiter: d,
      quoteChar,
      preview: DELIMITER_SAMPLE_LINES,
      skipEmptyLines: true,
      ...(commentPrefix ? { comments: commentPrefix } : {}),
    });
    const rows = parsed.data;
    if (rows.length === 0) continue;
    const freq = new Map<number, number>();
    for (const r of rows) freq.set(r.length, (freq.get(r.length) ?? 0) + 1);
    let mode = 1;
    let modeN = 0;
    for (const [len, c] of freq) {
      if (c > modeN || (c === modeN && len > mode)) {
        mode = len;
        modeN = c;
      }
    }
    const splits = mode > 1 ? 1 : 0;
    const key: [number, number, number] = [splits, modeN / rows.length, mode];
    if (
      key[0] > bestKey[0] ||
      (key[0] === bestKey[0] && key[1] > bestKey[1]) ||
      (key[0] === bestKey[0] && key[1] === bestKey[1] && key[2] > bestKey[2])
    ) {
      bestKey = key;
      best = d;
      bestLines = rows.length;
    }
  }
  if (bestKey[0] < 1) {
    return { value: ",", confidence: 0.3, evidence: "No candidate splits the lines; comma assumed (single column?)." };
  }
  const share = bestKey[1];
  return {
    value: best,
    confidence: share,
    evidence: `${Math.round(share * bestLines)} of ${bestLines} sampled lines split into ${bestKey[2]} fields with ${DELIM_LABEL[best] ?? `"${best}"`}.`,
  };
}

function detectHeaderDetailed(rows: string[][]): Detection<boolean> {
  const present = detectHeader(rows);
  return {
    value: present,
    confidence: rows.length < 2 ? 0.5 : 0.8,
    evidence: present
      ? "The first row has non-numeric cells where the second row is numeric (or no numeric evidence): treated as a header."
      : "The first two rows are fully numeric: no header.",
  };
}

function detectHeader(rows: string[][]): boolean {
  if (rows.length < 2) return FACTORY_HEADER_PRESENT;
  const first = rows[0]!;
  const second = rows[1]!;
  let firstNumeric = 0;
  let secondNumeric = 0;
  const n = Math.min(first.length, second.length);
  for (let i = 0; i < n; i++) {
    if (isFinite(Number(first[i])) && String(first[i]).trim() !== "") {
      firstNumeric++;
    }
    if (isFinite(Number(second[i])) && String(second[i]).trim() !== "") {
      secondNumeric++;
    }
  }
  return !(firstNumeric === n && secondNumeric === n);
}

function headerlessNames(count: number): string[] {
  return Array.from({ length: count }, (_, i) => `column_${i + 1}`);
}

function dedupeHeaders(names: string[]): {
  names: string[];
  duplicates: Array<{ original: string; renamed: string }>;
  emptyHeaders: number[];
} {
  const duplicates: Array<{ original: string; renamed: string }> = [];
  const emptyHeaders: number[] = [];
  const seen = new Map<string, number>();
  const out: string[] = [];
  for (let i = 0; i < names.length; i++) {
    let base = names[i]!.trim();
    if (base.length === 0) {
      base = `column_${i + 1}`;
      emptyHeaders.push(i);
    }
    const count = seen.get(base) ?? 0;
    seen.set(base, count + 1);
    if (count === 0) {
      out.push(base);
    } else {
      const renamed = `${base}_${count + 1}`;
      out.push(renamed);
      duplicates.push({ original: base, renamed });
      seen.set(renamed, 1);
    }
  }
  return { names: out, duplicates, emptyHeaders };
}

export function scanDataset(inputText: string, options: ScanOptions): ScanResult {
  let text = inputText;
  const trim = options.trim ?? FACTORY_TRIM;
  const missingTokens = options.missingTokens ?? FACTORY_MISSING_TOKENS;
  const quoteChar = options.quoteChar ?? FACTORY_QUOTE;
  const escapeChar = options.escapeChar ?? FACTORY_ESCAPE;

  // A tab is whitespace: trimming it would silently fall back to auto-detect.
  const skipRows = Math.max(0, Math.floor(options.skipRows ?? 0));
  const skipFooterRows = Math.max(0, Math.floor(options.skipFooterRows ?? 0));
  let commentPrefix = options.commentPrefix ? options.commentPrefix : null;
  // Line endings: CRLF, LF, CR and any mixture read the same.
  text = text.replace(/\r\n?/g, "\n");
  if (skipRows > 0) {
    // Drop physical lines (title blocks, notes) before the header.
    let pos = 0;
    for (let k = 0; k < skipRows && pos >= 0; k++) {
      const nl = text.indexOf("\n", pos);
      pos = nl < 0 ? text.length : nl + 1;
    }
    text = text.slice(pos);
  }

  // Excel's first line "sep=;" names the separator.
  let excelSepLine: string | null = null;
  const sepLine = /^[ \t]*"?sep=(.)"?[ \t]*\n/i.exec(text);
  if (sepLine) {
    excelSepLine = sepLine[1]!;
    text = text.slice(sepLine[0].length);
  }
  // "#" comment lines: taken as comments only when none of them holds a separator.
  let commentLines = 0;
  let hashLinesKeptAsData = 0;
  if (!commentPrefix) {
    const hash = text.split("\n").filter((l) => l.trimStart().startsWith("#"));
    if (hash.length) {
      if (hash.every((l) => !/[,;\t|]/.test(l))) {
        commentPrefix = "#";
        commentLines = hash.length;
      } else hashLinesKeptAsData = hash.length;
    }
  } else commentLines = text.split("\n").filter((l) => l.startsWith(commentPrefix!)).length;
  // Papa's comment option needs the prefix at the very start of the line.
  if (commentPrefix === "#") text = text.replace(/^[ \t]+#/gm, "#");

  // A tab is whitespace: trimming it would silently fall back to auto-detect.
  const userSep = options.separator.includes("\t") ? "\t" : (options.separator.trim() || excelSepLine || "");
  const detections: ScanResult["detections"] = {};
  let separator: string;
  if (userSep.length > 0) {
    separator = userSep;
  } else {
    detections.separator = detectDelimiterDetailed(text, quoteChar, commentPrefix);
    separator = detections.separator.value;
  }
  if (excelSepLine && !(options.separator.trim().length > 0 || options.separator.includes("\t"))) {
    detections.separator = { value: separator, confidence: 1, evidence: `The first line "sep=${excelSepLine}" (written by Excel) names the separator.` } as Detection<string>;
  }

  const parsed = Papa.parse<string[]>(text, {
    delimiter: separator,
    header: false,
    skipEmptyLines: false,
    dynamicTyping: false,
    quoteChar,
    escapeChar,
    ...(commentPrefix ? { comments: commentPrefix } : {}),
  });

  const parseErrors: string[] = [];
  for (const e of parsed.errors.slice(0, 50)) {
    parseErrors.push(`${e.type}: ${e.message} (row ${e.row})`);
  }

  const all = parsed.data as string[][];
  const nonEmpty = (r: string[]) => r.some((c) => String(c ?? "").trim().length > 0);
  // Blank lines between the first and the last data line are skipped and counted.
  let first = all.findIndex(nonEmpty);
  let last = all.length - 1;
  while (last >= 0 && !nonEmpty(all[last]!)) last--;
  let blankLines = 0;
  if (first >= 0) for (let i = first; i <= last; i++) if (!nonEmpty(all[i]!)) blankLines++;
  if (first < 0) first = 0;
  // The last record of a text that ends with a line break is not a row.
  let rawRows = options.keepEmptyRows && all.some(nonEmpty) ? all.filter((r, i) => i < all.length - 1 || r.length > 1 || nonEmpty(r)) : all.filter(nonEmpty);
  if (skipFooterRows > 0) rawRows = rawRows.slice(0, Math.max(0, rawRows.length - skipFooterRows));

  let headerPresent = options.header === "present";
  if (options.header === "auto") {
    detections.header = detectHeaderDetailed(rawRows);
    headerPresent = detections.header.value;
  }

  let columnNames: string[];
  let dataRows: string[][];
  let duplicateHeaders: Array<{ original: string; renamed: string }> = [];
  let emptyHeaders: number[] = [];
  let droppedTrailingColumns = 0;
  if (headerPresent && rawRows.length > 0) {
    // Trailing separators in the header: unnamed columns at the end with no value in any
    // row are dropped; with values they are kept (named col_<n>) and reported.
    const header = rawRows[0]!.map((c) => String(c ?? ""));
    while (header.length > 1 && header[header.length - 1]!.trim() === "") {
      const k = header.length - 1;
      if (rawRows.slice(1).some((r) => String(r[k] ?? "").trim() !== "")) break;
      header.pop();
      droppedTrailingColumns++;
    }
    const deduped = dedupeHeaders(header);
    columnNames = deduped.names;
    dataRows = rawRows.slice(1);
    duplicateHeaders = deduped.duplicates;
    emptyHeaders = deduped.emptyHeaders;
  } else {
    const width = rawRows.reduce((m, r) => Math.max(m, r.length), 0);
    columnNames = headerlessNames(width);
    dataRows = rawRows;
  }

  const width = columnNames.length;
  const raggedRows: number[] = [];
  const shortRows: number[] = [];
  const longRows: number[] = [];
  // A text that comes back in a column is kept once. A column with many different texts is not followed.
  const known: Array<Map<string, string> | null> = columnNames.map(() => new Map());
  const rows: string[][] = dataRows.map((row, idx) => {
    // Extra fields that are all empty are trailing separators, not data.
    let n = row.length;
    while (n > width && String(row[n - 1] ?? "").trim() === "") n--;
    if (n < width) {
      raggedRows.push(idx);
      shortRows.push(idx);
    } else if (n > width) {
      raggedRows.push(idx);
      longRows.push(idx);
    }
    const cells = Array.from({ length: width }, (_, i) => {
      let cell = String(row[i] ?? "");
      if (trim) cell = cell.trim();
      const seen = known[i];
      if (!seen) return cell;
      const same = seen.get(cell);
      if (same !== undefined) return same;
      if (seen.size < SHARED_CELLS) seen.set(cell, cell);
      else known[i] = null;
      return cell;
    });
    return cells;
  });

  return {
    separator,
    headerPresent,
    columnNames,
    rows,
    rowCount: rows.length,
    missingTokens,
    trim,
    diagnostics: {
      raggedRows,
      shortRows,
      longRows,
      droppedTrailingColumns,
      blankLines,
      excelSepLine,
      commentLines,
      hashLinesKeptAsData,
      duplicateHeaders,
      emptyHeaders,
      parseErrors,
    },
    blockedByRagged: raggedRows.length > 0,
    detections,
    skipRows,
    skipFooterRows,
    commentPrefix,
    quoteChar,
    escapeChar,
  };
}

export function isMissingToken(
  cell: string,
  missingTokens: readonly string[],
): boolean {
  return missingTokens.includes(cell);
}
