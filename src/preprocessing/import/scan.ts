/**
 * CSV scan (P-01, F-43). Must only run after the user clicks "Scan dataset".
 */

import Papa from "papaparse";
import type { Detection } from "./number-format";
import {
  FACTORY_ESCAPE,
  FACTORY_HEADER_PRESENT,
  FACTORY_MISSING_TOKENS,
  FACTORY_PREVIEW_ROWS,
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
  /** Physical lines skipped before the header / first data line (IMP-05). */
  skipRows?: number;
  /** Rows dropped at the end of the data (IMP-05). */
  skipFooterRows?: number;
  /** Lines starting with this prefix are ignored (IMP-05). */
  commentPrefix?: string | null;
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
  previewRows: string[][];
  rowCount: number;
  delimiterSource: "user" | "detected";
  headerSource: "user" | "detected";
  missingTokens: readonly string[];
  trim: boolean;
  diagnostics: ScanDiagnostics;
  /** True when ragged rows block commit until user chooses pad or reject. */
  blockedByRagged: boolean;
  /** Why the detected separator / header were chosen (absent when user-set). */
  detections: { separator?: Detection<string>; header?: Detection<boolean> };
  skipRows: number;
  skipFooterRows: number;
  commentPrefix: string | null;
  quoteChar: string;
  escapeChar: string;
}

const AUTO_DELIMITERS = [",", ";", "\t", "|"] as const;

/** Lines parsed per candidate when detecting the delimiter. */
const DELIMITER_SAMPLE_LINES = 50;

/**
 * Choose the delimiter that splits the first lines into the most consistent
 * number of fields (each candidate parsed with Papa Parse, so quoted fields
 * containing other candidates do not count). Score = share of sampled lines
 * having the modal field count; a candidate whose modal count is 1 never wins
 * over one that actually splits. Ties → more fields, then AUTO_DELIMITERS order.
 */
export function detectDelimiter(text: string, quoteChar: string = FACTORY_QUOTE): string {
  return detectDelimiterDetailed(text, quoteChar).value;
}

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
      base = `col_${i + 1}`;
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
  // Line endings: CRLF, LF, CR and any mixture read the same (MVP plan 4.2 case 4).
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

  // Excel's first line "sep=;" names the separator (case 6).
  let excelSepLine: string | null = null;
  const sepLine = /^[ \t]*"?sep=(.)"?[ \t]*\n/i.exec(text);
  if (sepLine) {
    excelSepLine = sepLine[1]!;
    text = text.slice(sepLine[0].length);
  }
  // "#" comment lines (case 8): taken as comments only when none of them holds a separator.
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
  const delimiterSource = options.separator.trim().length > 0 || options.separator.includes("\t") ? "user" : "detected";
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
  // Blank lines between the first and the last data line are skipped and counted (case 7).
  let first = all.findIndex(nonEmpty);
  let last = all.length - 1;
  while (last >= 0 && !nonEmpty(all[last]!)) last--;
  let blankLines = 0;
  if (first >= 0) for (let i = first; i <= last; i++) if (!nonEmpty(all[i]!)) blankLines++;
  if (first < 0) first = 0;
  let rawRows = all.filter(nonEmpty);
  if (skipFooterRows > 0) rawRows = rawRows.slice(0, Math.max(0, rawRows.length - skipFooterRows));

  let headerPresent: boolean;
  let headerSource: "user" | "detected";
  if (options.header === "present") {
    headerPresent = true;
    headerSource = "user";
  } else if (options.header === "absent") {
    headerPresent = false;
    headerSource = "user";
  } else {
    detections.header = detectHeaderDetailed(rawRows);
    headerPresent = detections.header.value;
    headerSource = "detected";
  }

  let columnNames: string[];
  let dataRows: string[][];
  let duplicateHeaders: Array<{ original: string; renamed: string }> = [];
  let emptyHeaders: number[] = [];
  let droppedTrailingColumns = 0;
  if (headerPresent && rawRows.length > 0) {
    // Trailing separators in the header (case 1): unnamed columns at the end with no value in any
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
  const rows: string[][] = dataRows.map((row, idx) => {
    // Extra fields that are all empty are trailing separators, not data (case 1 on data rows).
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
      return cell;
    });
    return cells;
  });

  return {
    separator,
    headerPresent,
    columnNames,
    rows,
    previewRows: rows.slice(0, FACTORY_PREVIEW_ROWS),
    rowCount: rows.length,
    delimiterSource,
    headerSource,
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
