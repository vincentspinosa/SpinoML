/**
 * Import page logic (UI plan U6), kept free of Preact so it is unit-tested directly:
 * draft settings → engine import (`importCsvBytes`, then `commitScan` again with the user's type
 * overrides) → findings, NA-token proposals, override reconciliation (audit 2.2 safeguard),
 * column renames / exclusions applied to the committed dataset.
 */
import { importCsvBytes, type ImportFileResult } from "../preprocessing/import/import-file";
import { commitScan, prepareColumn, resolveFormatContext, type ColumnTypeOverride, type CommitFailure, type CommitSuccess, type RaggedPolicy } from "../preprocessing/import/commit";
import { FACTORY_IMPORT_SETTINGS, type ImportSettings } from "../preprocessing/import/settings";
import type { ImportEncoding } from "../preprocessing/import/encoding";
import type { DecimalMark, ThousandsSeparator } from "../preprocessing/import/number-format";
import type { DateFormatId } from "../preprocessing/import/dates";
import type { ScanResult } from "../preprocessing/import/scan";
import { decodeCsvBytes, detectEncoding } from "../preprocessing/import/encoding";
import { parseRawText } from "../preprocessing/fix/raw-dataset";
import type { RawTable } from "../preprocessing/fix/steps";
import { collectFloatIssues, DEFAULT_NUMERIC_COMMIT_POLICY, type NumericCommitPolicy } from "../preprocessing/import/numeric-tokens";
import type { CanonicalDataset, StoredColumnType } from "../dataset/types";
import { createDataset } from "../dataset/canonical";
import type { AutomationValue } from "./automation";
import type { Workspace } from "../workspace/workspace";

export interface ImportDraftSettings {
  encoding: AutomationValue<ImportEncoding>;
  separator: AutomationValue<string>;
  header: AutomationValue<boolean>;
  decimal: AutomationValue<DecimalMark>;
  thousands: AutomationValue<ThousandsSeparator>;
  quoteChar: string;
  escapeChar: string;
  skipRows: number;
  skipFooterRows: number;
  commentPrefix: string;
  trim: boolean;
  missingTokens: string[];
  dateFormat: DateFormatId;
  columnDateFormats: Record<string, DateFormatId>;
  raggedPolicy: RaggedPolicy;
}

export interface TypeOverride {
  type: StoredColumnType;
  /** Inferred type when the override was made (re-scan safeguard: same type family only). */
  baseType: StoredColumnType;
  convertFailuresToMissing: boolean;
}

export interface ColumnChoice {
  include: boolean;
  rename: string;
}

/** Per-column numeric policies (audit 2.7) with a global default. Lossy choices are re-confirmed when reapplied (2.11). */
export interface NumericRule {
  /** Tokens below the smallest double: store as 0. */
  underflow: boolean;
  /** More digits than a double holds: round to the nearest double. */
  excess: boolean;
  /** Tokens that are not numbers (after a type change to Float): make them missing. */
  invalid: boolean;
}

export interface NumericChoices {
  global: NumericRule;
  columns: Record<string, Partial<NumericRule>>;
}

export const DEFAULT_NUMERIC_CHOICES: NumericChoices = { global: { underflow: false, excess: false, invalid: false }, columns: {} };

export function ruleFor(n: NumericChoices, column: string): NumericRule {
  return { ...n.global, ...n.columns[column] };
}

/** Cells of a Float column each policy would affect, with examples (shown before commit). */
export interface NumericIssueCounts {
  underflow: { count: number; examples: string[] };
  excess: { count: number; examples: string[] };
  invalid: { count: number; examples: string[] };
  overflow: { count: number; examples: string[] };
}

export function numericPolicyOf(n: NumericChoices, columns: readonly string[], lossyOverrides: readonly string[]): NumericCommitPolicy {
  const pick = (k: keyof NumericRule) => columns.filter((c) => ruleFor(n, c)[k]);
  return {
    ...DEFAULT_NUMERIC_COMMIT_POLICY,
    acceptUnderflowColumns: pick("underflow"),
    acceptExcessPrecisionColumns: pick("excess"),
    invalidToMissingColumns: [...new Set([...pick("invalid"), ...lossyOverrides])],
  };
}

/** Preview import: never blocked by numeric policies, so the columns table always appears. */
const PREVIEW_POLICY: NumericCommitPolicy = { ...DEFAULT_NUMERIC_COMMIT_POLICY, acceptUnderflowColumns: "*", acceptExcessPrecisionColumns: "*" };

const AUTO = <T>(): AutomationValue<T> => ({ mode: "auto", value: null });

export function defaultDraftSettings(): ImportDraftSettings {
  return {
    encoding: AUTO(),
    separator: AUTO(),
    header: AUTO(),
    decimal: AUTO(),
    thousands: AUTO(),
    quoteChar: FACTORY_IMPORT_SETTINGS.quoteChar,
    escapeChar: FACTORY_IMPORT_SETTINGS.escapeChar,
    skipRows: 0,
    skipFooterRows: 0,
    commentPrefix: "",
    trim: true,
    missingTokens: [...FACTORY_IMPORT_SETTINGS.missingTokens],
    dateFormat: FACTORY_IMPORT_SETTINGS.dateFormat,
    columnDateFormats: {},
    raggedPolicy: "pad_missing",
  };
}

const manualOr = <T>(v: AutomationValue<T>): T | "auto" => (v.mode === "manual" && v.value !== null ? v.value : "auto");

/** Draft → engine ImportSettings ("auto" wherever the field follows the detection). */
export function engineSettings(d: ImportDraftSettings): ImportSettings {
  const header = manualOr(d.header);
  return {
    ...FACTORY_IMPORT_SETTINGS,
    encoding: manualOr(d.encoding),
    separator: manualOr(d.separator),
    header: header === "auto" ? "auto" : header ? "present" : "absent",
    decimal: manualOr(d.decimal),
    thousands: manualOr(d.thousands),
    quoteChar: d.quoteChar || '"',
    escapeChar: d.escapeChar || d.quoteChar || '"',
    skipRows: Math.max(0, Math.floor(d.skipRows) || 0),
    skipFooterRows: Math.max(0, Math.floor(d.skipFooterRows) || 0),
    commentPrefix: d.commentPrefix ? d.commentPrefix : null,
    trim: d.trim,
    missingTokens: d.missingTokens,
    dateFormat: d.dateFormat,
    columnDateFormats: d.columnDateFormats,
  };
}

export function typeFamily(t: StoredColumnType): "numeric" | "text" | "temporal" {
  if (t === "Integer" || t === "Float" || t === "Boolean") return "numeric";
  if (t === "Date" || t === "Datetime") return "temporal";
  return "text";
}

/** Overrides kept after a re-scan: the column still exists and its inferred type is in the same family. */
export function reconcileOverrides(overrides: Record<string, TypeOverride>, inferred: ReadonlyMap<string, StoredColumnType>): { kept: Record<string, TypeOverride>; dropped: Array<{ name: string; reason: "missing" | "family" }> } {
  const kept: Record<string, TypeOverride> = {};
  const dropped: Array<{ name: string; reason: "missing" | "family" }> = [];
  for (const [name, o] of Object.entries(overrides)) {
    const now = inferred.get(name);
    if (now === undefined) dropped.push({ name, reason: "missing" });
    else if (typeFamily(now) !== typeFamily(o.baseType)) dropped.push({ name, reason: "family" });
    else kept[name] = now === o.baseType ? o : { ...o, baseType: now };
  }
  return { kept, dropped };
}

/** Authoritative overrides: kept for every column that exists (a missing name is reported). */
function explicitOverrides(overrides: Record<string, TypeOverride>, inferred: ReadonlyMap<string, StoredColumnType>): { kept: Record<string, TypeOverride>; dropped: Array<{ name: string; reason: "missing" | "family" }> } {
  const kept: Record<string, TypeOverride> = {};
  const dropped: Array<{ name: string; reason: "missing" | "family" }> = [];
  for (const [name, o] of Object.entries(overrides)) {
    const now = inferred.get(name);
    if (now === undefined) dropped.push({ name, reason: "missing" });
    else kept[name] = { ...o, baseType: now };
  }
  return { kept, dropped };
}

export interface ImportOutcome {
  base: ImportFileResult;
  /** Types the engine inferred, before the user's overrides. */
  inferred: Map<string, StoredColumnType>;
  /** The commit with overrides and numeric policies (= base.commit when nothing applies). */
  final: CommitSuccess | CommitFailure | null;
  kept: Record<string, TypeOverride>;
  dropped: Array<{ name: string; reason: "missing" | "family" }>;
  /** Float columns with tokens a numeric policy decides about. */
  numericIssues: Record<string, NumericIssueCounts>;
  /** Built from the first part of a large file only (the full read runs in the background). */
  partial?: { rows: number };
}

function counts(list: Array<{ token: string }>): { count: number; examples: string[] } {
  return { count: list.length, examples: [...new Set(list.map((x) => x.token))].slice(0, 3) };
}

/**
 * Settings the Import page does not show (the Node.js SDK sets them): engine fields merged over the
 * draft's, and type overrides that are authoritative (kept for any column that exists, whatever
 * the inferred type; the page's overrides follow the re-scan safeguard instead).
 */
export interface ImportExtras {
  settings?: Partial<ImportSettings>;
  explicitOverrides?: boolean;
}

export async function runImport(
  bytes: Uint8Array,
  d: ImportDraftSettings,
  overrides: Record<string, TypeOverride>,
  datasetId: string,
  numeric: NumericChoices = DEFAULT_NUMERIC_CHOICES,
  onStage?: (stage: "read" | "types" | "done") => void,
  extras: ImportExtras = {},
): Promise<ImportOutcome> {
  const settings: ImportSettings = { ...engineSettings(d), ...extras.settings };
  const commitOpts = { datasetId, raggedPolicy: d.raggedPolicy, idColumnPolicy: "do_not_delete" as const };
  onStage?.("read");
  const base = await importCsvBytes(bytes, settings, { ...commitOpts, numericPolicy: PREVIEW_POLICY });
  const inferred = new Map<string, StoredColumnType>();
  if (!base.ok) return { base, inferred, final: null, kept: {}, dropped: [], numericIssues: {} };
  onStage?.("types");
  for (const inf of base.commit.inferences) inferred.set(inf.columnName, inf.storedType);
  const { kept, dropped } = extras.explicitOverrides ? explicitOverrides(overrides, inferred) : reconcileOverrides(overrides, inferred);
  const list: ColumnTypeOverride[] = Object.entries(kept)
    .filter(([name, o]) => o.type !== inferred.get(name))
    .map(([columnName, o]) => ({ columnName, storedType: o.type, convertFailuresToMissing: o.convertFailuresToMissing }));
  const format = {
    decimal: base.resolved.decimal,
    thousands: base.resolved.thousands,
    columnMissingTokens: settings.columnMissingTokens,
    booleanTokens: extras.settings?.booleanTokens ?? ("auto" as const),
    columnBooleanTokens: settings.columnBooleanTokens,
    numericAffixes: base.resolved.numericAffixes,
    columnDateFormats: settings.columnDateFormats,
  };
  // Cells each numeric policy would affect, per column that will be stored as Float.
  const scan = base.scan;
  const ctx = resolveFormatContext(scan, { format });
  const numericIssues: Record<string, NumericIssueCounts> = {};
  scan.columnNames.forEach((name, c) => {
    const type = kept[name]?.type ?? inferred.get(name);
    if (type !== "Float") return;
    const p = prepareColumn(scan, scan.rows, c, name, ctx, settings.dateFormat, []);
    const iss = collectFloatIssues(name, p.tokens.filter((_t, i) => !p.isMiss(p.rawTokens[i] ?? "")), [], ".");
    if (iss.underflow.length || iss.excessPrecision.length || iss.invalid.length || iss.overflow.length) {
      numericIssues[name] = { underflow: counts(iss.underflow), excess: counts(iss.excessPrecision), invalid: counts(iss.invalid), overflow: counts(iss.overflow) };
    }
  });
  if (!list.length && !Object.keys(numericIssues).length) {
    onStage?.("done");
    return { base, inferred, final: base.commit, kept, dropped, numericIssues };
  }
  const final = await commitScan(scan, {
    ...commitOpts,
    overrides: list,
    // The user's numeric policies; a lossy type change the user confirmed also makes invalid tokens missing.
    numericPolicy: numericPolicyOf(numeric, scan.columnNames, list.filter((o) => o.convertFailuresToMissing).map((o) => o.columnName)),
    dateFormat: settings.dateFormat,
    format,
  });
  onStage?.("done");
  return { base, inferred, final, kept, dropped, numericIssues };
}

/** First part of a large file (whole lines), for an immediate preview while the full read runs. */
export function headBytes(bytes: Uint8Array, limit = 512 * 1024): Uint8Array | null {
  if (bytes.length <= limit) return null;
  // UTF-16 files: no byte-level cut (a line break is two bytes).
  if ((bytes[0] === 0xff && bytes[1] === 0xfe) || (bytes[0] === 0xfe && bytes[1] === 0xff)) return null;
  const end = bytes.lastIndexOf(0x0a, limit);
  return end > 0 ? bytes.subarray(0, end + 1) : null;
}

/** Tokens that often mean "missing" but are not in the list yet, with their counts (never applied by themselves). */
export const NA_CANDIDATES = ["NA", "N/A", "n/a", "na", "NaN", "nan", "null", "NULL", "Null", "None", "none", "-", "--", "?", ".", "#N/A", "missing", "unknown", "-999", "-9999", "999", "9999"] as const;

export function naProposals(scan: ScanResult, current: readonly string[]): Array<{ token: string; count: number; columns: string[] }> {
  const have = new Set(current.map((x) => x.trim()));
  const want = new Set<string>(NA_CANDIDATES.filter((c) => !have.has(c)));
  const counts = new Map<string, Map<number, number>>();
  for (const row of scan.rows) {
    for (let j = 0; j < row.length; j++) {
      const v = (row[j] ?? "").trim();
      if (!want.has(v)) continue;
      const per = counts.get(v) ?? new Map<number, number>();
      per.set(j, (per.get(j) ?? 0) + 1);
      counts.set(v, per);
    }
  }
  // A numeric code (999, -9999) is an ordinary value when it appears once; a missing-value code repeats.
  const isNumericCode = (t: string) => /^-?9+$/.test(t);
  const out: Array<{ token: string; count: number; columns: string[] }> = [];
  for (const [token, per] of counts) {
    const cols = [...per.entries()].filter(([, n]) => !isNumericCode(token) || n >= 2).sort((a, b) => a[0] - b[0]);
    if (!cols.length) continue;
    out.push({ token, count: cols.reduce((a, [, n]) => a + n, 0), columns: cols.map(([j]) => scan.columnNames[j] ?? `col_${j + 1}`) });
  }
  return out.sort((a, b) => b.count - a.count);
}

/** First distinct non-empty raw values of a column (preview rows). */
export function sampleValues(scan: ScanResult, column: number, n = 3): string[] {
  const out: string[] = [];
  for (const r of scan.previewRows) {
    const v = (r[column] ?? "").trim();
    if (v && !out.includes(v)) out.push(v);
    if (out.length >= n) break;
  }
  return out;
}

export function choiceProblems(names: readonly string[], choices: Record<string, ColumnChoice>): string[] {
  const out: string[] = [];
  const finals = names.filter((n) => choices[n]?.include !== false).map((n) => (choices[n]?.rename ?? n).trim());
  if (!finals.length) out.push("Choose at least one column to import.");
  if (finals.some((n) => !n)) out.push("A column name cannot be empty.");
  const seen = new Set<string>();
  const dup = new Set<string>();
  for (const n of finals) (seen.has(n) ? dup : seen).add(n);
  if (dup.size) out.push(`Two columns would have the same name: ${[...dup].join(", ")}.`);
  return out;
}

/** Apply renames and exclusions to the committed dataset (same id, new fingerprint). */
export async function applyColumnChoices(ds: CanonicalDataset, choices: Record<string, ColumnChoice>): Promise<CanonicalDataset> {
  const changed = ds.columns.some((c) => choices[c.meta.name] && (choices[c.meta.name]!.include === false || choices[c.meta.name]!.rename.trim() !== c.meta.name));
  if (!changed) return ds;
  const problems = choiceProblems(ds.columns.map((c) => c.meta.name), choices);
  if (problems.length) throw new Error(problems.join(" "));
  const columns = ds.columns
    .filter((c) => choices[c.meta.name]?.include !== false)
    .map((c) => {
      const ch = choices[c.meta.name];
      return ch && ch.rename.trim() !== c.meta.name ? { ...c, meta: { ...c.meta, name: ch.rename.trim() } } : c;
    });
  return createDataset({ id: ds.id, columns, rowCount: ds.rowIds.length, rowIds: ds.rowIds, version: ds.version, parentFingerprint: ds.parentFingerprint, ...(ds.rowProvenance ? { rowProvenance: ds.rowProvenance } : {}) });
}

export function uniqueDatasetId(ws: Workspace, fileName: string): string {
  const stem = fileName.replace(/\.[^.]+$/, "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 32) || "dataset";
  let id = stem;
  for (let k = 2; ws.datasets.has(id); k++) id = `${stem}-${k}`;
  return id;
}

export async function sha256OfBytes(bytes: Uint8Array): Promise<string | null> {
  try {
    const d = await crypto.subtle.digest("SHA-256", bytes as Uint8Array<ArrayBuffer>);
    return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("");
  } catch {
    return null;
  }
}

/** The file's fields as read, when the scan read them but could not type them (a "breaking" problem: "Needs fixing"). */
export function isBreaking(out: ImportOutcome | null | undefined): boolean {
  return !!out && !out.partial && !out.base.ok && out.base.stage === "commit" && !!out.base.scan;
}

/** The fields as written (ragged rows whole), read with the layout the scan resolved: the table Fix Dataset repairs. */
export function rawTableOfScan(bytes: Uint8Array, draft: ImportDraftSettings, scan: ScanResult): RawTable {
  const decoded = decodeCsvBytes(bytes, (draft.encoding.mode === "manual" ? draft.encoding.value : null) ?? detectEncoding(bytes).value);
  return decoded.ok
    ? parseRawText(decoded.text, { separator: scan.separator, quoteChar: scan.quoteChar, headerPresent: scan.headerPresent, skipRows: scan.skipRows, skipFooterRows: scan.skipFooterRows, commentPrefix: scan.commentPrefix, trim: scan.trim })
    : { columns: [...scan.columnNames], rows: scan.rows.map((row) => [...row]) };
}

/** The file name of the tutorial dataset (its text is embedded by the build). */
export const TUTORIAL_FILE_NAME = "breast-cancer-dataset.csv";
