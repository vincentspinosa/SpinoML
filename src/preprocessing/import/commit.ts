/**
 * A scanned CSV → a canonical columnar dataset: the type of each column (given, or inferred), its values, what
 * could not be converted. Nothing is read again.
 */

import {
  createDataset,
  isIdentifierLike,
} from "../../dataset/canonical";
import type {
  CanonicalDataset,
  ColumnData,
  ColumnMeta,
  DatetimeValue,
  StoredColumnType,
} from "../../dataset/types";
import {
  BOOLEAN_FALSE,
  BOOLEAN_TRUE,
  INT64_MAX,
  INT64_MIN,
} from "./defaults";
import { inferColumnType, isIdentifierName, FACTORY_BOOLEAN_SETS, type BooleanSets } from "./infer";
import {
  detectNumberFormat,
  detectNumericAffix,
  normalizeNumberToken,
  type DecimalMark,
  type NumberFormat,
  type NumericAffix,
  type ThousandsSeparator,
} from "./number-format";
import {
  KNOWN_BOOLEAN_PAIRS,
  own,
  type Auto,
  type BooleanTokens,
  type ImportDetections,
  type ImportSettings,
} from "./settings";
import type { ScanResult } from "./scan";
import { isMissingToken } from "./scan";
import { dateReadings } from "../fix/steps";
import {
  DATE_FORMATS,
  FACTORY_DATE_FORMAT,
  parseDateWithFormat,
  parseDatetimeToken,
  type DateFormatId,
} from "./dates";
import {
  DEFAULT_NUMERIC_COMMIT_POLICY,
  collectFloatIssues,
  gateFloatIssues,
  classifyFloatToken,
  type NumericCommitPolicy,
} from "./numeric-tokens";

export type RaggedPolicy = "pad_missing" | "reject";

export interface ColumnTypeOverride {
  columnName: string;
  storedType: StoredColumnType;
  /**
   * When true, values that cannot convert become missing (the caller asked for it). When false, a
   * conversion failure stops the import.
   */
  convertFailuresToMissing: boolean;
}

export interface CommitOptions {
  datasetId: string;
  raggedPolicy: RaggedPolicy;
  /** Per-column overrides; unspecified columns use inference. */
  overrides?: ColumnTypeOverride[];
  /**
   * ID-column deletion — never automatic. Only deletes when policy is
   * delete_selected and selectedIdColumn is set.
   */
  idColumnPolicy: "do_not_delete" | "delete_selected";
  selectedIdColumn?: string | null;
  /** explicit date format (factory ISO). */
  dateFormat?: DateFormatId;
  /** numeric overflow / underflow / invalid policy. */
  numericPolicy?: NumericCommitPolicy;
  /**
   * Number / token formats. Unset fields: decimal and
   * thousands "auto", affixes
   * and boolean tokens "auto".
   */
  format?: Partial<
    Pick<
      ImportSettings,
      "decimal" | "thousands" | "columnMissingTokens" | "booleanTokens" | "columnBooleanTokens" | "numericAffixes" | "columnDateFormats"
    >
  >;
}

export interface CommitFailure {
  ok: false;
  errors: string[];
  /** Row indices (0-based data rows) that failed conversion, by column name. */
  failingRows?: Record<string, number[]>;
}

export interface CommitSuccess {
  ok: true;
  dataset: CanonicalDataset;
  inferences: Array<{
    columnName: string;
    storedType: StoredColumnType;
    inferenceLabel: string;
    rule: string;
    identifierLike: boolean;
    overridden: boolean;
    /** Decimal / thousands / affix normalization was applied to this column. */
    numberFormatApplied: boolean;
  }>;
  warnings: string[];
  /** What every "auto" setting resolved to, with evidence. */
  detections: ImportDetections;
  /** Explicit values used (store with the dataset for identical re-import). */
  resolvedFormat: {
    decimal: DecimalMark;
    thousands: ThousandsSeparator;
    numericAffixes: Record<string, NumericAffix>;
    booleanTokens: Record<string, BooleanTokens>;
  };
}

export type CommitResult = CommitSuccess | CommitFailure;

function parseBoolean(tok: string, sets: BooleanSets = FACTORY_BOOLEAN_SETS): boolean | null {
  const t = tok.trim().toLowerCase();
  if (sets.true.has(t)) return true;
  if (sets.false.has(t)) return false;
  return null;
}

/** Boolean token sets for one column. */
function resolveBooleans(
  name: string,
  present: string[],
  setting: Auto<BooleanTokens>,
  detections: ImportDetections,
): { sets: BooleanSets; resolved: BooleanTokens | null } {
  if (setting !== "auto") {
    const t = setting.true.map((v) => v.toLowerCase());
    const f = setting.false.map((v) => v.toLowerCase());
    return { sets: { true: new Set(t), false: new Set(f) }, resolved: { true: t, false: f } };
  }
  const distinct = new Set(present.map((t) => t.trim().toLowerCase()));
  if (distinct.size === 0 || distinct.size > 2) return { sets: FACTORY_BOOLEAN_SETS, resolved: null };
  const allFactory = [...distinct].every((v) => BOOLEAN_TRUE.has(v) || BOOLEAN_FALSE.has(v));
  if (allFactory) return { sets: FACTORY_BOOLEAN_SETS, resolved: null };
  for (const [tv, fv] of KNOWN_BOOLEAN_PAIRS) {
    if ([...distinct].every((v) => v === tv || v === fv)) {
      detections.booleanTokens[name] = {
        value: { true: [tv], false: [fv] },
        confidence: distinct.size === 2 ? 1 : 0.7,
        evidence:
          distinct.size === 2
            ? `Only "${tv}" and "${fv}" occur: read as true / false.`
            : `Only "${[...distinct][0]}" occurs; read as one side of "${tv}/${fv}". Override if this is not a yes/no column.`,
      };
      return { sets: { true: new Set([tv]), false: new Set([fv]) }, resolved: { true: [tv], false: [fv] } };
    }
  }
  return { sets: FACTORY_BOOLEAN_SETS, resolved: null };
}

function parseInteger(tok: string): bigint | null {
  const t = tok.trim();
  if (!/^-?\d+$/.test(t) || /^-?0\d/.test(t)) return null;
  try {
    const v = BigInt(t);
    if (v < INT64_MIN || v > INT64_MAX) return null;
    return v;
  } catch {
    return null;
  }
}

function parseFloatToken(
  tok: string,
  decimal: string,
  opts: {
    acceptUnderflow: boolean;
    acceptExcess: boolean;
    invalidToMissing: boolean;
  },
): { ok: true; value: number } | { ok: false; kind: string } {
  const report = classifyFloatToken(tok, decimal);
  switch (report.kind) {
    case "ok":
    case "infinity":
      return { ok: true, value: report.value! };
    case "underflow":
      if (opts.acceptUnderflow) return { ok: true, value: 0 };
      return { ok: false, kind: "underflow" };
    case "excess_precision":
      if (opts.acceptExcess) return { ok: true, value: report.value! };
      return { ok: false, kind: "excess_precision" };
    case "overflow":
      return { ok: false, kind: "overflow" };
    case "invalid":
      if (opts.invalidToMissing) return { ok: false, kind: "invalid" };
      return { ok: false, kind: "invalid" };
  }
}

function parseDate(tok: string, dateFormat: DateFormatId): string | null {
  return parseDateWithFormat(tok, dateFormat);
}

function parseDatetime(
  tok: string,
  dateFormat: DateFormatId,
): DatetimeValue | null {
  return parseDatetimeToken(tok, dateFormat);
}

/** Number format, affix and boolean settings resolved for one scan (shared by preview and commit). */
export interface FormatContext {
  fmtOpt: NonNullable<CommitOptions["format"]>;
  fmt: NumberFormat;
  detections: ImportDetections;
  resolvedAffixes: Record<string, NumericAffix>;
  resolvedBooleans: Record<string, BooleanTokens>;
  affixSetting: ImportSettings["numericAffixes"];
  booleanSetting: Auto<BooleanTokens>;
}

export function resolveFormatContext(
  scan: ScanResult,
  options: Pick<CommitOptions, "format">,
): FormatContext {
  const fmtOpt = options.format ?? {};
  const detections: ImportDetections = { numericAffixes: {}, booleanTokens: {} };
  const decimalReq: Auto<DecimalMark> = fmtOpt.decimal ?? "auto";
  const thousandsReq: Auto<ThousandsSeparator> = fmtOpt.thousands !== undefined ? fmtOpt.thousands : "auto";
  let fmt: NumberFormat = {
    decimal: decimalReq === "auto" ? "." : decimalReq,
    thousands: thousandsReq === "auto" ? null : thousandsReq,
  };
  if (decimalReq === "auto" || thousandsReq === "auto") {
    const tokens = function* () {
      for (const r of scan.rows) {
        for (const cell of r) if (!isMissingToken(cell, scan.missingTokens)) yield cell;
      }
    };
    const det = detectNumberFormat(tokens(), scan.separator);
    if (decimalReq === "auto") {
      detections.decimal = det.decimal;
      fmt = { ...fmt, decimal: det.decimal.value };
    }
    if (thousandsReq === "auto") {
      // Recompute against the resolved decimal mark when it was explicit.
      const th = det.thousands.value === fmt.decimal ? null : det.thousands.value;
      detections.thousands = { ...det.thousands, value: th };
      fmt = { ...fmt, thousands: th };
    }
  }
  const resolvedAffixes: Record<string, NumericAffix> = {};
  const resolvedBooleans: Record<string, BooleanTokens> = {};
  const affixSetting = fmtOpt.numericAffixes ?? "auto";
  const booleanSetting = fmtOpt.booleanTokens ?? "auto";
  return { fmtOpt, fmt, detections, resolvedAffixes, resolvedBooleans, affixSetting, booleanSetting };
}

/**
 * Tokens of column `c` after per-column missing tokens, number normalization,
 * affix stripping and boolean-set resolution, plus the inferred type. Used by
 * commitScan.
 */
/** Several date formats in one column (each token counted under the first format that reads it). */
export function mixedDateFormats(tokens: readonly string[]): { formats: Array<{ format: DateFormatId; count: number }>; others: number } | null {
  if (tokens.length < 2) return null;
  const counts = new Map<DateFormatId, number>();
  let dated = 0;
  for (const tok of tokens) {
    const f = DATE_FORMATS.find((fmt) => parseDateWithFormat(tok.trim(), fmt) !== null);
    if (!f) continue;
    dated++;
    counts.set(f, (counts.get(f) ?? 0) + 1);
  }
  if (counts.size < 2 || dated < 0.8 * tokens.length) return null;
  const formats = [...counts.entries()].map(([format, count]) => ({ format, count })).sort((a, b) => b.count - a.count);
  return { formats, others: tokens.length - formats[0]!.count };
}

export function prepareColumn(
  scan: ScanResult,
  rows: string[][],
  c: number,
  name: string,
  ctx: FormatContext,
  dateFormat: DateFormatId,
  warnings: string[],
) {
  const { fmtOpt, fmt, detections, resolvedAffixes, resolvedBooleans, affixSetting, booleanSetting } = ctx;
    const rawTokens = rows.map((r) => r[c] ?? "");
    // per-column missing tokens extend the global list.
    const colMissing = [...scan.missingTokens, ...(own(fmtOpt.columnMissingTokens, name) ?? [])];
    const isMiss = (t: string) => isMissingToken(t, colMissing);
    const rawPresent = rawTokens.filter((t) => !isMiss(t));
    const colDateFormat = own(fmtOpt.columnDateFormats, name) ?? dateFormat;

    // normalize locale numbers and strip a consistent affix,
    // only when EVERY present value then parses as a number.
    let affix: NumericAffix | null = null;
    if (affixSetting === "auto") {
      const d = detectNumericAffix(rawPresent, fmt);
      if (d) {
        affix = d.value;
        detections.numericAffixes[name] = d;
      }
    } else if (affixSetting !== "off") {
      affix = own(affixSetting, name) ?? null;
    }
    let tokens = rawTokens;
    let numberFormatApplied = false;
    if (rawPresent.length > 0 && (affix !== null || fmt.decimal !== "." || fmt.thousands !== null)) {
      const norm = rawTokens.map((t) => (isMiss(t) ? t : normalizeNumberToken(t, fmt, affix)));
      if (norm.every((v) => v !== null)) {
        const changed = norm.some((v, i) => v !== rawTokens[i]!.trim());
        tokens = norm as string[];
        numberFormatApplied = changed;
      } else if (affix && affixSetting !== "auto") {
        warnings.push(`Column "${name}": the requested affix does not fit every value; not stripped.`);
        affix = null;
      } else {
        affix = null;
      }
    }
    if (affix && numberFormatApplied) resolvedAffixes[name] = affix;
    else if (affix) delete detections.numericAffixes[name];
    const presentTokens = tokens.filter((t, i) => !isMiss(rawTokens[i]!));
    const bools = resolveBooleans(
      name,
      presentTokens,
      own(fmtOpt.columnBooleanTokens, name) ?? booleanSetting,
      detections,
    );
    if (bools.resolved) resolvedBooleans[name] = bools.resolved;
    const inferred = inferColumnType(name, presentTokens, ".", colDateFormat, bools.sets);
  return { rawTokens, tokens, colMissing, isMiss, colDateFormat, affix, numberFormatApplied, bools, inferred };
}

export async function commitScan(
  scan: ScanResult,
  options: CommitOptions,
): Promise<CommitResult> {
  const errors: string[] = [];
  const warnings: string[] = [];
  const dateFormat = options.dateFormat ?? FACTORY_DATE_FORMAT;
  const numericPolicy = options.numericPolicy ?? DEFAULT_NUMERIC_COMMIT_POLICY;
  const ctx = resolveFormatContext(scan, options);
  const { detections, fmt, resolvedAffixes, resolvedBooleans } = ctx;

  // Empty or header-only file: a clear message, no empty dataset.
  if (scan.columnNames.length === 0) return { ok: false, errors: ["The file is empty: it has no header and no data rows."] };
  if (scan.rowCount === 0) {
    return { ok: false, errors: [`The file has a header (${scan.columnNames.slice(0, 8).join(", ")}${scan.columnNames.length > 8 ? ", …" : ""}) but no data rows.`] };
  }
  const d = scan.diagnostics;
  const rowList = (r: number[]) => `${r.slice(0, 12).map((i) => i + 1).join(", ")}${r.length > 12 ? ` and ${r.length - 12} more` : ""}`;
  // Rows with more (non-empty) fields than the header are never truncated silently.
  if (d.longRows?.length) {
    return {
      ok: false,
      errors: [`Data row(s) ${rowList(d.longRows)} have more fields than the header (${scan.columnNames.length}). Check the separator, or quote the values that contain it${scan.columnNames.length === 1 && d.longRows.length === scan.rowCount ? `. If the first line (“${scan.columnNames[0]}”) is a title, use fixData, or give skipRows` : ""}.`],
    };
  }
  // No name is a number, except a year: the first line may be a row.
  if (scan.detections?.header?.value) {
    const odd = scan.columnNames.filter((n) => n.trim() !== "" && Number.isFinite(Number(n)) && !/^(19|20)\d\d$/.test(n.trim()));
    if (odd.length) warnings.push(`The first line (${scan.columnNames.slice(0, 5).join(", ")}${scan.columnNames.length > 5 ? "…" : ""}) was read as the names of the columns. If it is a row of data, give header: "absent".`);
  }
  if (d.droppedTrailingColumns) warnings.push(`The header ends with ${d.droppedTrailingColumns} extra separator(s): the empty unnamed column(s) they create were dropped.`);
  if (d.emptyHeaders.length) warnings.push(`Column(s) without a name were named ${d.emptyHeaders.map((i) => `column_${i + 1}`).join(", ")}.`);
  if (d.shortRows?.length && options.raggedPolicy !== "reject") warnings.push(`Data row(s) ${rowList(d.shortRows)} have fewer fields than the header: the missing fields are empty values.`);
  if (d.blankLines) warnings.push(`${d.blankLines} blank line(s) between the data rows were skipped.`);
  if (d.excelSepLine) warnings.push(`The first line "sep=${d.excelSepLine}" (written by Excel) gave the separator and was not read as data.`);
  if (d.commentLines) warnings.push(`${d.commentLines} line(s) starting with "#" were read as comments and skipped.`);
  if (d.hashLinesKeptAsData) warnings.push(`${d.hashLinesKeptAsData} line(s) start with "#" but contain separators, so they were read as data. If they are comments, set the comment prefix to "#".`);
  for (const e of d.parseErrors) {
    const m = /^Quotes: .*\(row (\d+)\)$/.exec(e);
    if (m) warnings.push(`A quote opened near data row ${Number(m[1]) + (scan.headerPresent ? 0 : 1)} is never closed: the rest of that field runs to the next quote. Check that row.`);
  }

  if (scan.blockedByRagged && options.raggedPolicy === "reject") {
    return {
      ok: false,
      errors: [
        `Data row(s) ${rowList(scan.diagnostics.raggedRows)} don't have as many fields as the header (${scan.columnNames.length}). Correct the file, or give raggedPolicy: "pad_missing" to fill the short rows with missing values.`,
      ],
    };
  }

  if (scan.diagnostics.duplicateHeaders.length) {
    warnings.push(
      `Duplicate headers renamed: ${scan.diagnostics.duplicateHeaders
        .map((d) => `${d.original}→${d.renamed}`)
        .join(", ")}`,
    );
  }

  let columnNames = [...scan.columnNames];
  let rows = scan.rows;

  if (
    options.idColumnPolicy === "delete_selected" &&
    options.selectedIdColumn
  ) {
    const idx = columnNames.indexOf(options.selectedIdColumn);
    if (idx < 0) {
      return {
        ok: false,
        errors: [`Selected ID column not found: ${options.selectedIdColumn}`],
      };
    }
    columnNames.splice(idx, 1);
    rows = rows.map((r) => {
      const copy = [...r];
      copy.splice(idx, 1);
      return copy;
    });
  } else if (
    options.idColumnPolicy === "delete_selected" &&
    !options.selectedIdColumn
  ) {
    return {
      ok: false,
      errors: [
        "ID-column policy is delete_selected but no column was selected. Default remains do-not-delete.",
      ],
    };
  }

  const overrideMap = new Map(
    (options.overrides ?? []).map((o) => [o.columnName, o]),
  );
  const failingRows: Record<string, number[]> = {};
  const inferences: CommitSuccess["inferences"] = [];
  const columns: ColumnData[] = [];
  // The columns without a missing value share one list, locked: no step may write in it.
  let allPresent: boolean[] | null = null;

  for (let c = 0; c < columnNames.length; c++) {
    const name = columnNames[c]!;
    const prep = prepareColumn(scan, rows, c, name, ctx, dateFormat, warnings);
    const { rawTokens, tokens, colMissing, isMiss, colDateFormat, affix, numberFormatApplied, bools, inferred } = prep;
    const decimal = ".";
    const override = overrideMap.get(name);
    const storedType = override?.storedType ?? inferred.storedType;
    const convertFailures = override?.convertFailuresToMissing ?? false;
    const overridden = !!override;

    // gate Float columns before conversion.
    if (storedType === "Float") {
      const issues = collectFloatIssues(name, tokens, colMissing, decimal);
      const gate = gateFloatIssues(issues, numericPolicy);
      warnings.push(...gate.warnings);
      if (!gate.ok) {
        errors.push(...gate.errors);
        failingRows[name] = [];
        continue;
      }
    }

    const acceptUnderflow =
      numericPolicy.acceptUnderflowColumns === "*" ||
      numericPolicy.acceptUnderflowColumns.includes(name);
    const acceptExcess =
      numericPolicy.acceptExcessPrecisionColumns === "*" ||
      numericPolicy.acceptExcessPrecisionColumns.includes(name);
    const invalidToMissing =
      convertFailures || numericPolicy.invalidToMissingColumns.includes(name);

    const valid: boolean[] = [];
    const values: unknown[] = [];
    const fails: number[] = [];

    for (let r = 0; r < rows.length; r++) {
      const cell = tokens[r] ?? "";
      if (isMiss(rawTokens[r] ?? "")) {
        valid.push(false);
        values.push(defaultPlaceholder(storedType));
        continue;
      }

      const parsed = convertCell(cell, storedType, decimal, colDateFormat, {
        acceptUnderflow,
        acceptExcess,
        invalidToMissing,
      }, bools.sets);
      if (parsed.ok) {
        valid.push(true);
        values.push(parsed.value);
      } else if (invalidToMissing || convertFailures) {
        valid.push(false);
        values.push(defaultPlaceholder(storedType));
        fails.push(r);
      } else {
        fails.push(r);
        valid.push(false);
        values.push(defaultPlaceholder(storedType));
      }
    }

    if (fails.length && !convertFailures) {
      failingRows[name] = fails;
      errors.push(
        `Column "${name}" cannot convert to ${storedType} without loss (for example “${String(scan.rows[fails[0]!]?.[c] ?? "")}”) at data row(s) ${fails
          .slice(0, 10)
          .map((i) => i + 1)
          .join(", ")}${fails.length > 10 ? "…" : ""}.`,
      );
      continue;
    }
    if (fails.length && convertFailures) {
      warnings.push(
        `Column "${name}": ${fails.length} value(s) that are not of the type ${overridden ? "asked for" : "of the column"} became missing.`,
      );
    }

    if (storedType === "Datetime" && tokens.some((cell, r) => valid[r] && /\.\d{3}\d*[1-9]/.test(cell ?? ""))) {
      warnings.push(`Column "${name}": some times have more than three decimals of a second. The first three are kept (the milliseconds).`);
    }

    let categories: string[] | undefined;
    if (storedType === "Categorical") {
      const order: string[] = [];
      const seen = new Set<string>();
      for (let r = 0; r < values.length; r++) {
        if (!valid[r]) continue;
        const v = String(values[r]);
        if (!seen.has(v)) {
          seen.add(v);
          order.push(v);
        }
      }
      categories = order;
    }

    const meta: ColumnMeta = {
      id: `c${String(c + 1).padStart(4, "0")}`,
      name,
      storedType,
      inferenceLabel: inferred.inferenceLabel,
      identifierLike:
        inferred.identifierLike ||
        isIdentifierLike(name, storedType, values as ColumnData["values"], valid),
      ...(categories ? { categories } : {}),
      ...(affix && numberFormatApplied && (storedType === "Float" || storedType === "Integer")
        ? { numericAffix: affix }
        : {}),
    };

    columns.push({
      meta,
      valid: valid.includes(false) ? valid.slice() : (allPresent ??= Object.freeze(valid.slice()) as boolean[]),
      values: compactValues(storedType, values),
    });

    // Numbers that read in two ways: said, never silent.
    const present = tokens.filter((_t, i) => !isMiss(rawTokens[i]!));
    if (!overridden && (storedType === "Integer" || storedType === "Float") && detections.decimal?.confidence === 0.5) {
      const raw = rawTokens.filter((t) => !isMiss(t));
      const twoWays = raw.find((t) => /^[^\d]*\d{1,3}[,.]\d{3}[^\d]*$/.test(t));
      const asThousands = numberFormatApplied && fmt.thousands !== null && twoWays?.includes(fmt.thousands);
      const asDecimal = !numberFormatApplied && scan.separator === ";" && raw.every((t) => /^\d{1,3}\.\d{3}$/.test(t));
      if (twoWays && (asThousands || asDecimal)) {
        const read = present[raw.indexOf(twoWays)]!;
        warnings.push(asThousands ? `Column "${name}": "${twoWays}" was read as ${read} (the "${fmt.thousands}" groups thousands). If it is a decimal mark, give decimal: "${fmt.thousands}".` : `Column "${name}": "${twoWays}" was read as ${read} (the "." is a decimal mark). If it groups thousands, give decimal: "," and thousands: ".".`);
      }
    }
    // Dates in another format than the file's: kept as text, with the option that reads them.
    if (!overridden && (storedType === "Text" || storedType === "Categorical")) {
      const dates = present.filter((v) => dateReadings(v).size > 0);
      if (dates.length && dates.length >= 0.8 * present.length) {
        const known = DATE_FORMATS.filter((f) => present.every((v) => parseDateWithFormat(v, f) !== null));
        const mixed = known.length ? null : mixedDateFormats(present);
        const what = mixed ? `dates written in ${mixed.formats.length} formats (${mixed.formats.map((f) => `${f.format} ×${f.count}`).join(", ")})` : `dates such as ${dates[0]}${known.length > 1 ? " (day or month first?)" : ""}`;
        const how = known.length ? `give columnDateFormats: ${known.map((f) => `{ "${name}": "${f}" }`).join(" or ")}` : "use fixData";
        warnings.push(`Column "${name}" holds ${what}, kept as text. To read them as dates, ${how}.`);
      }
    }
    if (!overridden && storedType === "Text" && meta.identifierLike && !isIdentifierName(name)) warnings.push(`Column "${name}": every value is different, so its role is "id" and models don't use it. To use it, give roles: { "${name}": "feature" }.`);

    inferences.push({
      columnName: name,
      storedType,
      inferenceLabel: inferred.inferenceLabel,
      rule: numberFormatApplied ? `${inferred.rule}+number_format` : inferred.rule,
      identifierLike: meta.identifierLike,
      overridden,
      numberFormatApplied,
    });
  }

  if (errors.length) {
    return { ok: false, errors, failingRows };
  }

  const dataset = await createDataset({
    id: options.datasetId,
    columns,
    rowCount: rows.length,
  });

  return {
    ok: true,
    dataset,
    inferences,
    warnings,
    detections,
    resolvedFormat: {
      decimal: fmt.decimal,
      thousands: fmt.thousands,
      numericAffixes: resolvedAffixes,
      booleanTokens: resolvedBooleans,
    },
  };
}

/** How many different values of a column are remembered to be shared. */
const SHARED_VALUES = 65_536;

/**
 * The same values in less memory: a list of the exact size (one that grows reserves up to half more), the numbers
 * side by side (8 bytes each), and one object for the equal whole numbers, texts and days.
 */
function compactValues(type: StoredColumnType, values: unknown[]): ColumnData["values"] {
  if (type === "Float") return Array.from(Float64Array.from(values as number[]));
  if (type === "Boolean" || type === "Datetime") return values.slice() as ColumnData["values"];
  const known = new Map<unknown, unknown>();
  return values.map((v) => {
    const same = known.get(v);
    if (same !== undefined) return same;
    if (known.size < SHARED_VALUES) known.set(v, v);
    return v;
  }) as ColumnData["values"];
}

function defaultPlaceholder(t: StoredColumnType): unknown {
  switch (t) {
    case "Integer":
      return 0n;
    case "Float":
      return 0;
    case "Boolean":
      return false;
    case "Datetime":
      return { epochMs: 0, offsetMinutes: null, naive: true };
    default:
      return "";
  }
}

function convertCell(
  cell: string,
  storedType: StoredColumnType,
  decimal: string,
  dateFormat: DateFormatId,
  floatOpts: {
    acceptUnderflow: boolean;
    acceptExcess: boolean;
    invalidToMissing: boolean;
  },
  boolSets: BooleanSets = FACTORY_BOOLEAN_SETS,
): { ok: true; value: unknown } | { ok: false } {
  switch (storedType) {
    case "Boolean": {
      const v = parseBoolean(cell, boolSets);
      return v === null ? { ok: false } : { ok: true, value: v };
    }
    case "Integer": {
      const v = parseInteger(cell);
      return v === null ? { ok: false } : { ok: true, value: v };
    }
    case "Float": {
      const v = parseFloatToken(cell, decimal, floatOpts);
      return v.ok ? { ok: true, value: v.value } : { ok: false };
    }
    case "Date": {
      const v = parseDate(cell, dateFormat);
      return v === null ? { ok: false } : { ok: true, value: v };
    }
    case "Datetime": {
      const v = parseDatetime(cell, dateFormat);
      return v === null ? { ok: false } : { ok: true, value: v };
    }
    case "Categorical":
    case "Text":
      return { ok: true, value: cell };
  }
}
