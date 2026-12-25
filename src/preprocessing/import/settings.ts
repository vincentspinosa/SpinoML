/**
 * Import settings stored with every imported dataset (engines plan, Phase 4;
 * Audit 01 IMP-02 … IMP-13). Each detectable option is "auto" (detection +
 * confidence + evidence, shown to the user) or an explicit value. The
 * resolved form (no "auto") re-imports the same file identically.
 */
import type { DateFormatId } from "./dates";
import { FACTORY_DATE_FORMAT } from "./dates";
import type { ImportEncoding } from "./encoding";
import {
  FACTORY_ESCAPE,
  FACTORY_MISSING_TOKENS,
  FACTORY_QUOTE,
  FACTORY_TRIM,
  BOOLEAN_FALSE,
  BOOLEAN_TRUE,
} from "./defaults";
import type { DecimalMark, Detection, NumericAffix, ThousandsSeparator } from "./number-format";

export type Auto<T> = "auto" | T;

export interface BooleanTokens {
  true: string[];
  false: string[];
}

export interface ImportSettings {
  encoding: Auto<ImportEncoding>;
  /** Field separator; "auto" = most consistent field count (Papa Parse per candidate). */
  separator: Auto<string>;
  quoteChar: string;
  escapeChar: string;
  header: "auto" | "present" | "absent";
  /** Physical lines skipped before the header (header on line skipRows + 1). */
  skipRows: number;
  /** Data rows dropped at the end of the file (totals, notes). */
  skipFooterRows: number;
  /** Lines starting with this prefix are ignored (e.g. "#"); null = none. */
  commentPrefix: string | null;
  trim: boolean;
  decimal: Auto<DecimalMark>;
  thousands: Auto<ThousandsSeparator>;
  /** Global missing-value tokens (exact match after trim). */
  missingTokens: string[];
  /** Extra missing tokens per column name (e.g. { age: ["-999"] }). */
  columnMissingTokens: Record<string, string[]>;
  /** "auto" = factory sets + known localized pairs per column (oui/non, ja/nein, …). */
  booleanTokens: Auto<BooleanTokens>;
  /** Explicit boolean tokens per column name (take precedence over booleanTokens). */
  columnBooleanTokens: Record<string, BooleanTokens>;
  /** "auto" = consistent currency / % / unit affix per column; "off"; or explicit per column. */
  numericAffixes: "auto" | "off" | Record<string, NumericAffix>;
  /** File-wide date format (ISO factory) and per-column overrides. */
  dateFormat: DateFormatId;
  columnDateFormats: Record<string, DateFormatId>;
}

export const FACTORY_IMPORT_SETTINGS: ImportSettings = {
  encoding: "utf-8",
  separator: "auto",
  quoteChar: FACTORY_QUOTE,
  escapeChar: FACTORY_ESCAPE,
  header: "auto",
  skipRows: 0,
  skipFooterRows: 0,
  commentPrefix: null,
  trim: FACTORY_TRIM,
  decimal: "auto",
  thousands: "auto",
  missingTokens: [...FACTORY_MISSING_TOKENS],
  columnMissingTokens: {},
  booleanTokens: "auto",
  columnBooleanTokens: {},
  numericAffixes: "auto",
  dateFormat: FACTORY_DATE_FORMAT,
  columnDateFormats: {},
};

export const FACTORY_BOOLEAN_TOKENS: BooleanTokens = {
  true: [...BOOLEAN_TRUE],
  false: [...BOOLEAN_FALSE],
};

/** Localized two-value pairs recognised by booleanTokens = "auto" (lower case). */
export const KNOWN_BOOLEAN_PAIRS: ReadonlyArray<readonly [string, string]> = [
  ["oui", "non"],
  ["vrai", "faux"],
  ["ja", "nein"],
  ["sí", "no"],
  ["si", "no"],
  ["sim", "não"],
  ["on", "off"],
  ["waar", "onwaar"],
  ["vero", "falso"],
  ["verdadero", "falso"],
];

/** What "auto" resolved to, with the evidence, for the import report / UI. */
export interface ImportDetections {
  encoding?: Detection<ImportEncoding>;
  separator?: Detection<string>;
  header?: Detection<boolean>;
  decimal?: Detection<DecimalMark>;
  thousands?: Detection<ThousandsSeparator>;
  numericAffixes: Record<string, Detection<NumericAffix>>;
  booleanTokens: Record<string, Detection<BooleanTokens>>;
}

/**
 * Settings with every "auto" replaced by its result: re-importing the same
 * bytes with these settings yields the same dataset.
 */
export interface ResolvedImportSettings
  extends Omit<ImportSettings, "encoding" | "separator" | "header" | "decimal" | "thousands" | "booleanTokens" | "numericAffixes"> {
  encoding: ImportEncoding;
  separator: string;
  header: "present" | "absent";
  decimal: DecimalMark;
  thousands: ThousandsSeparator;
  /** Per-column boolean tokens actually used (columns absent use the factory sets). */
  booleanTokens: Record<string, BooleanTokens>;
  numericAffixes: Record<string, NumericAffix>;
}
