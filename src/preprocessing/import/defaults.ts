/**
 * Factory import defaults from decision register P-01 / F-05.
 * Do not invent alternate defaults.
 */

export const FACTORY_MISSING_TOKENS = [
  "",
  "NA",
  "N/A",
  "NaN",
  "nan",
  "null",
  // MVP plan 4.2 case 16 (D19): a lone dash or question mark marks a missing value.
  "-",
  "?",
] as const;

export const FACTORY_QUOTE = '"';
export const FACTORY_ESCAPE = '"';
export const FACTORY_ENCODING = "UTF-8";
export const FACTORY_DECIMAL = ".";
export const FACTORY_THOUSANDS: string | null = null;
export const FACTORY_TRIM = true;
export const FACTORY_PREVIEW_ROWS = 100;
export const FACTORY_HEADER_PRESENT = true;

/** P-12 factory: remove when missingness strictly greater than 0.5. */
export const FACTORY_MISSING_REMOVE_PROPORTION = 0.5;

/** P-13 factory constants. */
export const FACTORY_IMPUTE_CONSTANT_NUMERIC = 0;
export const FACTORY_IMPUTE_CONSTANT_CATEGORICAL = "";

/** Boolean tokens after trim + case fold (F-06). */
export const BOOLEAN_TRUE = new Set(["true", "1", "yes", "t", "y"]);
export const BOOLEAN_FALSE = new Set(["false", "0", "no", "f", "n"]);

export const INT64_MIN = -9223372036854775808n;
export const INT64_MAX = 9223372036854775807n;
