/** The defaults of the import. */

export const FACTORY_MISSING_TOKENS = [
  "",
  "NA",
  "N/A",
  "n/a",
  "#N/A",
  "NaN",
  "nan",
  "null",
  "NULL",
  // A lone dash or question mark marks a missing value.
  "-",
  "?",
] as const;

export const FACTORY_QUOTE = '"';
export const FACTORY_ESCAPE = '"';
export const FACTORY_TRIM = true;
export const FACTORY_HEADER_PRESENT = true;

/** Boolean tokens after trim + case fold. */
export const BOOLEAN_TRUE = new Set(["true", "1", "yes", "t", "y"]);
export const BOOLEAN_FALSE = new Set(["false", "0", "no", "f", "n"]);

export const INT64_MIN = -9223372036854775808n;
export const INT64_MAX = 9223372036854775807n;
