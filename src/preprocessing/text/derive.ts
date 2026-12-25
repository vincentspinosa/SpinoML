/**
 * Text-derived features (P-19).
 * Closed catalogue: length, missing flag, equality, membership, prefix/suffix/
 * contains, trim, lower, upper, split-part. No hashing, TF-IDF, or embeddings.
 *
 * Comparisons are case-sensitive exact Unicode string identity (same as F-08).
 * Length is Unicode code-point count (Array.from), not UTF-16 code units.
 * Missing input stays missing on derived columns except missingFlag.
 * split-part uses a 1-based part index (SQL SPLIT_PART convention).
 */

export type TextSeries = {
  values: string[];
  valid: boolean[];
};

export type BoolSeries = {
  values: boolean[];
  valid: boolean[];
};

export type IntSeries = {
  /** Exact integer ranks as number (safe for lengths ≪ 2^53). */
  values: number[];
  valid: boolean[];
};

function requireAligned(values: string[], valid: boolean[]): void {
  if (values.length !== valid.length) {
    throw new Error(
      `Text series length mismatch: values ${values.length} vs valid ${valid.length}`,
    );
  }
}

function requirePresent(s: TextSeries, i: number): string | null {
  if (!s.valid[i]) return null;
  const v = s.values[i];
  if (v === undefined) return null;
  return v;
}

/** Unicode code-point length. Missing → missing. */
export function textLength(s: TextSeries): IntSeries {
  requireAligned(s.values, s.valid);
  const values: number[] = [];
  const valid: boolean[] = [];
  for (let i = 0; i < s.values.length; i++) {
    const t = requirePresent(s, i);
    if (t === null) {
      values.push(0);
      valid.push(false);
    } else {
      values.push(Array.from(t).length);
      valid.push(true);
    }
  }
  return { values, valid };
}

/**
 * Missing flag: true when the source cell is missing.
 * Always present (valid=true) — this is the one op that materializes missingness.
 */
export function textMissingFlag(s: TextSeries): BoolSeries {
  requireAligned(s.values, s.valid);
  return {
    values: s.valid.map((v) => !v),
    valid: s.valid.map(() => true),
  };
}

/** Case-sensitive equality to a user string. Missing → missing. */
export function textEquals(s: TextSeries, target: string): BoolSeries {
  requireAligned(s.values, s.valid);
  const values: boolean[] = [];
  const valid: boolean[] = [];
  for (let i = 0; i < s.values.length; i++) {
    const t = requirePresent(s, i);
    if (t === null) {
      values.push(false);
      valid.push(false);
    } else {
      values.push(t === target);
      valid.push(true);
    }
  }
  return { values, valid };
}

/** Case-sensitive membership in a user list. Missing → missing. */
export function textInList(s: TextSeries, list: string[]): BoolSeries {
  requireAligned(s.values, s.valid);
  const set = new Set(list);
  const values: boolean[] = [];
  const valid: boolean[] = [];
  for (let i = 0; i < s.values.length; i++) {
    const t = requirePresent(s, i);
    if (t === null) {
      values.push(false);
      valid.push(false);
    } else {
      values.push(set.has(t));
      valid.push(true);
    }
  }
  return { values, valid };
}

export function textStartsWith(s: TextSeries, prefix: string): BoolSeries {
  requireAligned(s.values, s.valid);
  const values: boolean[] = [];
  const valid: boolean[] = [];
  for (let i = 0; i < s.values.length; i++) {
    const t = requirePresent(s, i);
    if (t === null) {
      values.push(false);
      valid.push(false);
    } else {
      values.push(t.startsWith(prefix));
      valid.push(true);
    }
  }
  return { values, valid };
}

export function textEndsWith(s: TextSeries, suffix: string): BoolSeries {
  requireAligned(s.values, s.valid);
  const values: boolean[] = [];
  const valid: boolean[] = [];
  for (let i = 0; i < s.values.length; i++) {
    const t = requirePresent(s, i);
    if (t === null) {
      values.push(false);
      valid.push(false);
    } else {
      values.push(t.endsWith(suffix));
      valid.push(true);
    }
  }
  return { values, valid };
}

export function textContains(s: TextSeries, needle: string): BoolSeries {
  requireAligned(s.values, s.valid);
  const values: boolean[] = [];
  const valid: boolean[] = [];
  for (let i = 0; i < s.values.length; i++) {
    const t = requirePresent(s, i);
    if (t === null) {
      values.push(false);
      valid.push(false);
    } else {
      values.push(t.includes(needle));
      valid.push(true);
    }
  }
  return { values, valid };
}

/** ECMAScript String.prototype.trim (Unicode whitespace). */
export function textTrim(s: TextSeries): TextSeries {
  requireAligned(s.values, s.valid);
  const values: string[] = [];
  const valid: boolean[] = [];
  for (let i = 0; i < s.values.length; i++) {
    const t = requirePresent(s, i);
    if (t === null) {
      values.push("");
      valid.push(false);
    } else {
      values.push(t.trim());
      valid.push(true);
    }
  }
  return { values, valid };
}

/** Unicode default lower case (String.prototype.toLowerCase). */
export function textLower(s: TextSeries): TextSeries {
  requireAligned(s.values, s.valid);
  const values: string[] = [];
  const valid: boolean[] = [];
  for (let i = 0; i < s.values.length; i++) {
    const t = requirePresent(s, i);
    if (t === null) {
      values.push("");
      valid.push(false);
    } else {
      values.push(t.toLowerCase());
      valid.push(true);
    }
  }
  return { values, valid };
}

/** Unicode default upper case (String.prototype.toUpperCase). */
export function textUpper(s: TextSeries): TextSeries {
  requireAligned(s.values, s.valid);
  const values: string[] = [];
  const valid: boolean[] = [];
  for (let i = 0; i < s.values.length; i++) {
    const t = requirePresent(s, i);
    if (t === null) {
      values.push("");
      valid.push(false);
    } else {
      values.push(t.toUpperCase());
      valid.push(true);
    }
  }
  return { values, valid };
}

/**
 * Split on delimiter and take a 1-based part index (PostgreSQL SPLIT_PART).
 * Empty delimiter rejected. Index < 1 rejected. Out-of-range part → missing.
 * Delimiter is a literal string (not a regex).
 */
export function textSplitPart(
  s: TextSeries,
  delimiter: string,
  partIndex1Based: number,
): TextSeries {
  requireAligned(s.values, s.valid);
  if (delimiter.length === 0) {
    throw new Error("split-part delimiter must be non-empty");
  }
  if (!Number.isInteger(partIndex1Based) || partIndex1Based < 1) {
    throw new Error("split-part index must be an integer ≥ 1 (1-based)");
  }
  const values: string[] = [];
  const valid: boolean[] = [];
  for (let i = 0; i < s.values.length; i++) {
    const t = requirePresent(s, i);
    if (t === null) {
      values.push("");
      valid.push(false);
      continue;
    }
    const parts = t.split(delimiter);
    const part = parts[partIndex1Based - 1];
    if (part === undefined) {
      values.push("");
      valid.push(false);
    } else {
      values.push(part);
      valid.push(true);
    }
  }
  return { values, valid };
}

/** Closed P-19 op id list (for catalogue / refusal of unknown ids). */
export const TEXT_DERIVED_OPS = [
  "length",
  "missing_flag",
  "equals",
  "in_list",
  "prefix",
  "suffix",
  "contains",
  "trim",
  "lower",
  "upper",
  "split_part",
] as const;

export type TextDerivedOp = (typeof TEXT_DERIVED_OPS)[number];
