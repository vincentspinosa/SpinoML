/**
 * Label encoding (P-25).
 * Allowed only for target labels or columns explicitly marked identifierLike.
 * Forbidden for nominal feature categories.
 * Codes are 0…n−1 in F-08 category order (or first-appearance / user order).
 * Unknown at transform: error (factory). Missing → missing.
 */

export class LabelEncodeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "LabelEncodeError";
  }
}

export interface LabelEncodeFit {
  categories: string[];
  /** Maps category → integer code. */
  mapping: Record<string, number>;
}

export type LabelEncodeRole = "target" | "identifier";

/**
 * Assert the column is eligible for label encoding (P-25).
 * `role` must be target, or `identifierLike` must be true.
 */
export function assertLabelEncodeAllowed(
  role: LabelEncodeRole | "feature",
  identifierLike: boolean,
  columnName: string,
): void {
  if (role === "target") return;
  if (role === "identifier" && identifierLike) return;
  throw new LabelEncodeError(
    `Label encoding forbidden for nominal feature "${columnName}" (P-25). ` +
      `Allowed only for targets or explicit identifier columns.`,
  );
}

export function fitLabelEncode(
  values: string[],
  valid: boolean[],
  options: {
    role: LabelEncodeRole | "feature";
    identifierLike: boolean;
    columnName: string;
    /** F-08 order; when omitted, first appearance in fit rows. */
    categoryOrder?: string[];
    fitRowIndices?: number[];
  },
): LabelEncodeFit {
  assertLabelEncodeAllowed(
    options.role,
    options.identifierLike,
    options.columnName,
  );
  const indices =
    options.fitRowIndices ??
    Array.from({ length: values.length }, (_, i) => i);

  let categories: string[];
  if (options.categoryOrder && options.categoryOrder.length > 0) {
    categories = [...options.categoryOrder];
  } else {
    const seen = new Set<string>();
    categories = [];
    for (const i of indices) {
      if (!valid[i]) continue;
      const v = values[i]!;
      if (!seen.has(v)) {
        seen.add(v);
        categories.push(v);
      }
    }
  }
  if (categories.length === 0) {
    throw new LabelEncodeError("No present categories to label-encode");
  }
  const mapping: Record<string, number> = {};
  for (let i = 0; i < categories.length; i++) {
    mapping[categories[i]!] = i;
  }
  return { categories, mapping };
}

export function transformLabelEncode(
  values: string[],
  valid: boolean[],
  fit: LabelEncodeFit,
): { values: number[]; valid: boolean[] } {
  const out: number[] = [];
  const outValid: boolean[] = [];
  for (let i = 0; i < values.length; i++) {
    if (!valid[i]) {
      out.push(0);
      outValid.push(false);
      continue;
    }
    const v = values[i]!;
    if (!(v in fit.mapping)) {
      throw new LabelEncodeError(
        `Unknown label "${v}" during label encode (not in fitted categories)`,
      );
    }
    out.push(fit.mapping[v]!);
    outValid.push(true);
  }
  return { values: out, valid: outValid };
}

export function fitTransformLabelEncode(
  values: string[],
  valid: boolean[],
  options: {
    role: LabelEncodeRole | "feature";
    identifierLike: boolean;
    columnName: string;
    categoryOrder?: string[];
    fitRowIndices?: number[];
  },
): { fit: LabelEncodeFit; values: number[]; valid: boolean[] } {
  const fit = fitLabelEncode(values, valid, options);
  const out = transformLabelEncode(values, valid, fit);
  return { fit, ...out };
}
