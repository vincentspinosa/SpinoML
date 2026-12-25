/**
 * Batch-predict schema check against a fitted model's feature names (F-25).
 * Refuse when mismatch is certain (missing required features or non-numeric).
 */

import type { CanonicalDataset } from "../dataset/types";
import { isNumericColumn } from "../training/matrix";

export interface SchemaCheckOk {
  ok: true;
  /** Feature names in model order. */
  featureNames: string[];
  /** Extra CSV columns not required by the model (allowed). */
  extraColumns: string[];
}

export interface SchemaCheckRefuse {
  ok: false;
  /** Human-readable refusal; mismatch is certain. */
  reason: string;
  missingFeatures: string[];
  nonNumericFeatures: string[];
}

export type SchemaCheckResult = SchemaCheckOk | SchemaCheckRefuse;

/**
 * Certain schema mismatch → refuse prediction.
 * Extra columns are allowed. Missing or non-numeric required features refuse.
 */
export function checkPredictSchema(
  dataset: CanonicalDataset,
  modelFeatureNames: string[],
): SchemaCheckResult {
  if (modelFeatureNames.length < 1) {
    return {
      ok: false,
      reason: "Schema mismatch (certain): model has no feature names.",
      missingFeatures: [],
      nonNumericFeatures: [],
    };
  }

  const byName = new Map(dataset.columns.map((c) => [c.meta.name, c]));
  const missing: string[] = [];
  const nonNumeric: string[] = [];

  for (const name of modelFeatureNames) {
    const col = byName.get(name);
    if (!col) {
      missing.push(name);
      continue;
    }
    if (!isNumericColumn(col)) {
      nonNumeric.push(name);
    }
  }

  if (missing.length > 0 || nonNumeric.length > 0) {
    const parts: string[] = [];
    if (missing.length) {
      parts.push(`missing features [${missing.join(", ")}]`);
    }
    if (nonNumeric.length) {
      parts.push(`non-numeric features [${nonNumeric.join(", ")}]`);
    }
    return {
      ok: false,
      reason: `Schema mismatch (certain): ${parts.join("; ")}. Batch predict refused.`,
      missingFeatures: missing,
      nonNumericFeatures: nonNumeric,
    };
  }

  const required = new Set(modelFeatureNames);
  const extraColumns = dataset.columns
    .map((c) => c.meta.name)
    .filter((n) => !required.has(n));

  return {
    ok: true,
    featureNames: [...modelFeatureNames],
    extraColumns,
  };
}
