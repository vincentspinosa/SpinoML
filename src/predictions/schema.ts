/** Can a model read these rows: every one of its features is there, and numeric. Other columns are allowed. */

import type { CanonicalDataset } from "../dataset/types";
import { isNumericColumn } from "../training/matrix";

/** What is wrong, column by column (none: the model reads these rows). */
export function featureErrors(dataset: CanonicalDataset, modelFeatureNames: readonly string[]): string[] {
  if (modelFeatureNames.length < 1) return ["The model holds no feature names."];
  const byName = new Map(dataset.columns.map((c) => [c.meta.name, c]));
  return modelFeatureNames.flatMap((name) => {
    const col = byName.get(name);
    if (!col) return [`Column "${name}" is missing.`];
    // (A column without a value has no type of its own.)
    return !isNumericColumn(col) && col.valid.some(Boolean) ? [`Column "${name}" is not numeric.`] : [];
  });
}
