/** The preprocessing operations described as plain JSON (forms, menus, help texts of an application). */
import { CATEGORIES, categoryOf } from "../../../src/workflow/categories";
import { t } from "../../../src/i18n/translate";
import { getOperation, hasOperation, listOperations as registeredOperations } from "../../../src/pipeline/registry";
import "../../../src/pipeline/ops";
import { parameterInfo, type ParameterInfo } from "../internal/describe";
import { OptionError } from "../internal/errors";
import { closest } from "../internal/options";

export interface OperationSummary {
  opId: string;
  label: string;
  /** The category's id ("scaling", "missing"…) and its label. */
  category: string;
  categoryLabel: string;
  summary: string;
}

export interface OperationInfo extends OperationSummary {
  formula: string | null;
  /** What it was tested against. */
  reference: string | null;
  notes: string | null;
  /** "stateless", "fitted" (it learns from the data) or "split". */
  kind: "stateless" | "fitted" | "split";
  /** Used while preparing training data only: skipped on new rows. */
  trainingOnly: boolean;
  /** Refused after a split. */
  beforeSplitOnly: boolean;
  /** The columns it applies to (null: it takes no "columns"). */
  columns: { min: number; max: number | null; types: string[] | null } | null;
  parameters: ParameterInfo[];
}

function summaryOf(id: string): OperationSummary {
  const op = getOperation(id);
  const c = categoryOf(id)!;
  return { opId: id, label: op.label, category: c.id, categoryLabel: t(c.labelKey), summary: op.doc.summary };
}

/** The operations, of one category or all, in the categories' order. */
export function listOperations(category?: string): OperationSummary[] {
  const ids = CATEGORIES.map((c) => c.id);
  if (category !== undefined && !ids.includes(category)) {
    const c = typeof category === "string" ? closest(category, ids) : [];
    throw new OptionError(`listOperations: unknown category ${JSON.stringify(category)}${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}. Categories: ${ids.join(", ")}.`, { option: "category", suggestions: c });
  }
  return CATEGORIES.filter((c) => category === undefined || c.id === category).flatMap((c) => c.ops.map(summaryOf));
}

/** Everything about an operation: what it does, the columns it takes, and every setting. */
export function describeOperation(opId: string): OperationInfo {
  if (typeof opId !== "string" || !hasOperation(opId)) {
    const c = typeof opId === "string" ? closest(opId, registeredOperations().map((o) => o.id)) : [];
    throw new OptionError(`describeOperation: unknown operation ${JSON.stringify(opId)}${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}.`, { opId, suggestions: c });
  }
  const op = getOperation(opId);
  return {
    ...summaryOf(opId),
    formula: op.doc.formula ?? null,
    reference: op.doc.reference ?? null,
    notes: op.doc.notes ?? null,
    kind: op.kind,
    trainingOnly: !!op.trainingOnly,
    beforeSplitOnly: !!op.beforeSplitOnly,
    columns: op.columns ? { min: op.columns.min, max: op.columns.max ?? null, types: op.columns.types ? [...op.columns.types] : null } : null,
    parameters: op.params.map((p) => parameterInfo(p)),
  };
}
