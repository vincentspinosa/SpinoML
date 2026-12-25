/**
 * Apply / preview expressions against a canonical dataset (Wasm-only eval).
 * Parse uses math.js allowlist only — no JS numerical fallback.
 */

import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import { createDataset } from "../../dataset/canonical";
import type { EngineExports } from "../../engine/types";
import { SymbolNode, type MathNode } from "mathjs";
import {
  EXPRESSION_ALLOWLIST,
  parseExpression,
  type ParsedExpression,
} from "./parse";
import {
  evaluateExpression,
  type ExpressionColumnInput,
  type ExpressionEvalResult,
} from "./evaluate";

export type ExpressionUiErrorKind =
  | "empty"
  | "parse"
  | "allowlist"
  | "columns"
  | "domain"
  | "engine"
  | "output";

export interface ExpressionUiError {
  kind: ExpressionUiErrorKind;
  message: string;
}

export interface ExpressionPreviewRow {
  rowIndex: number;
  value: number | null;
  valid: boolean;
  note?: string;
}

export interface ExpressionPreviewResult {
  parsed: ParsedExpression;
  result: ExpressionEvalResult;
  rows: ExpressionPreviewRow[];
  validCount: number;
  invalidCount: number;
  infOrNanCount: number;
}

function isNumeric(c: ColumnData): boolean {
  return (
    c.meta.storedType === "Float" ||
    c.meta.storedType === "Integer" ||
    c.meta.storedType === "Boolean"
  );
}

function extractNumeric(col: ColumnData): ExpressionColumnInput {
  const values: number[] = [];
  const valid = [...col.valid];
  for (let i = 0; i < col.values.length; i++) {
    if (!col.valid[i]) {
      values.push(0);
      continue;
    }
    if (col.meta.storedType === "Float") values.push(col.values[i] as number);
    else if (col.meta.storedType === "Integer")
      values.push(Number(col.values[i] as bigint));
    else if (col.meta.storedType === "Boolean")
      values.push(col.values[i] ? 1 : 0);
    else throw new Error(`Not numeric: ${col.meta.name}`);
  }
  return { values, valid };
}

/** Allowlist names sorted for UI display. */
export function expressionAllowlistSorted(): string[] {
  return Array.from(EXPRESSION_ALLOWLIST).sort();
}

export const EXPRESSION_ALLOWLIST_GROUPS: {
  id: string;
  label: string;
  names: string[];
}[] = [
  {
    id: "unary",
    label: "Unary math",
    names: [
      "abs",
      "sqrt",
      "cbrt",
      "exp",
      "log",
      "log10",
      "log1p",
      "log2",
      "sin",
      "cos",
      "tan",
      "asin",
      "acos",
      "atan",
      "sinh",
      "cosh",
      "tanh",
      "asinh",
      "acosh",
      "atanh",
    ],
  },
  {
    id: "special",
    label: "Special (P-16)",
    names: ["gamma", "factorial", "erf"],
  },
  {
    id: "shape",
    label: "Clip / round",
    names: ["clip", "round"],
  },
  {
    id: "reduce",
    label: "Reductions / rank",
    names: ["mean", "sum", "min", "max", "rank"],
  },
];

export function classifyExpressionError(err: unknown): ExpressionUiError {
  const message = err instanceof Error ? err.message : String(err);
  if (/empty/i.test(message)) return { kind: "empty", message };
  if (/disallowed|Unknown or disallowed/i.test(message))
    return { kind: "allowlist", message };
  if (/parse failed|Unexpected/i.test(message))
    return { kind: "parse", message };
  if (/column|Expected \d+ columns|not found|Not numeric/i.test(message))
    return { kind: "columns", message };
  if (/Wasm expr/i.test(message)) return { kind: "engine", message };
  if (/domain|factorial|non-positive|reject/i.test(message))
    return { kind: "domain", message };
  return { kind: "parse", message };
}

/** Cell as text for comparisons ("" never matches a missing cell). */
function cellText(col: ColumnData, i: number): string {
  const v = col.values[i];
  if (typeof v === "object" && v !== null) return String((v as { epochMs: number }).epochMs);
  return String(v);
}

/**
 * Parse + resolve column refs by exact name against the dataset.
 * Numeric columns are used directly. Non-numeric (text, categorical, date)
 * columns may appear only in `[col] == "text"` / `[col] != "text"`
 * comparisons and in `ismissing([col])`: each such use is lowered to a 0/1
 * indicator column before the Wasm evaluation.
 */
export function prepareExpression(
  source: string,
  dataset: CanonicalDataset,
): {
  parsed: ParsedExpression;
  columns: ExpressionColumnInput[];
  columnMetas: ColumnData[];
} {
  const trimmed = source.trim();
  if (!trimmed) {
    throw new Error("Expression is empty. Enter an allowlisted formula such as log([col]).");
  }
  const parsed0 = parseExpression(trimmed);
  const columns: ExpressionColumnInput[] = [];
  const columnMetas: ColumnData[] = [];
  const refCols: ColumnData[] = [];
  for (const name of parsed0.columnRefs) {
    const col = dataset.columns.find((c) => c.meta.name === name);
    if (!col) {
      const available = dataset.columns.map((c) => c.meta.name).join(", ");
      throw new Error(
        `Column not found: [${name}]. Available columns: ${available || "(none)"}.`,
      );
    }
    refCols.push(col);
    columnMetas.push(col);
    columns.push(isNumeric(col) ? extractNumeric(col) : { values: col.values.map(() => 0), valid: [...col.valid] });
  }
  const refs = [...parsed0.columnRefs];
  const colIndex = (node: MathNode): number | null => {
    const m = node.type === "SymbolNode" ? /^__col_(\d+)$/.exec((node as unknown as { name: string }).name) : null;
    return m ? Number(m[1]) : null;
  };
  const derive = (label: string, input: ExpressionColumnInput): MathNode => {
    refs.push(label);
    columns.push(input);
    return new SymbolNode(`__col_${refs.length - 1}`) as unknown as MathNode;
  };
  const ast = parsed0.ast.transform((node: MathNode) => {
    const n = node as unknown as { type: string; op?: string; args?: MathNode[]; fn?: { name: string }; value?: unknown };
    if (n.type === "OperatorNode" && (n.op === "==" || n.op === "!=") && n.args?.length === 2) {
      const [l, r] = n.args;
      const li = colIndex(l!);
      const ri = colIndex(r!);
      const isStr = (x: MathNode) => x.type === "ConstantNode" && typeof (x as unknown as { value: unknown }).value === "string";
      const pair = li !== null && isStr(r!) ? { i: li, text: String((r as unknown as { value: string }).value) } : ri !== null && isStr(l!) ? { i: ri, text: String((l as unknown as { value: string }).value) } : null;
      if (pair) {
        const col = refCols[pair.i]!;
        const eq = n.op === "==";
        return derive(`[${col.meta.name}] ${n.op} "${pair.text}"`, {
          values: col.values.map((_, i) => (col.valid[i] && (cellText(col, i) === pair.text) === eq ? 1 : 0)),
          valid: [...col.valid],
        });
      }
    }
    if (n.type === "FunctionNode" && n.fn?.name === "ismissing" && n.args?.length === 1) {
      const i = colIndex(n.args[0]!);
      if (i !== null && !isNumeric(refCols[i]!)) {
        const col = refCols[i]!;
        return derive(`ismissing([${col.meta.name}])`, { values: col.valid.map((v) => (v ? 0 : 1)), valid: col.valid.map(() => true) });
      }
    }
    return node;
  });
  // Any other use of a non-numeric column is an error.
  ast.traverse((node: MathNode) => {
    const i = colIndex(node);
    if (i !== null && i < refCols.length && !isNumeric(refCols[i]!)) {
      throw new Error(
        `Column [${refCols[i]!.meta.name}] has type ${refCols[i]!.meta.storedType}; use it only in [col] == "text", [col] != "text" or ismissing([col]) — other expression inputs must be numeric (Float/Integer/Boolean).`,
      );
    }
  });
  return { parsed: { ...parsed0, ast, columnRefs: refs }, columns, columnMetas };
}

function valueNote(v: number, valid: boolean): string | undefined {
  if (!valid) return "missing";
  if (Number.isNaN(v)) return "NaN (present, invalid numeric)";
  if (v === Infinity) return "+Inf (IEEE; present)";
  if (v === -Infinity) return "-Inf (IEEE; present)";
  return undefined;
}

export function previewExpression(
  exports: EngineExports,
  source: string,
  dataset: CanonicalDataset,
  previewRows = 8,
): ExpressionPreviewResult {
  const { parsed, columns } = prepareExpression(source, dataset);
  const nRows = dataset.rowIds.length;
  const result = evaluateExpression(exports, parsed, columns, { nRows });
  let validCount = 0;
  let invalidCount = 0;
  let infOrNanCount = 0;
  for (let i = 0; i < result.values.length; i++) {
    if (result.valid[i]) {
      validCount++;
      const v = result.values[i]!;
      if (!Number.isFinite(v)) infOrNanCount++;
    } else invalidCount++;
  }
  const limit = Math.min(previewRows, result.values.length);
  const rows: ExpressionPreviewRow[] = [];
  for (let i = 0; i < limit; i++) {
    const valid = result.valid[i]!;
    const value = result.values[i]!;
    const note = valueNote(value, valid);
    const row: ExpressionPreviewRow = {
      rowIndex: i,
      value: valid ? value : null,
      valid,
    };
    if (note !== undefined) row.note = note;
    rows.push(row);
  }
  return {
    parsed,
    result,
    rows,
    validCount,
    invalidCount,
    infOrNanCount,
  };
}

export async function applyExpressionColumn(
  exports: EngineExports,
  source: string,
  dataset: CanonicalDataset,
  outputName: string,
): Promise<{ dataset: CanonicalDataset; log: string; preview: ExpressionPreviewResult }> {
  const name = outputName.trim();
  if (!name) {
    throw new Error("Output column name is required.");
  }
  if (dataset.columns.some((c) => c.meta.name === name)) {
    throw new Error(
      `Output column name "${name}" already exists. Choose a different name.`,
    );
  }
  const preview = previewExpression(exports, source, dataset, 8);
  const { parsed, result } = preview;
  const next = await createDataset({
    id: dataset.id,
    columns: [
      ...dataset.columns,
      {
        meta: {
          id: `expr_${dataset.version}_${name}`,
          name,
          storedType: "Float",
          identifierLike: false,
        },
        valid: result.valid,
        values: result.values,
      },
    ],
    rowCount: dataset.rowIds.length,
    parentFingerprint: dataset.fingerprint,
    version: dataset.version + 1,
    rowIds: dataset.rowIds,
  });
  const refs =
    parsed.columnRefs.length > 0
      ? parsed.columnRefs.map((c) => `[${c}]`).join(", ")
      : "(constants)";
  return {
    dataset: next,
    log:
      `expression "${parsed.source}" → [${name}] via Wasm ` +
      `(refs ${refs}; valid ${preview.validCount}/${result.values.length}; ` +
      `Inf/NaN present ${preview.infOrNanCount})`,
    preview,
  };
}
