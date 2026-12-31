/**
 * Apply / preview expressions against a canonical dataset (Wasm-only eval).
 * Parse uses math.js allowlist only — no JS numerical fallback.
 */

import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import { SymbolNode, type MathNode } from "mathjs";
import { compileAst } from "./compile";
import { parseExpression, type ParsedExpression } from "./parse";
import {
  type ExpressionColumnInput,
} from "./evaluate";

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
/** The functions that need the whole column: a formula gives the same value for a row, whatever the other rows are. */
const WHOLE_COLUMN = new Set(["mean", "sum", "rank", "min", "max"]);

/** What is wrong in the formula itself, before any data (null: nothing). */
export function formulaProblem(source: string): string | null {
  if (!source.trim()) return "The formula is empty.";
  try {
    const { ast, columnRefs } = parseExpression(source.trim());
    refuseWholeColumn(ast);
    // A comparison with a text is made on the data; here it only stands for true or false.
    const isText = (x: MathNode) => x.type === "ConstantNode" && typeof (x as unknown as { value: unknown }).value === "string";
    const plain = ast.transform((node: MathNode) => {
      const n = node as unknown as { type: string; op?: string; args?: MathNode[] };
      return n.type === "OperatorNode" && (n.op === "==" || n.op === "!=") && n.args!.some(isText) ? n.args!.find((a) => !isText(a)) ?? node : node;
    });
    compileAst(plain, columnRefs.length);
    return null;
  } catch (err) {
    return (err as Error).message;
  }
}

function refuseWholeColumn(ast: MathNode): void {
  ast.traverse((node: MathNode) => {
    const n = node as unknown as { type: string; fn?: { name: string }; args?: MathNode[] };
    const name = n.type === "FunctionNode" ? n.fn!.name : "";
    if (WHOLE_COLUMN.has(name) && n.args!.length < 2) throw new Error(wholeColumn(name));
  });
}

const wholeColumn = (name: string): string =>
  name === "rank"
    ? "rank needs the whole column, and a formula works row by row. To put the rows in order, use sort_rows."
    : `${name} of one column needs the whole column, and a formula works row by row. For several columns of a row: ${name === "mean" || name === "sum" ? `row${name}` : name}([a], [b]). For a value learned from a column, use group_stats, or scale_standard and the other scalings.`;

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
  refuseWholeColumn(parsed0.ast);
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
