/**
 * Apply / preview expressions against a canonical dataset (Wasm-only eval).
 * Parse uses math.js allowlist only — no JS numerical fallback.
 */

import { holdsLong, type CanonicalDataset, type ColumnData, type DatetimeValue } from "../../dataset/types";
import { parseDatetimeToken, parseDateWithFormat } from "../import/dates";
import { FALSE_WORDS, TRUE_WORDS } from "../import/settings";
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

/**
 * `[column] == "text"`: which values of the column are that text. A text that can't be a value of its type is an
 * error: the comparison would never be true, and nothing would say it.
 */
function matching(col: ColumnData, text: string): (v: ColumnData["values"][number]) => boolean {
  const refuse = (holds: string, like: string) => new Error(`Column [${col.meta.name}] holds ${holds}, and "${text}" isn't one: write it like ${like}.`);
  const word = text.trim();
  switch (col.meta.storedType) {
    case "Date": {
      const day = parseDateWithFormat(word, "YYYY-MM-DD");
      if (day === null) throw refuse("dates", '"2024-12-31"');
      return (v) => v === day;
    }
    case "Datetime": {
      const time = parseDatetimeToken(word, "YYYY-MM-DD");
      if (time === null) throw refuse("dates with a time", '"2024-12-31T18:30:00"');
      // The same instant; when one of the two has no offset from UTC, the same clock.
      const clock = (t: DatetimeValue) => t.epochMs + (t.offsetMinutes ?? 0) * 60_000;
      return (v) => ((v as DatetimeValue).naive || time.naive ? clock(v as DatetimeValue) === clock(time) : (v as DatetimeValue).epochMs === time.epochMs);
    }
    case "Boolean": {
      const yes = TRUE_WORDS.has(word.toLowerCase());
      if (!yes && !FALSE_WORDS.has(word.toLowerCase())) throw refuse("true and false", '"true" or "false"');
      return (v) => v === yes;
    }
    case "Integer":
    case "Float": {
      const number = word === "" ? NaN : Number(word);
      if (Number.isNaN(number)) throw refuse("numbers", "1.5, without quotes");
      const whole = /^[+-]?\d+$/.test(word) ? BigInt(word) : Number.isInteger(number) ? BigInt(number) : null; // exact, however long it is
      return (v) => (typeof v === "bigint" ? v === whole : v === number);
    }
    default:
      return (v) => v === text;
  }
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
  const exact: boolean[] = [];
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
    exact.push(isNumeric(col) && !holdsLong(col));
    columns.push(exact.at(-1) ? extractNumeric(col) : { values: col.values.map(() => 0), valid: [...col.valid] });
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
        const same = matching(col, pair.text);
        return derive(`[${col.meta.name}] ${n.op} "${pair.text}"`, {
          values: col.values.map((v, i) => (col.valid[i] && same(v) === eq ? 1 : 0)),
          valid: [...col.valid],
        });
      }
    }
    if (n.type === "FunctionNode" && n.fn?.name === "ismissing" && n.args?.length === 1) {
      const i = colIndex(n.args[0]!);
      if (i !== null && !exact[i]) {
        const col = refCols[i]!;
        return derive(`ismissing([${col.meta.name}])`, { values: col.valid.map((v) => (v ? 0 : 1)), valid: col.valid.map(() => true) });
      }
    }
    return node;
  });
  // Any other use of a non-numeric column, or of numbers that would be rounded, is an error.
  ast.traverse((node: MathNode) => {
    const i = colIndex(node);
    if (i !== null && i < refCols.length && !exact[i]) {
      const name = refCols[i]!.meta.name;
      if (isNumeric(refCols[i]!)) throw new Error(`Column [${name}] holds whole numbers of more than 15 digits, which a formula would round. To find one of them, write it between quotes: [${name}] == "1234567890123456789". To calculate with rounded numbers, cast the column to Float first.`);
      throw new Error(
        `Column [${refCols[i]!.meta.name}] has type ${refCols[i]!.meta.storedType}; use it only in [col] == "text", [col] != "text" or ismissing([col]) — other expression inputs must be numeric (Float/Integer/Boolean).`,
      );
    }
  });
  return { parsed: { ...parsed0, ast, columnRefs: refs }, columns, columnMetas };
}
