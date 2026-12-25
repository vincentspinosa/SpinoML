/**
 * Wasm-backed expression evaluation (P-15 / P-16).
 * math.js is never used for numeric evaluation.
 */

import type { MathNode } from "mathjs";
import type { EngineExports } from "../../engine/types";
import { alloc, readF64, writeF64, writeI32 } from "../../engine/memory";
import { transformAverageRank } from "../../engine/preprocess-api";
import { compileAst, type CompiledExpression } from "./compile";
import type { ParsedExpression } from "./parse";

// re-export for callers that imported evaluate from the old stub path
export type { ParsedExpression };

export interface ExpressionColumnInput {
  /** Row-aligned numeric values (placeholders ok where missing). */
  values: number[];
  valid: boolean[];
}

export interface ExpressionEvalResult {
  values: number[];
  valid: boolean[];
}

type AnyNode = MathNode & {
  type: string;
  fn?: { name: string } | string;
  args?: MathNode[];
  op?: string;
  content?: MathNode;
  name?: string;
  value?: unknown;
};

function fnName(node: AnyNode): string {
  if (!node.fn) return "";
  if (typeof node.fn === "string") return node.fn;
  return node.fn.name;
}

function packValid(exports: EngineExports, valid: boolean[]): number {
  const ptr = alloc(exports, valid.length);
  const view = new Uint8Array(exports.memory.buffer, ptr, valid.length);
  for (let i = 0; i < valid.length; i++) view[i] = valid[i] ? 1 : 0;
  return ptr;
}

function readValid(exports: EngineExports, ptr: number, n: number): boolean[] {
  const view = new Uint8Array(exports.memory.buffer, ptr, n);
  return Array.from(view, (v) => v !== 0);
}

function runBytecode(
  exports: EngineExports,
  compiled: CompiledExpression,
  columns: ExpressionColumnInput[],
): ExpressionEvalResult {
  const nRows = columns[0]?.values.length ?? 0;
  const nCols = columns.length;
  for (const c of columns) {
    if (c.values.length !== nRows || c.valid.length !== nRows) {
      throw new Error("Column length mismatch");
    }
  }
  if (compiled.nCols > nCols) {
    throw new Error("Compiled expression references more columns than provided");
  }

  // Row-major cols
  const flat = new Float64Array(nRows * Math.max(nCols, 1));
  const flatValid = new Uint8Array(nRows * Math.max(nCols, 1));
  for (let r = 0; r < nRows; r++) {
    for (let c = 0; c < nCols; c++) {
      const i = r * nCols + c;
      flat[i] = columns[c]!.values[r]!;
      flatValid[i] = columns[c]!.valid[r] ? 1 : 0;
    }
  }

  const opsPtr = alloc(exports, Math.max(compiled.ops.length, 1) * 4);
  const constPtr = alloc(exports, Math.max(compiled.consts.length, 1) * 8);
  const colsPtr = alloc(exports, Math.max(flat.length, 1) * 8);
  const validPtr = alloc(exports, Math.max(flatValid.length, 1));
  const outPtr = alloc(exports, Math.max(nRows, 1) * 8);
  const outValidPtr = alloc(exports, Math.max(nRows, 1));
  const scratch = alloc(exports, 64 * 8 + 64);

  writeI32(exports, opsPtr, compiled.ops);
  if (compiled.consts.length) writeF64(exports, constPtr, compiled.consts);
  writeF64(exports, colsPtr, flat);
  new Uint8Array(exports.memory.buffer, validPtr, flatValid.length).set(
    flatValid,
  );

  const rc = exports.exprEval(
    opsPtr,
    compiled.ops.length,
    constPtr,
    colsPtr,
    validPtr,
    nRows,
    Math.max(nCols, 1),
    outPtr,
    outValidPtr,
    scratch,
  );
  if (rc !== 0) {
    throw new Error(`Wasm exprEval failed with code ${rc}`);
  }
  return {
    values: Array.from(readF64(exports, outPtr, nRows)),
    valid: readValid(exports, outValidPtr, nRows),
  };
}

function reduceKind(name: string): number {
  if (name === "mean") return 0;
  if (name === "sum") return 1;
  if (name === "min") return 2;
  if (name === "max") return 3;
  throw new Error(`Not a reduction: ${name}`);
}

function broadcastScalar(
  n: number,
  value: number,
  ok: boolean,
): ExpressionEvalResult {
  return {
    values: Array.from({ length: n }, () => (ok ? value : 0)),
    valid: Array.from({ length: n }, () => ok),
  };
}

function evalNode(
  exports: EngineExports,
  node: MathNode,
  columns: ExpressionColumnInput[],
  nColumnRefs: number,
): ExpressionEvalResult {
  const n = node as AnyNode;
  const nRows = columns[0]?.values.length ?? 0;

  // Parentheses
  if (n.type === "ParenthesisNode") {
    return evalNode(exports, n.content!, columns, nColumnRefs);
  }

  // Reductions / rank
  if (n.type === "FunctionNode") {
    const name = fnName(n);
    const args = n.args ?? [];
    if (
      (name === "mean" || name === "sum" || name === "min" || name === "max") &&
      args.length === 1
    ) {
      const child = evalNode(exports, args[0]!, columns, nColumnRefs);
      const vPtr = alloc(exports, Math.max(child.values.length, 1) * 8);
      const mask = packValid(exports, child.valid);
      const out = alloc(exports, 8);
      writeF64(exports, vPtr, child.values);
      const rc = exports.exprReduce(
        vPtr,
        mask,
        child.values.length,
        reduceKind(name),
        out,
      );
      if (rc === -2) {
        return broadcastScalar(nRows, 0, false);
      }
      if (rc !== 0) {
        throw new Error(`Wasm exprReduce(${name}) failed with code ${rc}`);
      }
      const scalar = readF64(exports, out, 1)[0]!;
      return broadcastScalar(nRows, scalar, true);
    }
    if (name === "rank" && args.length === 1) {
      const child = evalNode(exports, args[0]!, columns, nColumnRefs);
      return transformAverageRank(exports, child.values, child.valid);
    }
    if ((name === "min" || name === "max") && args.length === 1) {
      // already handled
    }
  }

  // Element-wise: compile subtree and run
  const compiled = compileAst(node, nColumnRefs);
  return runBytecode(exports, compiled, columns);
}

/**
 * Evaluate a parsed expression over column inputs (same length).
 * All numeric work is Wasm — no math.js evaluate / JS Math fallback for results.
 * When there are no column refs, pass `nRows` (default 1) to broadcast a constant.
 */
export function evaluateExpression(
  exports: EngineExports,
  parsed: ParsedExpression,
  columns: ExpressionColumnInput[],
  options: { nRows?: number } = {},
): ExpressionEvalResult {
  if (parsed.columnRefs.length === 0) {
    const nRows = options.nRows ?? columns[0]?.values.length ?? 1;
    const s = evaluateExpressionScalar(exports, parsed);
    return broadcastScalar(nRows, s.value, s.valid);
  }
  if (columns.length !== parsed.columnRefs.length) {
    throw new Error(
      `Expected ${parsed.columnRefs.length} columns, got ${columns.length}`,
    );
  }
  return evalNode(exports, parsed.ast, columns, parsed.columnRefs.length);
}

/** Evaluate when the expression has no column refs (constants only). */
export function evaluateExpressionScalar(
  exports: EngineExports,
  parsed: ParsedExpression,
): { value: number; valid: boolean } {
  if (parsed.columnRefs.length !== 0) {
    throw new Error("Scalar eval requires an expression with no column refs");
  }
  const dummy: ExpressionColumnInput = { values: [0], valid: [true] };
  const compiled = compileAst(parsed.ast, 0);
  const result = runBytecode(exports, compiled, [dummy]);
  return { value: result.values[0]!, valid: result.valid[0]! };
}
