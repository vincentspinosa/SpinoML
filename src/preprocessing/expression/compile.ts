/**
 * Compile math.js AST → Wasm expression bytecode.
 * Parse/allowlist only via math.js; no numerical evaluation here.
 */

import type { MathNode } from "mathjs";
import { BINARY_OP, OP, ROW_AGG_KIND, UNARY_FN_OPS } from "./opcodes";

export interface CompiledExpression {
  ops: number[];
  consts: number[];
  /** Number of column slots referenced (max index + 1). */
  nCols: number;
}

type AnyNode = MathNode & {
  type: string;
  op?: string;
  fn?: { name: string } | string;
  args?: MathNode[];
  value?: number | boolean | string;
  name?: string;
  isPrefix?: boolean;
  content?: MathNode;
  condition?: MathNode;
  trueExpr?: MathNode;
  falseExpr?: MathNode;
};

function fnName(node: AnyNode): string {
  if (!node.fn) return "";
  if (typeof node.fn === "string") return node.fn;
  return node.fn.name;
}

function emit(ops: number[], ...codes: number[]): void {
  ops.push(...codes);
}

/**
 * Compile a validated AST. Column symbols are `__col_0` … from parseExpression.
 * Reductions (mean/sum/min/max/rank with 1 arg) are not compiled here — the
 * host evaluate path lowers them separately.
 */
export function compileAst(ast: MathNode, nColumnRefs: number): CompiledExpression {
  const ops: number[] = [];
  const consts: number[] = [];

  const pushConst = (v: number): void => {
    const idx = consts.length;
    consts.push(v);
    emit(ops, OP.CONST, idx);
  };

  const walk = (node: MathNode): void => {
    const n = node as AnyNode;
    switch (n.type) {
      case "ConstantNode": {
        const v = n.value;
        if (typeof v === "boolean") pushConst(v ? 1 : 0);
        else if (typeof v === "number") pushConst(v);
        else throw new Error(`Text constant "${String(v)}" can only be compared with == or != to a text column.`);
        return;
      }
      case "SymbolNode": {
        const name = n.name ?? "";
        const m = /^__col_(\d+)$/.exec(name);
        if (!m) throw new Error(`Unknown word: ${name}. A column is written between brackets, [${name}], and a text between quotes, "${name}".`);
        const idx = Number(m[1]);
        if (idx < 0 || idx >= nColumnRefs) {
          throw new Error(`Column index out of range: ${idx}`);
        }
        emit(ops, OP.COL, idx);
        return;
      }
      case "ParenthesisNode": {
        walk(n.content!);
        return;
      }
      case "ConditionalNode": {
        walk(n.condition!);
        walk(n.trueExpr!);
        walk(n.falseExpr!);
        emit(ops, OP.IF);
        return;
      }
      case "OperatorNode": {
        const op = n.op ?? "";
        const args = n.args ?? [];
        if (op === "-" && args.length === 1) {
          walk(args[0]!);
          emit(ops, OP.NEG);
          return;
        }
        if (op === "+" && args.length === 1) {
          walk(args[0]!);
          return;
        }
        if ((op === "not" || op === "~") && args.length === 1) {
          walk(args[0]!);
          emit(ops, OP.NOT);
          return;
        }
        if (args.length !== 2) {
          throw new Error(`Operator ${op} expects 2 args (got ${args.length})`);
        }
        const code = BINARY_OP[op];
        if (code === undefined) {
          throw new Error(`The operator ${op} does not exist in formulas (use + - * / % ^, == != < <= > >=, and, or, not).`);
        }
        walk(args[0]!);
        walk(args[1]!);
        emit(ops, code);
        return;
      }
      case "FunctionNode": {
        const name = fnName(n);
        const args = n.args ?? [];
        if (name === "if") {
          if (args.length !== 3) throw new Error("if(condition, then, else) needs 3 args");
          for (const a of args) walk(a);
          emit(ops, OP.IF);
          return;
        }
        if (name === "round" && args.length === 2) {
          walk(args[0]!);
          walk(args[1]!);
          emit(ops, OP.ROUNDD);
          return;
        }
        if (name === "mod" || name === "atan2" || name === "hypot") {
          if (args.length !== 2) throw new Error(`${name} expects 2 args`);
          walk(args[0]!);
          walk(args[1]!);
          emit(ops, BINARY_OP[name]!);
          return;
        }
        if (ROW_AGG_KIND[name] !== undefined) {
          if (args.length < 1 || args.length > 60) throw new Error(`${name} expects 1 to 60 args`);
          for (const a of args) walk(a);
          emit(ops, OP.ROWAGG, ROW_AGG_KIND[name]!, args.length);
          return;
        }
        if (name === "clip") {
          if (args.length !== 3) throw new Error("clip(x, min, max) needs 3 args");
          walk(args[0]!);
          walk(args[1]!);
          walk(args[2]!);
          emit(ops, OP.CLIP);
          return;
        }
        if (name === "min" || name === "max") {
          if (args.length >= 2) {
            walk(args[0]!);
            for (const a of args.slice(1)) {
              walk(a);
              emit(ops, name === "min" ? OP.MIN2 : OP.MAX2);
            }
            return;
          }
          throw new Error(
            `${name} with ${args.length} args is a reduction — use evaluateExpression host path`,
          );
        }
        if (
          name === "mean" ||
          name === "sum" ||
          name === "rank"
        ) {
          throw new Error(
            `${name} is a reduction/rank — use evaluateExpression host path`,
          );
        }
        const u = UNARY_FN_OPS[name];
        if (u === undefined) {
          throw new Error(`Cannot compile function: ${name}`);
        }
        if (args.length !== 1) {
          throw new Error(`${name} expects 1 arg`);
        }
        walk(args[0]!);
        emit(ops, u);
        return;
      }
      default:
        throw new Error(n.type === "AssignmentNode" ? "To compare two values, write == (not =)." : `This is not possible in a formula (${n.type.replace(/Node$/, "")}).`);
    }
  };

  walk(ast);
  return { ops, consts, nCols: nColumnRefs };
}
