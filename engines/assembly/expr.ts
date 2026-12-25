/**
 * Expression bytecode evaluator (P-15).
 * Host compiles math.js AST → opcodes; all numeric evaluation runs here.
 * Missing propagates as missing. Division by zero follows IEEE (Inf/NaN),
 * kept as present (invalid display, not missing).
 */

import { f64Load, f64Store, i32Load } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN } from "./kernels";
import { gammaLanczos, factorialInt, erfApprox } from "./special";

// Opcodes (must match host compile.ts)
export const OP_CONST: i32 = 1;
export const OP_COL: i32 = 2;
export const OP_ADD: i32 = 3;
export const OP_SUB: i32 = 4;
export const OP_MUL: i32 = 5;
export const OP_DIV: i32 = 6;
export const OP_POW: i32 = 7;
export const OP_NEG: i32 = 8;
export const OP_EQ: i32 = 9;
export const OP_NE: i32 = 10;
export const OP_LT: i32 = 11;
export const OP_LE: i32 = 12;
export const OP_GT: i32 = 13;
export const OP_GE: i32 = 14;
export const OP_AND: i32 = 15;
export const OP_OR: i32 = 16;
export const OP_NOT: i32 = 17;
export const OP_ABS: i32 = 18;
export const OP_SQRT: i32 = 19;
export const OP_CBRT: i32 = 20;
export const OP_EXP: i32 = 21;
export const OP_LOG: i32 = 22;
export const OP_LOG10: i32 = 23;
export const OP_LOG1P: i32 = 24;
export const OP_LOG2: i32 = 25;
export const OP_SIN: i32 = 26;
export const OP_COS: i32 = 27;
export const OP_TAN: i32 = 28;
export const OP_ASIN: i32 = 29;
export const OP_ACOS: i32 = 30;
export const OP_ATAN: i32 = 31;
export const OP_SINH: i32 = 32;
export const OP_COSH: i32 = 33;
export const OP_TANH: i32 = 34;
export const OP_ASINH: i32 = 35;
export const OP_ACOSH: i32 = 36;
export const OP_ATANH: i32 = 37;
export const OP_GAMMA: i32 = 38;
export const OP_FACTORIAL: i32 = 39;
export const OP_ERF: i32 = 40;
export const OP_ROUND: i32 = 41;
export const OP_CLIP: i32 = 42; // pops hi, lo, x → clip(x,lo,hi)
export const OP_MIN2: i32 = 43;
export const OP_MAX2: i32 = 44;
export const OP_FLOOR: i32 = 45;
export const OP_CEIL: i32 = 46;
export const OP_SIGN: i32 = 47;
export const OP_TRUNC: i32 = 48;
export const OP_MOD: i32 = 49; // Python / pandas sign convention; b = 0 → missing
export const OP_ATAN2: i32 = 50;
export const OP_HYPOT: i32 = 51;
export const OP_ROUNDD: i32 = 52; // round(x, d): half away from zero at d decimals
export const OP_IF: i32 = 53; // pops b, a, cond → cond ? a : b (missing cond → missing)
export const OP_ISMISSING: i32 = 54; // always present: 1 when the operand is missing
export const OP_ROWAGG: i32 = 55; // + kind, n operands: pops n → 0 mean 1 sum 2 std 3 min 4 max 5 count

const STACK_CAP: i32 = 64;
const LN10: f64 = 2.302585092994046;
const LN2: f64 = 0.6931471805599453;

@inline
function u8Load(ptr: usize, index: i32): u8 {
  return load<u8>(ptr + usize(index));
}

@inline
function u8Store(ptr: usize, index: i32, value: u8): void {
  store<u8>(ptr + usize(index), value);
}

@inline
function truthy(v: f64): bool {
  return v != 0.0 && isFinite(v);
}

// Correctly rounded library functions (AssemblyScript's ports of musl): the former closed forms lost
// accuracy — log(x + √(x² + 1)) overflows for |x| > 1e154 and cancels for negative x; log(1 + x) loses the
// relative accuracy of small results; pow(|x|, 1/3) is not exact on cubes.
function cbrtF64(x: f64): f64 {
  return Math.cbrt(x);
}

function asinhF64(x: f64): f64 {
  return Math.asinh(x);
}

function acoshF64(x: f64): f64 {
  if (x < 1.0) return NaN;
  return Math.acosh(x);
}

function atanhF64(x: f64): f64 {
  if (x <= -1.0 || x >= 1.0) return NaN;
  return Math.atanh(x);
}

function log1pF64(x: f64): f64 {
  if (x <= -1.0) return NaN;
  return Math.log1p(x);
}

/** Half away from zero to 0 decimal places (P-29). */
function roundHalfAway(x: f64): f64 {
  if (!isFinite(x)) return x;
  const s: f64 = x < 0.0 ? -1.0 : 1.0;
  // floor(|x| + 0.5) would round 0.49999999999999994 up (the addition rounds to 1); compare the exact fraction.
  const ax = abs(x);
  let r = floor(ax);
  if (ax - r >= 0.5) r += 1.0;
  return s * r;
}

/**
 * Evaluate compiled expression for all rows.
 * cols: row-major nRows×nCols f64; colValid: row-major u8.
 * scratch: ≥ STACK_CAP f64 + STACK_CAP u8.
 */
export function exprEval(
  ops: usize,
  nOps: i32,
  consts: usize,
  cols: usize,
  colValid: usize,
  nRows: i32,
  nCols: i32,
  out: usize,
  outValid: usize,
  scratch: usize,
): i32 {
  if (nRows < 0 || nCols < 0 || nOps < 0) return ERR_SHAPE;
  const stackVals = scratch;
  const stackValid = scratch + usize(STACK_CAP) * 8;

  for (let row = 0; row < nRows; row++) {
    let sp: i32 = 0;
    let pc: i32 = 0;
    let rowFail: bool = false;

    while (pc < nOps && !rowFail) {
      const op = i32Load(ops, pc);
      pc++;

      if (op == OP_CONST) {
        if (sp >= STACK_CAP || pc >= nOps) return ERR_SHAPE;
        const ci = i32Load(ops, pc);
        pc++;
        f64Store(stackVals, sp, f64Load(consts, ci));
        u8Store(stackValid, sp, 1);
        sp++;
      } else if (op == OP_COL) {
        if (sp >= STACK_CAP || pc >= nOps) return ERR_SHAPE;
        const cj = i32Load(ops, pc);
        pc++;
        if (cj < 0 || cj >= nCols) return ERR_SHAPE;
        const idx = row * nCols + cj;
        const ok = u8Load(colValid, idx);
        f64Store(stackVals, sp, ok != 0 ? f64Load(cols, idx) : 0);
        u8Store(stackValid, sp, ok);
        sp++;
      } else if (op == OP_NEG || op == OP_NOT || op == OP_ABS || op == OP_SQRT ||
        op == OP_CBRT || op == OP_EXP || op == OP_LOG || op == OP_LOG10 ||
        op == OP_LOG1P || op == OP_LOG2 || op == OP_SIN || op == OP_COS ||
        op == OP_TAN || op == OP_ASIN || op == OP_ACOS || op == OP_ATAN ||
        op == OP_SINH || op == OP_COSH || op == OP_TANH || op == OP_ASINH ||
        op == OP_ACOSH || op == OP_ATANH || op == OP_GAMMA || op == OP_FACTORIAL ||
        op == OP_ERF || op == OP_ROUND || op == OP_FLOOR || op == OP_CEIL ||
        op == OP_SIGN || op == OP_TRUNC) {
        if (sp < 1) return ERR_SHAPE;
        const aOk = u8Load(stackValid, sp - 1);
        if (aOk == 0) {
          // missing stays missing
        } else {
          const a = f64Load(stackVals, sp - 1);
          let y: f64 = 0;
          let ok: u8 = 1;
          if (op == OP_NEG) y = -a;
          else if (op == OP_NOT) y = truthy(a) ? 0.0 : 1.0;
          else if (op == OP_ABS) y = abs(a);
          else if (op == OP_SQRT) {
            if (a < 0.0) {
              y = 0;
              ok = 0;
            } else y = Math.sqrt(a);
          } else if (op == OP_CBRT) y = cbrtF64(a);
          else if (op == OP_EXP) y = Math.exp(a);
          else if (op == OP_LOG) {
            if (a <= 0.0) {
              y = 0;
              ok = 0;
            } else y = Math.log(a);
          } else if (op == OP_LOG10) {
            if (a <= 0.0) {
              y = 0;
              ok = 0;
            } else y = Math.log(a) / LN10;
          } else if (op == OP_LOG1P) {
            y = log1pF64(a);
            if (!isFinite(y) && a <= -1.0) {
              y = 0;
              ok = 0;
            }
          } else if (op == OP_LOG2) {
            if (a <= 0.0) {
              y = 0;
              ok = 0;
            } else y = Math.log(a) / LN2;
          } else if (op == OP_SIN) y = Math.sin(a);
          else if (op == OP_COS) y = Math.cos(a);
          else if (op == OP_TAN) y = Math.tan(a);
          else if (op == OP_ASIN) {
            if (a < -1.0 || a > 1.0) {
              y = 0;
              ok = 0;
            } else y = Math.asin(a);
          } else if (op == OP_ACOS) {
            if (a < -1.0 || a > 1.0) {
              y = 0;
              ok = 0;
            } else y = Math.acos(a);
          } else if (op == OP_ATAN) y = Math.atan(a);
          else if (op == OP_SINH) y = Math.sinh(a);
          else if (op == OP_COSH) y = Math.cosh(a);
          else if (op == OP_TANH) y = Math.tanh(a);
          else if (op == OP_ASINH) y = asinhF64(a);
          else if (op == OP_ACOSH) {
            y = acoshF64(a);
            if (!isFinite(y)) {
              y = 0;
              ok = 0;
            }
          } else if (op == OP_ATANH) {
            y = atanhF64(a);
            if (!isFinite(y)) {
              y = 0;
              ok = 0;
            }
          } else if (op == OP_GAMMA) {
            y = gammaLanczos(a);
            if (!isFinite(y)) {
              y = 0;
              ok = 0;
            }
          } else if (op == OP_FACTORIAL) {
            y = factorialInt(a);
            if (!isFinite(y)) {
              y = 0;
              ok = 0;
            }
          } else if (op == OP_ERF) y = erfApprox(a);
          else if (op == OP_ROUND) y = roundHalfAway(a);
          else if (op == OP_FLOOR) y = floor(a);
          else if (op == OP_CEIL) y = ceil(a);
          else if (op == OP_SIGN) y = a > 0 ? 1.0 : a < 0 ? -1.0 : a == 0 ? 0.0 : a;
          else if (op == OP_TRUNC) y = trunc(a);
          f64Store(stackVals, sp - 1, y);
          u8Store(stackValid, sp - 1, ok);
        }
      } else if (
        op == OP_ADD ||
        op == OP_SUB ||
        op == OP_MUL ||
        op == OP_DIV ||
        op == OP_POW ||
        op == OP_EQ ||
        op == OP_NE ||
        op == OP_LT ||
        op == OP_LE ||
        op == OP_GT ||
        op == OP_GE ||
        op == OP_AND ||
        op == OP_OR ||
        op == OP_MIN2 ||
        op == OP_MAX2 ||
        op == OP_MOD ||
        op == OP_ATAN2 ||
        op == OP_HYPOT ||
        op == OP_ROUNDD
      ) {
        if (sp < 2) return ERR_SHAPE;
        const bOk = u8Load(stackValid, sp - 1);
        const aOk = u8Load(stackValid, sp - 2);
        const b = f64Load(stackVals, sp - 1);
        const a = f64Load(stackVals, sp - 2);
        sp--;
        if (aOk == 0 || bOk == 0) {
          f64Store(stackVals, sp - 1, 0);
          u8Store(stackValid, sp - 1, 0);
        } else {
          let y: f64 = 0;
          if (op == OP_ADD) y = a + b;
          else if (op == OP_SUB) y = a - b;
          else if (op == OP_MUL) y = a * b;
          else if (op == OP_DIV) y = a / b; // IEEE Inf/NaN
          else if (op == OP_POW) y = Math.pow(a, b);
          else if (op == OP_EQ) y = a == b ? 1.0 : 0.0;
          else if (op == OP_NE) y = a != b ? 1.0 : 0.0;
          else if (op == OP_LT) y = a < b ? 1.0 : 0.0;
          else if (op == OP_LE) y = a <= b ? 1.0 : 0.0;
          else if (op == OP_GT) y = a > b ? 1.0 : 0.0;
          else if (op == OP_GE) y = a >= b ? 1.0 : 0.0;
          else if (op == OP_AND) y = truthy(a) && truthy(b) ? 1.0 : 0.0;
          else if (op == OP_OR) y = truthy(a) || truthy(b) ? 1.0 : 0.0;
          else if (op == OP_MIN2) y = a < b ? a : b;
          else if (op == OP_MAX2) y = a > b ? a : b;
          else if (op == OP_ATAN2) y = Math.atan2(a, b);
          else if (op == OP_HYPOT) y = Math.hypot(a, b);
          let ok: u8 = 1;
          if (op == OP_MOD) {
            if (b == 0 || !isFinite(a) || !isFinite(b)) ok = 0;
            else {
              y = a % b;
              if (y != 0 && (y < 0) != (b < 0)) y += b;
            }
          } else if (op == OP_ROUNDD) {
            if (b != floor(b) || b < -15 || b > 15) ok = 0;
            else if (!isFinite(a)) y = a;
            else {
              const f = Math.pow(10.0, b);
              const sg: f64 = a < 0 ? -1.0 : 1.0;
              y = (sg * floor(abs(a) * f + 0.5)) / f;
            }
          }
          f64Store(stackVals, sp - 1, ok ? y : 0);
          u8Store(stackValid, sp - 1, ok);
        }
      } else if (op == OP_CLIP) {
        // stack: ..., x, lo, hi  (math.js clip(x, min, max))
        if (sp < 3) return ERR_SHAPE;
        const hiOk = u8Load(stackValid, sp - 1);
        const loOk = u8Load(stackValid, sp - 2);
        const xOk = u8Load(stackValid, sp - 3);
        const hi = f64Load(stackVals, sp - 1);
        const lo = f64Load(stackVals, sp - 2);
        const x = f64Load(stackVals, sp - 3);
        sp -= 2;
        if (xOk == 0 || loOk == 0 || hiOk == 0) {
          f64Store(stackVals, sp - 1, 0);
          u8Store(stackValid, sp - 1, 0);
        } else {
          let y = x;
          if (y < lo) y = lo;
          if (y > hi) y = hi;
          f64Store(stackVals, sp - 1, y);
          u8Store(stackValid, sp - 1, 1);
        }
      } else if (op == OP_IF) {
        if (sp < 3) return ERR_SHAPE;
        const cOk = u8Load(stackValid, sp - 3);
        const cv = f64Load(stackVals, sp - 3);
        const pick = cOk == 0 ? -1 : truthy(cv) ? sp - 2 : sp - 1;
        const v = pick < 0 ? 0.0 : f64Load(stackVals, pick);
        const vOk: u8 = pick < 0 ? 0 : u8Load(stackValid, pick);
        sp -= 2;
        f64Store(stackVals, sp - 1, vOk ? v : 0);
        u8Store(stackValid, sp - 1, vOk);
      } else if (op == OP_ISMISSING) {
        if (sp < 1) return ERR_SHAPE;
        const m: f64 = u8Load(stackValid, sp - 1) == 0 ? 1.0 : 0.0;
        f64Store(stackVals, sp - 1, m);
        u8Store(stackValid, sp - 1, 1);
      } else if (op == OP_ROWAGG) {
        if (pc + 1 >= nOps) return ERR_SHAPE;
        const kind = i32Load(ops, pc);
        const cnt = i32Load(ops, pc + 1);
        pc += 2;
        if (cnt < 1 || sp < cnt) return ERR_SHAPE;
        let n: i32 = 0;
        let sum: f64 = 0;
        let comp: f64 = 0;
        let lo: f64 = Infinity;
        let hi: f64 = -Infinity;
        for (let t = sp - cnt; t < sp; t++) {
          if (u8Load(stackValid, t) == 0) continue;
          const v = f64Load(stackVals, t);
          n++;
          const tt = sum + v; // Neumaier
          if (abs(sum) >= abs(v)) comp += sum - tt + v;
          else comp += v - tt + sum;
          sum = tt;
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        sum += comp;
        let y: f64 = 0;
        let ok: u8 = n > 0 ? 1 : 0;
        if (kind == 0) y = sum / f64(n);
        else if (kind == 1) y = sum;
        else if (kind == 2) {
          if (n < 2) ok = 0;
          else {
            const mean = sum / f64(n);
            let ss: f64 = 0;
            for (let t = sp - cnt; t < sp; t++) {
              if (u8Load(stackValid, t) == 0) continue;
              const d = f64Load(stackVals, t) - mean;
              ss += d * d;
            }
            y = Math.sqrt(ss / f64(n - 1));
          }
        } else if (kind == 3) y = lo;
        else if (kind == 4) y = hi;
        else if (kind == 5) {
          y = f64(n);
          ok = 1;
        } else return ERR_DOMAIN;
        sp -= cnt - 1;
        f64Store(stackVals, sp - 1, ok ? y : 0);
        u8Store(stackValid, sp - 1, ok);
      } else {
        return ERR_DOMAIN;
      }
    }

    if (sp != 1) return ERR_SHAPE;
    f64Store(out, row, f64Load(stackVals, 0));
    u8Store(outValid, row, u8Load(stackValid, 0));
  }
  return OK;
}

/**
 * Reduce mean/sum/min/max over present values (Neumaier for sum/mean).
 * kind: 0=mean, 1=sum, 2=min, 3=max. Empty → ERR_EMPTY via kernels codes.
 */
export function exprReduce(
  values: usize,
  valid: usize,
  n: i32,
  kind: i32,
  outPtr: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  let count: i32 = 0;
  let sum: f64 = 0;
  let c: f64 = 0; // Neumaier compensation
  let mn: f64 = Infinity;
  let mx: f64 = -Infinity;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) continue;
    const v = f64Load(values, i);
    if (!isFinite(v) && kind != 1 && kind != 0) {
      // still count non-finite for min/max IEEE
    }
    count++;
    if (kind == 0 || kind == 1) {
      const t = sum + v;
      if (abs(sum) >= abs(v)) c += sum - t + v;
      else c += v - t + sum;
      sum = t;
    }
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  if (count == 0) return -2; // ERR_EMPTY
  let out: f64 = 0;
  if (kind == 0) out = (sum + c) / f64(count);
  else if (kind == 1) out = sum + c;
  else if (kind == 2) out = mn;
  else if (kind == 3) out = mx;
  else return ERR_DOMAIN;
  f64Store(outPtr, 0, out);
  return OK;
}
