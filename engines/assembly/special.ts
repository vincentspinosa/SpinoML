/**
 * Special functions for expressions (P-16): gamma (Lanczos), factorial, erf.
 * Binary64 only. No JS numerical path.
 */

import { f64Load, f64Store } from "./memory";
import { OK, ERR_SHAPE } from "./kernels";

const PI: f64 = 3.14159265358979323846;
const SQRT_PI: f64 = 1.77245385090551602729;
const LN_SQRT_2PI: f64 = 0.91893853320467274178;

@inline
function u8Load(ptr: usize, index: i32): u8 {
  return load<u8>(ptr + usize(index));
}

@inline
function u8Store(ptr: usize, index: i32, value: u8): void {
  store<u8>(ptr + usize(index), value);
}

/**
 * Lanczos log Γ(z), g=7 (same coefficients as gammaLanczos).
 * Used by PCA Minka MLE (`math.lgamma` / sklearn `_assess_dimension`).
 * Poles at non-positive integers → NaN (invalid).
 */
export function logGammaLanczos(z: f64): f64 {
  if (!isFinite(z)) return z;
  if (z <= 0.0 && floor(z) == z) return NaN;

  if (z < 0.5) {
    const sinPi = Math.sin(PI * z);
    if (sinPi == 0.0) return NaN;
    // log Γ(z) = log π − log|sin(πz)| − log Γ(1−z)
    return Math.log(PI) - Math.log(abs(sinPi)) - logGammaLanczos(1.0 - z);
  }

  const x0: f64 = 0.99999999999980993;
  const x1: f64 = 676.5203681218851;
  const x2: f64 = -1259.1392167224028;
  const x3: f64 = 771.32342877765313;
  const x4: f64 = -176.61502916214059;
  const x5: f64 = 12.507343278686905;
  const x6: f64 = -0.13857109526572012;
  const x7: f64 = 9.984369654078991e-6;
  const x8: f64 = 1.5056327351493116e-7;

  const g: f64 = 7.0;
  const zz = z - 1.0;
  const x =
    x0 +
    x1 / (zz + 1.0) +
    x2 / (zz + 2.0) +
    x3 / (zz + 3.0) +
    x4 / (zz + 4.0) +
    x5 / (zz + 5.0) +
    x6 / (zz + 6.0) +
    x7 / (zz + 7.0) +
    x8 / (zz + 8.0);
  const t = zz + g + 0.5;
  return LN_SQRT_2PI + (zz + 0.5) * Math.log(t) - t + Math.log(x);
}

/**
 * Lanczos approximation for Γ(z), g=7.
 * Poles at non-positive integers → NaN (invalid).
 */
export function gammaLanczos(z: f64): f64 {
  if (!isFinite(z)) return z;
  if (z <= 0.0 && floor(z) == z) return NaN;

  if (z < 0.5) {
    const sinPi = Math.sin(PI * z);
    if (sinPi == 0.0) return NaN;
    return PI / (sinPi * gammaLanczos(1.0 - z));
  }

  return Math.exp(logGammaLanczos(z));
}

/** Factorial for non-negative integers 0…170; otherwise NaN (invalid). */
export function factorialInt(n: f64): f64 {
  if (!isFinite(n) || n < 0.0 || floor(n) != n || n > 170.0) return NaN;
  let r: f64 = 1.0;
  let i: f64 = 2.0;
  while (i <= n) {
    r *= i;
    i += 1.0;
  }
  return r;
}

/** Complementary error function via continued fraction (Lentz), x ≥ 0. */
function erfcContFrac(x: f64): f64 {
  // erfc(x) = exp(−x²)/√π · 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + …)))),  x > 0.
  // Evaluated with the modified Lentz algorithm (converges for all x > 0;
  // used for x ≥ 2.5 where it needs < 100 terms for full precision).
  const tiny: f64 = 1e-300;
  let f: f64 = x;
  let c: f64 = x;
  let d: f64 = 0.0;
  for (let n = 1; n < 500; n++) {
    const a: f64 = <f64>n * 0.5;
    d = x + a * d;
    if (abs(d) < tiny) d = tiny;
    c = x + a / c;
    if (abs(c) < tiny) c = tiny;
    d = 1.0 / d;
    const delta = c * d;
    f *= delta;
    if (abs(delta - 1.0) < 1e-16) break;
  }
  return Math.exp(-x * x) / (SQRT_PI * f);
}

/**
 * erfc(x) with relative accuracy in the upper tail (needed for p-values):
 * x ≥ 2.5 → continued fraction directly (no 1 − erf cancellation);
 * x < 0 → 2 − erfc(−x).
 */
export function erfcApprox(x: f64): f64 {
  if (isNaN(x)) return x;
  if (x == Infinity) return 0.0;
  if (x == -Infinity) return 2.0;
  if (x < 0.0) return 2.0 - erfcApprox(-x);
  if (x >= 2.5) return erfcContFrac(x);
  return 1.0 - erfApprox(x);
}

/**
 * erf(x) with absolute error target ≤ 1e-15 on the real line (P-16).
 * Small |x|: Taylor series; large |x|: erfc continued fraction.
 */
export function erfApprox(x: f64): f64 {
  if (isNaN(x)) return x;
  if (!isFinite(x)) return x > 0 ? 1.0 : -1.0;
  if (x == 0.0) return 0.0;
  const ax = abs(x);
  let y: f64;
  if (ax < 2.5) {
    const x2 = x * x;
    let term = x;
    let sum = x;
    let n: f64 = 1.0;
    while (n < 80.0) {
      term *= -x2 / n;
      const add = term / (2.0 * n + 1.0);
      const next = sum + add;
      if (next == sum) break;
      sum = next;
      if (abs(add) < 1e-18 * (1.0 + abs(sum))) break;
      n += 1.0;
    }
    y = (2.0 / SQRT_PI) * sum;
  } else {
    const ec = erfcContFrac(ax);
    y = x > 0.0 ? 1.0 - ec : ec - 1.0;
  }
  // Clamp tiny overshoot past ±1
  if (y > 1.0) y = 1.0;
  if (y < -1.0) y = -1.0;
  return y;
}

export function exprGamma(
  values: usize,
  valid: usize,
  n: i32,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    const y = gammaLanczos(f64Load(values, i));
    if (!isFinite(y)) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
    } else {
      f64Store(out, i, y);
      u8Store(outValid, i, 1);
    }
  }
  return OK;
}

export function exprFactorial(
  values: usize,
  valid: usize,
  n: i32,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    const y = factorialInt(f64Load(values, i));
    if (!isFinite(y)) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
    } else {
      f64Store(out, i, y);
      u8Store(outValid, i, 1);
    }
  }
  return OK;
}

export function exprErf(
  values: usize,
  valid: usize,
  n: i32,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    f64Store(out, i, erfApprox(f64Load(values, i)));
    u8Store(outValid, i, 1);
  }
  return OK;
}

/**
 * Inverse erf via Halley iteration after a rational seed (Winitzki-style).
 * Domain (−1, 1); ±1 → ±Inf; outside → NaN. Used for quantile→normal (P-28).
 */
export function erfinvApprox(y: f64): f64 {
  if (isNaN(y)) return y;
  if (abs(y) > 1.0) return NaN; // outside [−1, 1], ±∞ included (scipy.special.erfinv)
  if (y == 1.0) return Infinity;
  if (y == -1.0) return -Infinity;
  if (y == 0.0) return y;

  const a: f64 = 0.147;
  const sgn: f64 = y < 0.0 ? -1.0 : 1.0;
  const ya = abs(y);
  const ln = Math.log(1.0 - ya * ya);
  const term1 = 2.0 / (PI * a) + ln / 2.0;
  const term2 = ln / a;
  let x = sgn * Math.sqrt(Math.sqrt(term1 * term1 - term2) - term1);

  if (ya > 0.5) {
    // Near ±1, erf no longer resolves x (erf(4.57) = 1 − 1e-10): solve erfc(|x|) = 1 − |y| instead, which is
    // exact (Sterbenz) and which erfc resolves to full relative accuracy. Halley: erfc''/erfc' = −2x as for erf.
    const q = 1.0 - ya;
    let xa = abs(x);
    for (let k = 0; k < 12; k++) {
      const err = erfcApprox(xa) - q;
      const d = -(2.0 / SQRT_PI) * Math.exp(-xa * xa);
      if (d == 0.0) break;
      const u = err / d;
      const next = xa - u / (1.0 + xa * u);
      if (next == xa) break;
      xa = next;
    }
    return sgn * xa;
  }
  // Halley refinement: erf(x) − y = 0
  for (let k = 0; k < 8; k++) {
    const err = erfApprox(x) - y;
    const d = (2.0 / SQRT_PI) * Math.exp(-x * x);
    if (d == 0.0) break;
    const u = err / d;
    const corr = u / (1.0 + x * u);
    const next = x - corr;
    if (next == x) break;
    x = next;
  }
  return x;
}

/**
 * Φ⁻¹(p): Wichura (1988) AS 241 PPND16, relative accuracy ≈ 1e-16 on (0, 1).
 * Independent of erf (the former √2·erfinv(2p−1) lost all precision in the tails).
 */
export function invNormCdf(p: f64): f64 {
  if (isNaN(p) || p < 0.0 || p > 1.0) return NaN; // scipy.stats.norm.ppf: outside [0, 1] → NaN
  if (p == 0.0) return -Infinity;
  if (p == 1.0) return Infinity;
  const q = p - 0.5;
  if (abs(q) <= 0.425) {
    const r = 0.180625 - q * q;
    return (
      (q *
        (((((((2509.0809287301226727 * r + 33430.575583588128105) * r + 67265.770927008700853) * r +
          45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r +
          133.14166789178437745) * r + 3.387132872796366608)) /
      (((((((5226.495278852545925 * r + 28729.085735721942674) * r + 39307.89580009271061) * r +
        21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r +
        42.313330701600911252) * r + 1.0)
    );
  }
  let r = q < 0.0 ? p : 1.0 - p;
  r = Math.sqrt(-Math.log(r));
  let val: f64;
  if (r <= 5.0) {
    r -= 1.6;
    val =
      (((((((7.7454501427834140764e-4 * r + 0.0227238449892691845833) * r + 0.24178072517745061177) * r +
        1.27045825245236838258) * r + 3.64784832476320460504) * r + 5.7694972214606914055) * r +
        4.6303378461565452959) * r + 1.42343711074968357734) /
      (((((((1.05075007164441684324e-9 * r + 5.475938084995344946e-4) * r + 0.0151986665636164571966) * r +
        0.14810397642748007459) * r + 0.68976733498510000455) * r + 1.6763848301838038494) * r +
        2.05319162663775882187) * r + 1.0);
  } else {
    r -= 5.0;
    val =
      (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r + 0.0012426609473880784386) * r +
        0.026532189526576123093) * r + 0.29656057182850489123) * r + 1.7848265399172913358) * r +
        5.4637849111641143699) * r + 6.6579046435011037772) /
      (((((((2.04426310338993978564e-15 * r + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r +
        7.868691311456132591e-4) * r + 0.0148753612908506148525) * r + 0.13692988092273580531) * r +
        0.59983220655588793769) * r + 1.0);
  }
  return q < 0.0 ? -val : val;
}

export function specialGamma(x: f64): f64 {
  return gammaLanczos(x);
}
export function specialLogGamma(x: f64): f64 {
  return logGammaLanczos(x);
}
export function specialFactorial(x: f64): f64 {
  return factorialInt(x);
}
export function specialErf(x: f64): f64 {
  return erfApprox(x);
}
export function specialErfinv(x: f64): f64 {
  return erfinvApprox(x);
}
export function specialInvNorm(p: f64): f64 {
  return invNormCdf(p);
}
