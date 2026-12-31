/**
 * Shared statistical kernels.
 * References: scipy.stats / statsmodels (tests/accuracy/predictions/tests and
 * tests/accuracy/predictions/intervals).
 *
 * Part 1 — distribution functions. Regularized incomplete gamma P/Q
 * (series / Lentz continued fraction) and beta I_x(a, b) (Lentz continued
 * fraction with the symmetry switch), from which the normal, Student-t, F and
 * χ² CDFs and survival functions follow. Survival functions are computed
 * directly (never as 1 − CDF), so small p-values keep relative accuracy.
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, argsort, quantileType7 } from "./kernels";
import { ERR_UNDEFINED, heapSortF64 } from "./metrics";
import { logGammaLanczos, erfcApprox, invNormCdf } from "./special";
import { prngSelectStream, prngNextBounded, STREAM_BOOTSTRAP } from "./prng";
import { linearFitSvd, linearScratchCells } from "./linear";

const EPS: f64 = 2.220446049250313e-16;
const FPMIN: f64 = 1e-300;
const SQRT2: f64 = 1.4142135623730951;

// ── Incomplete gamma ────────────────────────────────────────────────────────

function gammaPrefix(a: f64, x: f64): f64 {
  return Math.exp(-x + a * Math.log(x) - logGammaLanczos(a));
}

function gammaSeries(a: f64, x: f64): f64 {
  let ap = a;
  let sum = 1.0 / a;
  let del = sum;
  for (let n = 0; n < 10000; n++) {
    ap += 1.0;
    del *= x / ap;
    sum += del;
    if (abs(del) < abs(sum) * EPS) break;
  }
  return sum * gammaPrefix(a, x);
}

function gammaContFrac(a: f64, x: f64): f64 {
  let b = x + 1.0 - a;
  let c = 1.0 / FPMIN;
  let d = 1.0 / b;
  let h = d;
  for (let i = 1; i < 10000; i++) {
    const an = -f64(i) * (f64(i) - a);
    b += 2.0;
    d = an * d + b;
    if (abs(d) < FPMIN) d = FPMIN;
    c = b + an / c;
    if (abs(c) < FPMIN) c = FPMIN;
    d = 1.0 / d;
    const del = d * c;
    h *= del;
    if (abs(del - 1.0) < EPS) break;
  }
  return gammaPrefix(a, x) * h;
}

/** Regularized lower incomplete gamma P(a, x). */
export function statGammaP(a: f64, x: f64): f64 {
  if (!(a > 0.0) || isNaN(x)) return NaN;
  if (x <= 0.0) return 0.0;
  if (x == Infinity) return 1.0;
  return x < a + 1.0 ? gammaSeries(a, x) : 1.0 - gammaContFrac(a, x);
}

/** Regularized upper incomplete gamma Q(a, x) = 1 − P(a, x). */
export function statGammaQ(a: f64, x: f64): f64 {
  if (!(a > 0.0) || isNaN(x)) return NaN;
  if (x <= 0.0) return 1.0;
  if (x == Infinity) return 0.0;
  return x < a + 1.0 ? 1.0 - gammaSeries(a, x) : gammaContFrac(a, x);
}

// ── Incomplete beta ─────────────────────────────────────────────────────────

function betaContFrac(a: f64, b: f64, x: f64): f64 {
  const qab = a + b;
  const qap = a + 1.0;
  const qam = a - 1.0;
  let c: f64 = 1.0;
  let d = 1.0 - (qab * x) / qap;
  if (abs(d) < FPMIN) d = FPMIN;
  d = 1.0 / d;
  let h = d;
  for (let m = 1; m < 10000; m++) {
    const fm = f64(m);
    const m2 = 2.0 * fm;
    let aa = (fm * (b - fm) * x) / ((qam + m2) * (a + m2));
    d = 1.0 + aa * d;
    if (abs(d) < FPMIN) d = FPMIN;
    c = 1.0 + aa / c;
    if (abs(c) < FPMIN) c = FPMIN;
    d = 1.0 / d;
    h *= d * c;
    aa = (-(a + fm) * (qab + fm) * x) / ((a + m2) * (qap + m2));
    d = 1.0 + aa * d;
    if (abs(d) < FPMIN) d = FPMIN;
    c = 1.0 + aa / c;
    if (abs(c) < FPMIN) c = FPMIN;
    d = 1.0 / d;
    const del = d * c;
    h *= del;
    if (abs(del - 1.0) < EPS) break;
  }
  return h;
}

/** Stirling remainder δ(x) = lnΓ(x) − [(x − ½)ln x − x + ½ln 2π], x ≥ 10 (error < 1e-17). */
function lgammaCor(x: f64): f64 {
  const r = 1.0 / x;
  const r2 = r * r;
  return r * (1.0 / 12.0 - r2 * (1.0 / 360.0 - r2 * (1.0 / 1260.0 - r2 * (1.0 / 1680.0 - r2 * (1.0 / 1188.0 - r2 * (691.0 / 360360.0 - r2 / 156.0))))));
}

/**
 * ln B(a, b) without the cancellation of lnΓ(a + b) − lnΓ(a) − lnΓ(b) for large arguments (R's lbeta):
 * the Stirling parts are combined analytically and only the small remainders δ are subtracted.
 */
export function lbeta(a: f64, b: f64): f64 {
  const p = min(a, b);
  const q = max(a, b);
  if (p >= 10.0) {
    const corr = lgammaCor(p) + lgammaCor(q) - lgammaCor(p + q);
    return -0.5 * Math.log(q) + 0.918938533204672742 + corr + (p - 0.5) * Math.log(p / (p + q)) + q * Math.log1p(-p / (p + q));
  }
  if (q >= 10.0) {
    const corr = lgammaCor(q) - lgammaCor(p + q);
    return logGammaLanczos(p) + corr + p - p * Math.log(p + q) + (q - 0.5) * Math.log1p(-p / (p + q));
  }
  return logGammaLanczos(p) + logGammaLanczos(q) - logGammaLanczos(p + q);
}

/** ln(Γ(a) / Γ(a + b)) for a ≥ 10, without cancellation (TOMS 708 algdiv). */
function algdiv(b: f64, a: f64): f64 {
  return -(a - 0.5) * Math.log1p(b / a) - b * Math.log(a + b) + b + lgammaCor(a) - lgammaCor(a + b);
}

// Made once, at start: the stub runtime never frees, so an array made at each call would end up over the host's buffers.
const bgratC = new StaticArray<f64>(31);
const bgratD = new StaticArray<f64>(31);

/**
 * I_x(a, b) for a ≥ 15, b ≤ 1 by the asymptotic expansion of Didonato & Morris (TOMS 708 BGRAT), in powers
 * of 1/ν (ν = a + (b − 1)/2) through the incomplete gamma Q(b, z), z = −ν ln x. The continued fraction loses
 * up to 1e-9 there (Student t with df = 10⁶–10⁸: the terms cancel when x is within 1e-5 of 1); this keeps
 * ~1e-15. NaN when the expansion does not converge in 30 terms or underflows (the caller falls back).
 */
function bgrat(a: f64, b: f64, x: f64, y: f64): f64 {
  const bm1 = b - 1.0;
  const nu = a + 0.5 * bm1;
  const lnx = y > 0.375 ? Math.log(x) : Math.log1p(-y);
  const z = -nu * lnx;
  if (!(z > 0.0)) return NaN;
  const r = Math.exp(-z + b * Math.log(z) - logGammaLanczos(b));
  const u = Math.exp(-(algdiv(b, a) + b * Math.log(nu))) * r;
  if (!(r > 0.0) || !(u > 0.0)) return NaN;
  const q = statGammaQ(b, z);
  const v = 0.25 / (nu * nu);
  const t2 = 0.25 * lnx * lnx;
  let j = q / r;
  let sum = j;
  let t: f64 = 1.0;
  let cn: f64 = 1.0;
  let n2: f64 = 0.0;
  const c = bgratC;
  const d = bgratD;
  for (let n = 1; n <= 30; n++) {
    const bp2n = b + n2;
    j = (bp2n * (bp2n + 1.0) * j + (z + bp2n + 1.0) * t) * v;
    n2 += 2.0;
    t *= t2;
    cn /= n2 * (n2 + 1.0);
    c[n] = cn;
    let sm: f64 = 0.0;
    if (n != 1) {
      let coef = b - f64(n);
      for (let i = 1; i < n; i++) {
        sm += coef * c[i] * d[n - i];
        coef += b;
      }
    }
    d[n] = bm1 * cn + sm / f64(n);
    const dj = d[n] * j;
    sum += dj;
    if (!(sum > 0.0)) return NaN;
    if (abs(dj) <= EPS * sum) return u * sum;
  }
  return NaN;
}

/** I_x(a, b) given x and y = 1 − x separately (callers that know 1 − x exactly keep its precision). */
export function betaIncXY(a: f64, b: f64, x: f64, y: f64): f64 {
  if (!(a > 0.0) || !(b > 0.0) || isNaN(x) || isNaN(y)) return NaN;
  if (x <= 0.0) return 0.0;
  if (y <= 0.0) return 1.0;
  if (a >= 15.0 && b <= 1.0) {
    const w = bgrat(a, b, x, y);
    if (isFinite(w)) return w;
  }
  // ln x from the exact 1 − x when x is near 1 (and vice versa): a·ln x with a large a magnifies its error.
  const lx = x > 0.5 ? Math.log1p(-y) : Math.log(x);
  const ly = y > 0.5 ? Math.log1p(-x) : Math.log(y);
  const bt = Math.exp(a * lx + b * ly - lbeta(a, b));
  if (x < (a + 1.0) / (a + b + 2.0)) return (bt * betaContFrac(a, b, x)) / a;
  return 1.0 - (bt * betaContFrac(b, a, y)) / b;
}

/** Regularized incomplete beta I_x(a, b). */
export function statBetaInc(a: f64, b: f64, x: f64): f64 {
  if (!(a > 0.0) || !(b > 0.0) || isNaN(x)) return NaN;
  if (x <= 0.0) return 0.0;
  if (x >= 1.0) return 1.0;
  return betaIncXY(a, b, x, 1.0 - x);
}

// ── Normal ──────────────────────────────────────────────────────────────────

export function statNormCdf(z: f64): f64 {
  return 0.5 * erfcApprox(-z / SQRT2);
}

export function statNormSf(z: f64): f64 {
  return 0.5 * erfcApprox(z / SQRT2);
}

// ── Student t ───────────────────────────────────────────────────────────────

/** P(T ≤ −|t|) = ½ I_{df/(df+t²)}(df/2, ½). */
function tLowerTail(t: f64, df: f64): f64 {
  // x = df/(df + t²) and 1 − x = t²/(df + t²), each computed directly: for large df, x is within 1e-6 of 1.
  const t2 = t * t;
  const den = df + t2;
  return 0.5 * betaIncXY(0.5 * df, 0.5, df / den, t2 / den);
}

export function statTCdf(t: f64, df: f64): f64 {
  if (!(df > 0.0) || isNaN(t)) return NaN;
  if (t == Infinity) return 1.0;
  if (t == -Infinity) return 0.0;
  const tail = tLowerTail(t, df);
  return t > 0.0 ? 1.0 - tail : tail;
}

export function statTSf(t: f64, df: f64): f64 {
  if (!(df > 0.0) || isNaN(t)) return NaN;
  return statTCdf(-t, df);
}

function tPdf(t: f64, df: f64): f64 {
  const lc =
    logGammaLanczos(0.5 * (df + 1.0)) - logGammaLanczos(0.5 * df) -
    0.5 * Math.log(df * Math.PI);
  return Math.exp(lc - 0.5 * (df + 1.0) * Math.log1p((t * t) / df));
}

/**
 * Student-t quantile: bracket (doubling) then safeguarded Newton on the lower
 * tail, solved for min(p, 1 − p) and reflected (relative accuracy in both tails).
 */
export function statTPpf(p: f64, df: f64): f64 {
  if (!(df > 0.0) || !(p >= 0.0 && p <= 1.0)) return NaN;
  if (p == 0.0) return -Infinity;
  if (p == 1.0) return Infinity;
  if (p == 0.5) return 0.0;
  const q = p < 0.5 ? p : 1.0 - p; // solve cdf(t) = q with t < 0
  let lo: f64 = -1.0;
  while (statTCdf(lo, df) > q && lo > -1e300) lo *= 2.0;
  let hi: f64 = 0.0;
  let t = invNormCdf(q);
  if (!(t > lo && t < hi)) t = 0.5 * (lo + hi);
  for (let it = 0; it < 400; it++) {
    const f = statTCdf(t, df) - q;
    if (f == 0.0) break;
    if (f > 0.0) hi = t;
    else lo = t;
    const d = tPdf(t, df);
    let next = d > 0.0 ? t - f / d : NaN;
    if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
    if (abs(next - t) <= 4.0 * EPS * abs(next)) {
      t = next;
      break;
    }
    t = next;
  }
  return p < 0.5 ? t : -t;
}

export function statFSf(f: f64, d1: f64, d2: f64): f64 {
  if (!(d1 > 0.0) || !(d2 > 0.0) || isNaN(f)) return NaN;
  if (f <= 0.0) return 1.0;
  if (f == Infinity) return 0.0;
  return statBetaInc(0.5 * d2, 0.5 * d1, d2 / (d2 + d1 * f));
}

export function statChi2Cdf(x: f64, k: f64): f64 {
  if (!(k > 0.0) || isNaN(x)) return NaN;
  return statGammaP(0.5 * k, 0.5 * x);
}

export function statChi2Sf(x: f64, k: f64): f64 {
  if (!(k > 0.0) || isNaN(x)) return NaN;
  return statGammaQ(0.5 * k, 0.5 * x);
}

// ── Part 2 — normality tests and regression diagnostics ────────────────────

function sortedCopy(x: usize, n: i32, out: usize): void {
  for (let i = 0; i < n; i++) f64Store(out, i, f64Load(x, i));
  heapSortF64(out, n);
}

function meanOf(x: usize, n: i32): f64 {
  let s: f64 = 0;
  for (let i = 0; i < n; i++) s += f64Load(x, i);
  return s / f64(n);
}

/** Central moments m2, m3, m4 (biased, divisor n) into out[0..3). */
function centralMoments(x: usize, n: i32, out: usize): void {
  const mu = meanOf(x, n);
  let m2: f64 = 0;
  let m3: f64 = 0;
  let m4: f64 = 0;
  for (let i = 0; i < n; i++) {
    const d = f64Load(x, i) - mu;
    const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  f64Store(out, 0, m2 / f64(n));
  f64Store(out, 1, m3 / f64(n));
  f64Store(out, 2, m4 / f64(n));
}

/** AS R94 / swilk.c poly(cc, 6, x) = c0 + c1 x + c2 x² + c3 x³ + c4 x⁴ + c5 x⁵. */
function swPoly(c0: f64, c1: f64, c2: f64, c3: f64, c4: f64, c5: f64, x: f64): f64 {
  return c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * c5))));
}

/**
 * Shapiro–Wilk W and p-value (Royston 1995, AS R94 — scipy.stats.shapiro).
 * n ≥ 3. scratch: n + n/2 f64. out: [W, p].
 */
export function statShapiroWilk(x: usize, n: i32, scratch: usize, out: usize): i32 {
  if (n < 3) return ERR_SHAPE;
  const xs = scratch;
  sortedCopy(x, n, xs);
  const range = f64Load(xs, n - 1) - f64Load(xs, 0);
  if (!(range > 0.0)) return ERR_UNDEFINED;
  const nn2 = n / 2;
  const a = xs + usize(n) * 8; // a[0..nn2)
  const an = f64(n);
  if (n == 3) {
    f64Store(a, 0, Math.sqrt(0.5));
  } else {
    const an25 = an + 0.25;
    let summ2: f64 = 0;
    // m_i stored temporarily in a[]
    for (let i = 1; i <= nn2; i++) {
      const mi = invNormCdf((f64(i) - 0.375) / an25);
      f64Store(a, i - 1, mi);
      summ2 += mi * mi;
    }
    summ2 *= 2.0;
    const ssumm2 = Math.sqrt(summ2);
    const rsn = 1.0 / Math.sqrt(an);
    const m0 = f64Load(a, 0);
    const a1 = swPoly(0.0, 0.221157, -0.147981, -2.07119, 4.434685, -2.706056, rsn) - m0 / ssumm2;
    let i1: i32;
    let fac: f64;
    if (n > 5) {
      i1 = 3;
      const m1 = f64Load(a, 1);
      const a2 = -m1 / ssumm2 + swPoly(0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633, rsn);
      fac = Math.sqrt(
        (summ2 - 2.0 * m0 * m0 - 2.0 * m1 * m1) / (1.0 - 2.0 * a1 * a1 - 2.0 * a2 * a2),
      );
      f64Store(a, 1, a2);
    } else {
      i1 = 2;
      fac = Math.sqrt((summ2 - 2.0 * m0 * m0) / (1.0 - 2.0 * a1 * a1));
    }
    f64Store(a, 0, a1);
    for (let i = i1; i <= nn2; i++) f64Store(a, i - 1, -f64Load(a, i - 1) / fac);
  }
  // W = (Σ a'_i x_(i))² / (Σ a'² · Σ (x − x̄)²) with a' antisymmetric.
  const mu = meanOf(xs, n);
  let sax: f64 = 0;
  let ssa: f64 = 0;
  let ssx: f64 = 0;
  for (let i = 0; i < n; i++) {
    let ai: f64 = 0;
    if (i < nn2) ai = -f64Load(a, i);
    else if (i >= n - nn2) ai = f64Load(a, n - 1 - i);
    const xc = f64Load(xs, i) - mu;
    sax += ai * xc;
    ssa += ai * ai;
    ssx += xc * xc;
  }
  let w = (sax * sax) / (ssa * ssx);
  if (w > 1.0) w = 1.0;
  const w1 = 1.0 - w;
  let pw: f64;
  if (n == 3) {
    pw = 1.90985931710274 * (Math.asin(Math.sqrt(w)) - 1.0471975511966);
    if (pw < 0.0) pw = 0.0;
  } else {
    let y = Math.log(w1);
    const lxx = Math.log(an);
    let mm: f64;
    let s: f64;
    pw = NaN;
    if (n <= 11) {
      const gamma = -2.273 + 0.459 * an;
      if (y >= gamma) {
        pw = 1e-99;
      } else {
        y = -Math.log(gamma - y);
        mm = 0.544 + an * (-0.39978 + an * (0.025054 + an * -6.714e-4));
        s = Math.exp(1.3822 + an * (-0.77857 + an * (0.062767 + an * -0.0020322)));
        pw = statNormSf((y - mm) / s);
      }
    } else {
      mm = -1.5861 + lxx * (-0.31082 + lxx * (-0.083751 + lxx * 0.0038915));
      s = Math.exp(-0.4803 + lxx * (-0.082676 + lxx * 0.0030302));
      pw = statNormSf((y - mm) / s);
    }
  }
  f64Store(out, 0, w);
  f64Store(out, 1, pw);
  return OK;
}

/** Jarque–Bera (scipy.stats.jarque_bera). n ≥ 2. out: [JB, p, skew, kurtosis]. */
export function statJarqueBera(x: usize, n: i32, scratch: usize, out: usize): i32 {
  if (n < 2) return ERR_SHAPE;
  centralMoments(x, n, scratch);
  const m2 = f64Load(scratch, 0);
  if (!(m2 > 0.0)) return ERR_UNDEFINED;
  const sk = f64Load(scratch, 1) / Math.pow(m2, 1.5);
  const ku = f64Load(scratch, 2) / (m2 * m2);
  const jb = (f64(n) / 6.0) * (sk * sk + 0.25 * (ku - 3.0) * (ku - 3.0));
  f64Store(out, 0, jb);
  f64Store(out, 1, statChi2Sf(jb, 2.0));
  f64Store(out, 2, sk);
  f64Store(out, 3, ku);
  return OK;
}

/** Durbin–Watson Σ(e_t − e_{t−1})² / Σ e_t² (residuals in time order). */
export function statDurbinWatson(e: usize, n: i32, out: usize): i32 {
  if (n < 2) return ERR_SHAPE;
  let num: f64 = 0;
  let den: f64 = 0;
  for (let i = 0; i < n; i++) {
    const v = f64Load(e, i);
    den += v * v;
    if (i > 0) {
      const d = v - f64Load(e, i - 1);
      num += d * d;
    }
  }
  if (!(den > 0.0)) return ERR_UNDEFINED;
  f64Store(out, 0, num / den);
  return OK;
}

/**
 * R² of the OLS fit y ~ 1 + X (m×k) via linearFitSvd. Returns NaN when y is
 * constant. scratch: m + k + 2 + linearScratchCells(m, k) f64.
 */
function olsR2(X: usize, y: usize, m: i32, k: i32, scratch: usize): f64 {
  const pred = scratch;
  const coef = pred + usize(m) * 8;
  const icpt = coef + usize(k) * 8;
  const rank = icpt + 8;
  const work = rank + 8;
  const rc = linearFitSvd(X, y, m, k, 0, 1, 0.0, EPS, work, coef, icpt, rank);
  if (rc != OK) return NaN;
  const b0 = f64Load(icpt, 0);
  const my = meanOf(y, m);
  let ssr: f64 = 0;
  let sst: f64 = 0;
  for (let i = 0; i < m; i++) {
    let p = b0;
    for (let j = 0; j < k; j++) p += f64Load(X, i * k + j) * f64Load(coef, j);
    const yi = f64Load(y, i);
    ssr += (yi - p) * (yi - p);
    sst += (yi - my) * (yi - my);
  }
  if (!(sst > 0.0)) return NaN;
  return 1.0 - ssr / sst;
}

/** Scratch f64 cells needed by statBreuschPagan / statVif for an m×k design. */
export function statRegressionScratchCells(m: i32, k: i32): i32 {
  return 2 * m + m * k + k + 4 + linearScratchCells(m, k);
}

/**
 * Breusch–Pagan, Koenker's studentized form (statsmodels het_breuschpagan,
 * robust=True): LM = m · R² of e² ~ 1 + X, df = k. X excludes the constant.
 * scratch: statRegressionScratchCells(m, k). out: [LM, p].
 */
export function statBreuschPagan(e: usize, X: usize, m: i32, k: i32, scratch: usize, out: usize): i32 {
  if (m <= k + 1 || k < 1) return ERR_SHAPE;
  const y = scratch;
  for (let i = 0; i < m; i++) {
    const v = f64Load(e, i);
    f64Store(y, i, v * v);
  }
  const r2 = olsR2(X, y, m, k, y + usize(m) * 8);
  if (isNaN(r2)) return ERR_UNDEFINED;
  const lm = f64(m) * r2;
  f64Store(out, 0, lm);
  f64Store(out, 1, statChi2Sf(lm, f64(k)));
  return OK;
}

// ── Part 3 — correlation tests ─────────────────────────────────────────────

/** Average ranks (1-based, ties → mean rank). idx: n i32 scratch. */
export function statRankAverage(x: usize, n: i32, idx: usize, out: usize): i32 {
  if (n < 0) return ERR_SHAPE;
  const rc = argsort(x, n, idx);
  if (rc != OK) return rc;
  let i = 0;
  while (i < n) {
    let j = i;
    const v = f64Load(x, i32Load(idx, i));
    while (j + 1 < n && f64Load(x, i32Load(idx, j + 1)) == v) j++;
    const r = 0.5 * f64(i + j) + 1.0;
    for (let t = i; t <= j; t++) f64Store(out, i32Load(idx, t), r);
    i = j + 1;
  }
  return OK;
}

function pearsonR(x: usize, y: usize, n: i32): f64 {
  // Corrected two-pass sums (Chan, Golub & LeVeque): the sums of the deviations from the rounded means remove
  // the means' rounding error, so a nearly constant column (1 and 1 + 1e-13) keeps its tiny spread exact.
  const mx = meanOf(x, n);
  const my = meanOf(y, n);
  let sx: f64 = 0;
  let sy: f64 = 0;
  let sxy: f64 = 0;
  let sxx: f64 = 0;
  let syy: f64 = 0;
  for (let i = 0; i < n; i++) {
    const dx = f64Load(x, i) - mx;
    const dy = f64Load(y, i) - my;
    sx += dx;
    sy += dy;
    sxy += dx * dy;
    sxx += dx * dx;
    syy += dy * dy;
  }
  const fn = f64(n);
  sxy -= (sx * sy) / fn;
  sxx -= (sx * sx) / fn;
  syy -= (sy * sy) / fn;
  if (!(sxx > 0.0) || !(syy > 0.0)) return NaN;
  let r = sxy / Math.sqrt(sxx * syy);
  if (r > 1.0) r = 1.0;
  if (r < -1.0) r = -1.0;
  return r;
}

/** Two-sided p-value of a correlation r on n pairs: t = r√((n−2)/(1−r²)), df = n − 2. */
function corrPValue(r: f64, n: i32): f64 {
  if (abs(r) >= 1.0) return 0.0;
  const df = f64(n - 2);
  const t = r * Math.sqrt(df / ((1.0 - r) * (1.0 + r)));
  return 2.0 * statTSf(abs(t), df);
}

/**
 * Pearson r and two-sided p (scipy.stats.pearsonr). Also point-biserial
 * (scipy.stats.pointbiserialr) when one variable is 0/1. n ≥ 3. out: [r, p].
 */
export function statPearsonTest(x: usize, y: usize, n: i32, out: usize): i32 {
  if (n < 2) return ERR_SHAPE;
  if (n == 2) {
    // scipy.stats.pearsonr: two points lie on a line, r = sign(Δx)·sign(Δy) (undefined if either is constant), p = 1.
    const dx = f64Load(x, 1) - f64Load(x, 0);
    const dy = f64Load(y, 1) - f64Load(y, 0);
    if (!(dx != 0) || !(dy != 0)) return ERR_UNDEFINED;
    f64Store(out, 0, (dx > 0) == (dy > 0) ? 1.0 : -1.0);
    f64Store(out, 1, 1.0);
    return OK;
  }
  const r = pearsonR(x, y, n);
  if (isNaN(r)) return ERR_UNDEFINED;
  f64Store(out, 0, r);
  f64Store(out, 1, corrPValue(r, n));
  return OK;
}

/**
 * Spearman ρ (Pearson on average ranks) and two-sided p (scipy.stats.spearmanr,
 * t approximation). scratch: 2n f64 + n i32. out: [ρ, p].
 */
export function statSpearmanTest(x: usize, y: usize, n: i32, scratch: usize, out: usize): i32 {
  if (n < 2) return ERR_SHAPE;
  const rx = scratch;
  const ry = rx + usize(n) * 8;
  const idx = ry + usize(n) * 8;
  statRankAverage(x, n, idx, rx);
  statRankAverage(y, n, idx, ry);
  const rc = statPearsonTest(rx, ry, n, out);
  // scipy.stats.spearmanr: with two rows ρ = ±1 and the t approximation has no degrees of freedom (p undefined).
  if (rc == OK && n == 2) f64Store(out, 1, NaN);
  return rc;
}

@inline
function lexLessEq(a: i32, b: i32, x: usize, y: usize): bool {
  const xa = f64Load(x, a);
  const xb = f64Load(x, b);
  if (xa < xb) return true;
  if (xa > xb) return false;
  return f64Load(y, a) <= f64Load(y, b);
}

/**
 * Bottom-up merge sort of the index array `idx` (n) using `tmp` (n).
 * byY = false: lexicographic (x, y); byY = true: y only, returning the number
 * of inversions (pairs i < j with y_i > y_j strictly) — Knight's swap count.
 */
function mergeSortIdx(idx: usize, tmp: usize, n: i32, x: usize, y: usize, byY: bool): f64 {
  let swaps: f64 = 0;
  let src = idx;
  let dst = tmp;
  for (let width = 1; width < n; width *= 2) {
    for (let lo = 0; lo < n; lo += 2 * width) {
      const mid = lo + width < n ? lo + width : n;
      const hi = lo + 2 * width < n ? lo + 2 * width : n;
      let i = lo;
      let j = mid;
      let k = lo;
      while (i < mid && j < hi) {
        const a = i32Load(src, i);
        const b = i32Load(src, j);
        const takeLeft = byY ? f64Load(y, a) <= f64Load(y, b) : lexLessEq(a, b, x, y);
        if (takeLeft) {
          i32Store(dst, k++, a);
          i++;
        } else {
          i32Store(dst, k++, b);
          j++;
          swaps += f64(mid - i);
        }
      }
      while (i < mid) i32Store(dst, k++, i32Load(src, i++));
      while (j < hi) i32Store(dst, k++, i32Load(src, j++));
    }
    const t = src;
    src = dst;
    dst = t;
  }
  if (src != idx) for (let i = 0; i < n; i++) i32Store(idx, i, i32Load(src, i));
  return swaps;
}

/**
 * Kendall τ-b (Knight 1966, O(n log n)) with the asymptotic two-sided p-value
 * and tie-corrected variance (scipy.stats.kendalltau, method="asymptotic").
 * scratch: 2n i32. out: [τ_b, p, z].
 */
export function statKendallTauB(x: usize, y: usize, n: i32, scratch: usize, out: usize): i32 {
  if (n < 3) return ERR_SHAPE;
  const idx = scratch;
  const tmp = idx + usize(n) * 4;
  for (let i = 0; i < n; i++) i32Store(idx, i, i);
  mergeSortIdx(idx, tmp, n, x, y, false);
  // Ties in x (and joint ties) along the (x, y)-sorted order.
  let xtie: f64 = 0;
  let x0: f64 = 0;
  let x1: f64 = 0;
  let ntie: f64 = 0;
  let i = 0;
  while (i < n) {
    let j = i;
    const xv = f64Load(x, i32Load(idx, i));
    while (j + 1 < n && f64Load(x, i32Load(idx, j + 1)) == xv) j++;
    const t = f64(j - i + 1);
    xtie += (t * (t - 1.0)) / 2.0;
    x0 += t * (t - 1.0) * (t - 2.0);
    x1 += t * (t - 1.0) * (2.0 * t + 5.0);
    // joint ties inside this x block (y sorted ascending within it)
    let a = i;
    while (a <= j) {
      let b = a;
      const yv = f64Load(y, i32Load(idx, a));
      while (b + 1 <= j && f64Load(y, i32Load(idx, b + 1)) == yv) b++;
      const u = f64(b - a + 1);
      ntie += (u * (u - 1.0)) / 2.0;
      a = b + 1;
    }
    i = j + 1;
  }
  const dis = mergeSortIdx(idx, tmp, n, x, y, true);
  let ytie: f64 = 0;
  let y0: f64 = 0;
  let y1: f64 = 0;
  i = 0;
  while (i < n) {
    let j = i;
    const yv = f64Load(y, i32Load(idx, i));
    while (j + 1 < n && f64Load(y, i32Load(idx, j + 1)) == yv) j++;
    const t = f64(j - i + 1);
    ytie += (t * (t - 1.0)) / 2.0;
    y0 += t * (t - 1.0) * (t - 2.0);
    y1 += t * (t - 1.0) * (2.0 * t + 5.0);
    i = j + 1;
  }
  const nn = f64(n);
  const tot = (nn * (nn - 1.0)) / 2.0;
  if (xtie == tot || ytie == tot) return ERR_UNDEFINED;
  const cmd = tot - xtie - ytie + ntie - 2.0 * dis;
  const tau = cmd / Math.sqrt(tot - xtie) / Math.sqrt(tot - ytie);
  const mm = nn * (nn - 1.0);
  const v =
    (mm * (2.0 * nn + 5.0) - x1 - y1) / 18.0 +
    (2.0 * xtie * ytie) / mm +
    (x0 * y0) / (9.0 * mm * (nn - 2.0));
  const z = cmd / Math.sqrt(v);
  f64Store(out, 0, tau < -1.0 ? -1.0 : tau > 1.0 ? 1.0 : tau);
  f64Store(out, 1, 2.0 * statNormSf(abs(z)));
  f64Store(out, 2, z);
  return OK;
}

// ── Part 4 — bootstrap and Wilson interval ─────────────────

/**
 * B bootstrap resamples of n indices (with replacement) from the dedicated
 * `bootstrap` PRNG stream. Host must have seeded the PRNG. out: B·n i32.
 * cont = 0 starts the stream; cont = 1 continues from the current PRNG state
 * (batched generation: the host restores the state saved after the previous
 * batch, so batches concatenate to one sequence).
 */
export function statBootstrapIndices(n: i32, B: i32, cont: i32, out: usize): i32 {
  if (n < 1 || B < 1) return ERR_SHAPE;
  if (cont == 0 && prngSelectStream(STREAM_BOOTSTRAP) != 0) return ERR_DOMAIN;
  for (let b = 0; b < B; b++) {
    for (let i = 0; i < n; i++) i32Store(out, b * n + i, i32(prngNextBounded(u64(n))));
  }
  return OK;
}

/** Type-7 quantile of an unsorted array via a sorted copy in scratch (B + 1). */
function quantileOf(B: i32, q: f64, scratch: usize): f64 {
  const tail = scratch + usize(B) * 8;
  quantileType7(scratch, B, q, tail);
  return f64Load(tail, 0);
}

/**
 * Percentile interval (scipy.stats.bootstrap method="percentile"): type-7
 * quantiles of θ* at (1 − cl)/2 and (1 + cl)/2. scratch: B + 1. out: [lo, hi].
 */
export function statBootstrapPercentile(theta: usize, B: i32, cl: f64, scratch: usize, out: usize): i32 {
  if (B < 2) return ERR_SHAPE;
  if (!(cl > 0.0 && cl < 1.0)) return ERR_DOMAIN;
  sortedCopy(theta, B, scratch);
  const a = 0.5 * (1.0 - cl);
  f64Store(out, 0, quantileOf(B, a, scratch));
  f64Store(out, 1, quantileOf(B, 1.0 - a, scratch));
  return OK;
}

/**
 * BCa interval (scipy.stats.bootstrap method="BCa", one sample).
 * θ*: B bootstrap statistics; θ̂: statistic on the data; jack: n leave-one-out
 * statistics. z0 = Φ⁻¹(((#θ* < θ̂) + (#θ* ≤ θ̂)) / 2B); â from the jackknife.
 * scratch: B + 1. out: [lo, hi, z0, â, α1, α2].
 */
export function statBootstrapBca(
  theta: usize,
  B: i32,
  thetaHat: f64,
  jack: usize,
  n: i32,
  cl: f64,
  scratch: usize,
  out: usize,
): i32 {
  if (B < 2 || n < 2) return ERR_SHAPE;
  if (!(cl > 0.0 && cl < 1.0)) return ERR_DOMAIN;
  let lt: f64 = 0;
  let le: f64 = 0;
  for (let b = 0; b < B; b++) {
    const v = f64Load(theta, b);
    if (v < thetaHat) lt += 1.0;
    if (v <= thetaHat) le += 1.0;
  }
  const z0 = invNormCdf((lt + le) / (2.0 * f64(B)));
  if (!isFinite(z0)) return ERR_UNDEFINED;
  // All leave-one-out statistics equal (a median with many ties, say): the acceleration is 0/0, and the
  // jackknife mean's rounding would otherwise turn it into noise of either sign (as scipy) — take â = 0.
  let jmin = f64Load(jack, 0);
  let jmax = jmin;
  for (let i = 1; i < n; i++) {
    const v = f64Load(jack, i);
    if (v < jmin) jmin = v;
    if (v > jmax) jmax = v;
  }
  let a: f64 = 0;
  if (jmax > jmin) {
    const jm = meanOf(jack, n);
    let num: f64 = 0;
    let den: f64 = 0;
    const nn = f64(n);
    for (let i = 0; i < n; i++) {
      const u = (nn - 1.0) * (jm - f64Load(jack, i));
      num += u * u * u;
      den += u * u;
    }
    num /= nn * nn * nn;
    den /= nn * nn;
    if (!(den > 0.0)) return ERR_UNDEFINED;
    a = num / (6.0 * Math.pow(den, 1.5));
  } else if (!isFinite(jmin)) return ERR_UNDEFINED;
  const za = invNormCdf(0.5 * (1.0 - cl));
  const n1 = z0 + za;
  const n2 = z0 - za;
  const al1 = statNormCdf(z0 + n1 / (1.0 - a * n1));
  const al2 = statNormCdf(z0 + n2 / (1.0 - a * n2));
  sortedCopy(theta, B, scratch);
  f64Store(out, 0, quantileOf(B, al1, scratch));
  f64Store(out, 1, quantileOf(B, al2, scratch));
  f64Store(out, 2, z0);
  f64Store(out, 3, a);
  f64Store(out, 4, al1);
  f64Store(out, 5, al2);
  return OK;
}

/**
 * Wilson score interval for k successes in n trials at confidence cl
 * (statsmodels proportion_confint(method="wilson")). out: [lo, hi].
 */
export function statWilsonInterval(k: f64, n: f64, cl: f64, out: usize): i32 {
  if (!(n > 0.0) || !(k >= 0.0) || k > n) return ERR_DOMAIN;
  if (!(cl > 0.0 && cl < 1.0)) return ERR_DOMAIN;
  const q = k / n;
  const crit = -invNormCdf(0.5 * (1.0 - cl));
  const c2 = crit * crit;
  const denom = 1.0 + c2 / n;
  const center = (q + c2 / (2.0 * n)) / denom;
  const dist = (crit * Math.sqrt((q * (1.0 - q)) / n + c2 / (4.0 * n * n))) / denom;
  f64Store(out, 0, center - dist);
  f64Store(out, 1, center + dist);
  return OK;
}
