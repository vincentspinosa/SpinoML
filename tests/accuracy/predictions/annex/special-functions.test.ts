/** Special functions (erf, erfinv, Φ⁻¹, Student t, χ²) against SciPy (Proving scientific accuracy §3.1). */
import type { EngineExports } from "../../../../src/engine/types";
import { tCdf, tSf, tPpf, chi2Cdf, chi2Sf } from "../../../../src/engine/stats-api";
import { annexSuite, grid, type AnnexCase } from "../../annex.shared";

const url = import.meta.url;
const vec = (name: string, f: string, x: number[], g: (ex: EngineExports, v: number) => number, out?: string, tol?: number): AnnexCase => ({
  name,
  input: { f, x, out },
  spino: (ex) => x.map((v) => (out === "over_x" ? g(ex, v) / v : g(ex, v))).map((v) => (Number.isNaN(v) ? null : v)),
  ...(tol ? { tol } : {}),
});
const erf = (ex: EngineExports, v: number) => ex.specialErf(v);
const erfinv = (ex: EngineExports, v: number) => ex.specialErfinv(v);
const ppf = (ex: EngineExports, v: number) => ex.specialInvNorm(v);
const nl = (v: number) => (v > 0 ? -Math.log10(v) : null);
const tCase = (name: string, t: number[], df: number[], p: number[]): AnnexCase => ({
  name,
  input: { f: "t_cdf", x: t, df, p },
  spino: (ex) => t.flatMap((v, i) => [tCdf(ex, v, df[i]!), nl(tSf(ex, v, df[i]!)), tPpf(ex, p[i]!, df[i]!)]),
});
const cCase = (name: string, x: number[], k: number[]): AnnexCase => ({
  name,
  input: { f: "chi2_cdf", x, k },
  spino: (ex) => x.flatMap((v, i) => [chi2Cdf(ex, v, k[i]!), nl(chi2Sf(ex, v, k[i]!))]),
});
const DF = [1, 2, 3, 4.5, 5, 10, 30, 100, 1000, 1e6];

annexSuite({
  url,
  component: "special-functions",
  script: "annex/special_functions.py",
  items: {
    erf: {
      cases: () => [
        vec("tiny |x| (erf(x)/x)", "erf", grid(1e-300, 1e-8, 21).concat([5e-324, 1e-200, 1e-100]), erf, "over_x"),
        vec("small |x| (erf(x)/x)", "erf", grid(1e-8, 0.05, 41), erf, "over_x"),
        vec("[−1, −0.01]", "erf", grid(-1, -0.01, 41), erf),
        vec("[0.01, 1]", "erf", grid(0.01, 1, 41), erf),
        vec("[1, 2.4]", "erf", grid(1, 2.4, 41), erf),
        vec("around the series / continued-fraction switch 2.5", "erf", grid(2.45, 2.55, 41), erf),
        vec("[2.5, 4]", "erf", grid(2.5, 4, 41), erf),
        vec("[4, 6]", "erf", grid(4, 6, 21), erf),
        vec("[−6, −2.5]", "erf", grid(-6, -2.5, 41), erf),
        vec("large |x| (erf → ±1)", "erf", [6.5, 10, 27, 1e10, -27, -1e300], erf),
      ],
      edge: () => [vec("0, ±∞, NaN, −0", "erf", [0, -0, Infinity, -Infinity, NaN], erf)],
      fuzz: { seed: 9001, count: 200, make: (r) => { const x = (r() - 0.5) * 12 * r(); return vec("", "erf", [x], erf); } },
    },
    erfinv: {
      cases: () => [
        vec("[−0.99, 0.99]", "erfinv", grid(-0.99, 0.99, 61), erfinv),
        vec("small |y|", "erfinv", grid(1e-12, 1e-3, 31), erfinv),
        vec("near 1", "erfinv", grid(0.99, 0.999999, 31), erfinv),
        vec("very near 1", "erfinv", [1 - 1e-8, 1 - 1e-10, 1 - 1e-12, 1 - 1e-14, 1 - 2 ** -52], erfinv, undefined, 1e-9),
        vec("near −1", "erfinv", grid(-0.999999, -0.99, 31), erfinv),
        vec("[0.5, 0.9]", "erfinv", grid(0.5, 0.9, 31), erfinv),
        vec("[−0.9, −0.5]", "erfinv", grid(-0.9, -0.5, 31), erfinv),
        vec("[0.1, 0.5]", "erfinv", grid(0.1, 0.5, 31), erfinv),
        vec("[0.9, 0.99]", "erfinv", grid(0.9, 0.99, 31), erfinv),
        vec("[−0.1, 0.1]", "erfinv", grid(-0.1, 0.1, 31), erfinv),
      ],
      edge: () => [vec("0, ±1, outside (−1, 1), NaN", "erfinv", [0, 1, -1, 1.5, -2, Infinity, NaN], erfinv)],
      fuzz: { seed: 9002, count: 200, make: (r) => vec("", "erfinv", [(r() * 2 - 1) * (1 - 1e-9)], erfinv) },
    },
    norm_ppf: {
      cases: () => [
        vec("central (0.075, 0.925)", "norm_ppf", grid(0.075, 0.925, 61), ppf),
        vec("lower (1e-10, 0.075)", "norm_ppf", grid(1e-10, 0.075, 41), ppf),
        vec("upper (0.925, 1 − 1e-10)", "norm_ppf", grid(0.925, 1 - 1e-10, 41), ppf),
        vec("deep lower tail", "norm_ppf", [1e-300, 1e-200, 1e-100, 1e-50, 1e-20, 1e-15, 5e-324], ppf),
        vec("deep upper tail", "norm_ppf", [1 - 1e-10, 1 - 1e-12, 1 - 1e-14, 1 - 2 ** -53], ppf, undefined, 1e-9),
        vec("the conventional levels", "norm_ppf", [0.5, 0.75, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9995], ppf),
        vec("plotting positions (Hazen, n = 50)", "norm_ppf", Array.from({ length: 50 }, (_, i) => (i + 0.5) / 50), ppf),
        vec("plotting positions (Blom, n = 37)", "norm_ppf", Array.from({ length: 37 }, (_, i) => (i + 1 - 0.375) / 37.25), ppf),
        vec("quartiles and deciles", "norm_ppf", [0.1, 0.2, 0.25, 0.3, 0.4, 0.6, 0.7, 0.75], ppf),
        vec("near 0.5", "norm_ppf", grid(0.4999, 0.5001, 21), ppf),
      ],
      edge: () => [vec("0, 1, outside [0, 1], NaN", "norm_ppf", [0, 1, -0.5, 1.5, NaN], ppf)],
      fuzz: { seed: 9003, count: 200, make: (r) => vec("", "norm_ppf", [r() ** (1 + 20 * r())], ppf) },
    },
    t_cdf: {
      cases: () => [
        ...DF.map((df) => tCase(`df ${df}`, grid(-8, 8, 33), Array(33).fill(df), grid(0.001, 0.999, 33))),
        tCase("far tails", [-40, -20, 20, 40, 60, 100], [5, 10, 3, 30, 100, 2], [1e-6, 1e-9, 0.5, 0.999999, 1 - 1e-9, 0.9]),
      ],
      edge: () => [tCase("t = 0 and conventional quantiles", [0, 0, 0, 0], [1, 2, 30, 1e6], [0.975, 0.995, 0.5, 0.95])],
      fuzz: { seed: 9004, count: 200, make: (r) => { const df = [1, 2, 3, 7, 15, 60, 500][Math.floor(r() * 7)]! * (r() < 0.2 ? 1.5 : 1); return tCase("", [(r() - 0.5) * 20], [df], [0.0005 + 0.999 * r()]); } },
    },
    chi2_cdf: {
      cases: () => [1, 2, 3, 4, 5, 7.5, 10, 30, 100, 1000].map((k) => cCase(`k ${k}`, grid(0.01, k + 8 * Math.sqrt(2 * k), 33), Array(33).fill(k))),
      edge: () => [cCase("x = 0 and far upper tail", [0, 0, 200, 500, 1e-12], [1, 3, 2, 50, 1])],
      fuzz: { seed: 9005, count: 200, make: (r) => { const k = 1 + Math.floor(r() * 60) + (r() < 0.2 ? 0.5 : 0); return cCase("", [r() * 3 * k], [k]); } },
    },
  },
});
