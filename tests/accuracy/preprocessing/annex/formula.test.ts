/** The 45 formula functions, through SpinoML's expression engine, against NumPy / SciPy / pandas (Proving scientific accuracy §3.5.6). */
import { parseExpression } from "../../../../src/preprocessing/expression/parse";
import { evaluateExpression } from "../../../../src/preprocessing/expression/evaluate";
import { EXPRESSION_ALLOWLIST } from "../../../../src/preprocessing/expression/parse";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { loadCorpus } from "../../corpus";
import { normals } from "../../predictions/metrics/supervised.shared";

const N = 40;
const SOURCES: Array<[string, string]> = [["reg_small", "x1"], ["reg_medium", "x2"], ["diabetes", "bmi"], ["wine", "alcohol"], ["iris", "sepal_length_cm"], ["edge_missing", "a"], ["edge_magnitudes", "mixed"], ["edge_nonpositive", "with_zero"], ["edge_nonpositive", "with_negative"], ["edge_ties", "score"], ["edge_magnitudes", "tiny"], ["edge_missing", "b"]];
const col = (i: number): Array<number | null> => { const [c, n] = SOURCES[i % SOURCES.length]!; const v = loadCorpus(c).numeric(n); return Array.from({ length: N }, (_, r) => v[r % v.length]!); };
const pow2 = (v: Array<number | null>) => 2 ** Math.ceil(Math.log2(Math.max(1e-300, ...v.filter((x): x is number => x !== null && Number.isFinite(x)).map(Math.abs))));

function fcase(name: string, formula: string, py: string, cols: Array<Array<number | null>>): AnnexCase {
  return {
    name,
    input: { py, cols },
    spino: (ex) => {
      const p = parseExpression(formula);
      const byName: Record<string, Array<number | null>> = { a: cols[0]!, b: cols[1] ?? [], c: cols[2] ?? [] };
      const r = evaluateExpression(ex, p, p.columnRefs.map((ref) => { const v = byName[ref]!; return { values: v.map((x) => x ?? 0), valid: v.map((x) => x !== null) }; }));
      // The expression operation turns a result that is not a finite number into missing (its documented rule).
      return r.values.map((v, i) => (r.valid[i] && Number.isFinite(v) ? v : null));
    },
  };
}

type Spec = (a: Array<number | null>, k: number) => [string, string];
const U = (fn: string, np: string, scaled = false): Spec => (a) => { const s = scaled ? pow2(a) : 1; return scaled ? [`${fn}([a] / ${s})`, `${np}(a / ${s})`] : [`${fn}([a])`, `${np}(a)`]; };
const SPECS: Record<string, Spec> = {
  abs: U("abs", "np.abs"), sqrt: U("sqrt", "np.sqrt"), cbrt: U("cbrt", "np.cbrt"), exp: U("exp", "np.exp"), log: U("log", "np.log"), log10: U("log10", "np.log10"), log1p: U("log1p", "np.log1p"), log2: U("log2", "np.log2"),
  sin: U("sin", "np.sin"), cos: U("cos", "np.cos"), tan: U("tan", "np.tan"), asin: U("asin", "np.arcsin", true), acos: U("acos", "np.arccos", true), atan: U("atan", "np.arctan"),
  sinh: U("sinh", "np.sinh"), cosh: U("cosh", "np.cosh"), tanh: U("tanh", "np.tanh"), asinh: U("asinh", "np.arcsinh"), acosh: () => ["acosh(abs([a]) + 1)", "np.arccosh(np.abs(a) + 1)"], atanh: U("atanh", "np.arctanh", true),
  gamma: U("gamma", "special.gamma"), factorial: () => ["factorial(floor(abs([a])))", "fact(np.floor(np.abs(a)))"], erf: U("erf", "special.erf"),
  ceil: U("ceil", "np.ceil"), floor: U("floor", "np.floor"), trunc: U("trunc", "np.trunc"), sign: U("sign", "np.sign"),
  round: (_a, k) => [`round([a], ${k % 4})`, `rnd(a, ${k % 4})`],
  clip: (_a, k) => [`clip([a], ${-k}, ${k / 2 + 1})`, `np.clip(a, ${-k}, ${k / 2 + 1})`],
  mod: (_a, k) => (k % 2 ? ["mod([a], [b])", "mod(a, b)"] : [`[a] % ${k + 2}`, `mod(a, np.full(len(a), ${k + 2.0}))`]),
  atan2: () => ["atan2([a], [b])", "np.arctan2(a, b)"], hypot: () => ["hypot([a], [b])", "np.hypot(a, b)"],
  max: (_a, k) => (k % 2 ? ["max([a], [b])", "np.maximum(a, b)"] : ["max([a])", "bcast(np.nanmax(a), a)"]),
  min: (_a, k) => (k % 2 ? ["min([a], [b])", "np.minimum(a, b)"] : ["min([a])", "bcast(np.nanmin(a), a)"]),
  mean: () => ["mean([a])", "bcast(np.nanmean(a), a)"], sum: () => ["sum([a])", "bcast(np.nansum(a), a)"], rank: () => ["rank([a])", "rank(a)"],
  rowsum: () => ["rowsum([a], [b], [c])", "rows(a, b, c).sum(axis=1, min_count=1)"], rowmean: () => ["rowmean([a], [b], [c])", "rows(a, b, c).mean(axis=1)"], rowstd: () => ["rowstd([a], [b], [c])", "rows(a, b, c).std(axis=1)"],
  rowmin: () => ["rowmin([a], [b], [c])", "rows(a, b, c).min(axis=1)"], rowmax: () => ["rowmax([a], [b], [c])", "rows(a, b, c).max(axis=1)"], rowcount: () => ["rowcount([a], [b], [c])", "rows(a, b, c).count(axis=1)"],
  if: () => ["if([a] > 0, [b], -[c])", "where((a > 0).astype(float) + 0 * a, b, -c)"], ismissing: () => ["ismissing([a]) + 2 * ismissing([b])", "np.isnan(a).astype(float) + 2 * np.isnan(b).astype(float)"],
};

const missingFns = [...EXPRESSION_ALLOWLIST].filter((f) => !SPECS[f]);
if (missingFns.length) throw new Error(`formula functions without a spec: ${missingFns.join(", ")}`);

const items = Object.fromEntries(
  Object.entries(SPECS).map(([fn, spec]) => [
    fn,
    {
      cases: () => Array.from({ length: 10 }, (_, k) => { const cols = [col(k), col(k + 5), col(k + 7)]; const [f, p] = spec(cols[0]!, k); return fcase(`${SOURCES[k % 12]!.join(".")}: ${f}`, f, p, cols); }),
      edge: () => { const e: Array<number | null> = [0, -0, 1, -1, 0.5, -0.5, 2.5, -2.5, 1e300, -1e300, 5e-324, null, 170, 171, 3, -3, 1e-17, 2 ** 53]; const cols = [e, [...e].reverse(), e.map((v) => (v === null ? 1 : -v))]; const [f, p] = spec(e, 2); return [fcase(`special values: ${f}`, f, p, cols)]; },
      fuzz: { seed: 9600 + fn.length, count: 40, make: (r: () => number, i: number) => { const mk = () => Array.from({ length: 20 }, () => (r() < 0.1 ? null : normals(r, 1)[0]! * 10 ** Math.floor(r() * 6 - 2))); const cols = [mk(), mk(), mk()]; const [f, p] = spec(cols[0]!, i); return fcase("", f, p, cols); } },
    },
  ]),
);

annexSuite({ url: import.meta.url, component: "formula", script: "annex/formula.py", items });
