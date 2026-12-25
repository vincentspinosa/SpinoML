/** Extrapolation flags: feature ranges and Mahalanobis distances with their training percentiles, against NumPy / SciPy (Proving scientific accuracy §3.6.5). */
import { fitTrainingProfile, mahalanobisPercentiles } from "../../../../src/engine/profile-api";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { loadCorpus } from "../../corpus";
import { normals } from "../../predictions/metrics/supervised.shared";

function split(corpus: string): { train: number[][]; fresh: number[][] } {
  const X = loadCorpus(corpus).matrix().filter((r) => r.every(Number.isFinite));
  const cut = Math.floor(X.length * 0.7);
  return { train: X.slice(0, cut), fresh: X.slice(cut).map((r, i) => (i % 5 === 0 ? r.map((v) => v * 3) : r)) };
}
const ranges = (name: string, train: number[][], fresh: number[][], corpus?: string): AnnexCase => ({
  name, ...(corpus ? { corpus } : {}), input: { train, new: fresh },
  spino: (ex) => { const p = fitTrainingProfile(ex, train.flat(), train[0]!.length, train[0]!.map((_, j) => `f${j}`)); return [...p.min, ...p.max, ...fresh.flatMap((r) => r.map((v, j) => (v < p.min[j]! || v > p.max[j]! ? 1 : 0)))]; },
});
// Ridge-stabilised (numerically singular) covariances keep a condition number near 1e10: distances there
// are compared at 1e-5 (see divergences); well-conditioned ones at 1e-9.
const mahal = (name: string, train: number[][], fresh: number[][], corpus?: string, tol?: number): AnnexCase => {
  let ridge = 0;
  return {
    name, ...(corpus ? { corpus } : {}), ...(tol ? { tol } : {}),
    get input() { return { train, new: fresh, ridge }; },
    spino: (ex) => { const p = fitTrainingProfile(ex, train.flat(), train[0]!.length, train[0]!.map((_, j) => `f${j}`)); ridge = p.ridge; const m = mahalanobisPercentiles(ex, p, fresh.flat()); return [...m.d2, ...m.percentile]; },
  } as AnnexCase;
};
const CORPORA = ["reg_small", "reg_medium", "diabetes", "bin_medium", "iris", "wine", "breast_cancer", "clusters", "multi_medium", "anomaly", "edge_collinear"];
const synth = (r: () => number, n: number, p: number) => Array.from({ length: n }, () => normals(r, p).map((v) => v * (1 + 10 * r())));

annexSuite({
  url: import.meta.url,
  component: "extrapolation",
  script: "annex/stat_tests.py",
  tol: 1e-9,
  items: {
    ranges: {
      cases: () => CORPORA.map((c) => { const s = split(c); return ranges(c, s.train, s.fresh, c); }),
      edge: () => [ranges("new rows on the training bounds exactly", [[0, 1], [2, 3], [4, 5]], [[0, 5], [4, 1], [4.000000000000001, 1]])],
      fuzz: { seed: 9720, count: 30, make: (r) => { const p = 1 + Math.floor(r() * 5); return ranges("", synth(r, 20, p), synth(r, 5, p)); } },
    },
    mahalanobis: {
      cases: () => CORPORA.map((c) => { const s = split(c); return mahal(c, s.train, s.fresh, c, c === "bin_medium" || c === "edge_collinear" ? 1e-5 : undefined); }),
      edge: () => [mahal("collinear features (ridge added)", [[1, 2], [2, 4], [3, 6], [4, 8.000001]], [[5, 10], [1, 1]], undefined, 1e-5)],
      fuzz: { seed: 9721, count: 30, make: (r) => { const p = 1 + Math.floor(r() * 5); return mahal("", synth(r, 30, p), synth(r, 5, p)); } },
    },
  },
});
