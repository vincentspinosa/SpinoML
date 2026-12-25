/** Bootstrap confidence intervals (percentile and BCa) with SpinoML's resamples injected into scipy.stats.bootstrap's interval code, and interval coverage (Wilson exactly, the bootstrap by simulation) (Proving scientific accuracy §3.6.2). */
import { bootstrapInterval, wilsonInterval } from "../../../../src/engine/stats-api";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { loadCorpus } from "../../corpus";
import { STATS, normalSample } from "./stochastic.shared";

function bcase(name: string, x: number[], stat: string, method: "percentile" | "bca", level: number, B: number, seed: number, corpus?: string): AnnexCase {
  let resamples: number[][] = [];
  let theta: number[] = [];
  let jack: number[] = [];
  let estimate = 0;
  return {
    name: `${name}: ${stat}, ${method}, level ${level}, ${B} resamples`, ...(corpus ? { corpus } : {}),
    get input() { return { x, stat, method, level, resamples, theta, jack, estimate }; },
    spino: (ex) => {
      resamples = []; theta = []; jack = [];
      const r = bootstrapInterval(ex, x.length, (idx) => {
        const a = Array.from(idx);
        const v = STATS[stat]!(a.map((i) => x[i]!));
        if (a.length === x.length && resamples.length < B) { resamples.push(a); theta.push(v); } else if (a.length === x.length) estimate = v; else jack.push(v);
        return v;
      }, { nResamples: B, confidenceLevel: level, seed: BigInt(seed), method });
      return [r.low, r.high];
    },
  } as AnnexCase;
}
const col = (c: string, k: string) => loadCorpus(c).numeric(k).filter((v): v is number => v !== null).slice(0, 200);
const SRC: Array<[string, string]> = [["reg_small", "y"], ["reg_medium", "x1"], ["diabetes", "bmi"], ["wine", "alcohol"], ["iris", "sepal_length_cm"]];

function covWilson(n: number, p: number, level: number): AnnexCase {
  return {
    name: `Wilson, n ${n}, p ${p}, level ${level} (exact)`,
    input: { kind: "wilson", n, p, level },
    spino: (ex) => {
      // Σₖ Binomial(k; n, p) over the k whose SpinoML interval contains p (pmf in log space).
      let cov = 0;
      const lg = (m: number) => { let s = 0; for (let i = 2; i <= m; i++) s += Math.log(i); return s; };
      const lgn = lg(n);
      for (let k = 0; k <= n; k++) {
        const [lo, hi] = wilsonInterval(ex, k, n, level);
        if (lo <= p && p <= hi) cov += Math.exp(lgn - lg(k) - lg(n - k) + (k ? k * Math.log(p) : 0) + (n - k ? (n - k) * Math.log1p(-p) : 0));
      }
      return [cov];
    },
    tol: 1e-10, // a sum of up to 1 001 pmf terms in log space
  };
}
function covBootstrap(n: number, stat: string, sims: number, seed: number): AnnexCase {
  let spinoCoverage = 0;
  const truth = stat === "std" ? 1 : 0;
  return {
    name: `bootstrap percentile, ${stat}, n ${n}, ${sims} simulated datasets`, tol: 2.576, statistic: true, // the 99 % binomial margin (§4)
    get input() { return { kind: "bootstrap", n, stat, sims, B: 500, level: 0.95, mu: 0, true: truth, seed, spinoCoverage }; },
    spino: (ex) => {
      let hits = 0;
      for (let s = 0; s < sims; s++) {
        const x = normalSample(seed * 100003 + s, n);
        const r = bootstrapInterval(ex, n, (idx) => STATS[stat]!(Array.from(idx, (i) => x[i]!)), { nResamples: 500, confidenceLevel: 0.95, seed: BigInt(s), method: "percentile" });
        if (r.low <= truth && truth <= r.high) hits++;
      }
      spinoCoverage = hits / sims;
      return [0];
    },
  } as AnnexCase;
}

annexSuite({
  url: import.meta.url,
  component: "intervals",
  script: "annex/stochastic.py",
  timeout: 900_000,
  items: {
    bootstrap: {
      tol: 1e-12,
      cases: () => SRC.flatMap(([c, k], i) => [bcase(c, col(c, k), ["mean", "median", "std"][i % 3]!, "percentile", 0.95, 400, 10 + i, c), bcase(c, col(c, k), ["std", "mean", "median"][i % 3]!, "bca", [0.9, 0.95, 0.99][i % 3]!, 400, 20 + i, c)]),
      edge: () => [bcase("two values", [1, 3], "mean", "percentile", 0.95, 200, 1), bcase("ties", [1, 1, 1, 2, 2, 5], "median", "bca", 0.95, 300, 2)],
    },
    coverage: {
      cases: () => [covWilson(10, 0.1, 0.95), covWilson(30, 0.05, 0.95), covWilson(30, 0.5, 0.95), covWilson(100, 0.2, 0.95), covWilson(100, 0.01, 0.99), covWilson(500, 0.3, 0.9), covWilson(1000, 0.5, 0.95), covWilson(50, 0.9, 0.95), covBootstrap(20, "mean", 1000, 1), covBootstrap(50, "median", 1000, 2), covBootstrap(100, "std", 1000, 3)],
      edge: () => [covWilson(1, 0.5, 0.95)],
    },
  },
});
