/** The binary probability threshold: predicted positive exactly when p ≥ t, on fitted models' own probabilities (Proving scientific accuracy §3.6). */
import { getAlgorithm } from "../../../../src/models/registry";
import "../../../../src/models/specs";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { loadCorpus } from "../../corpus";
import { classIds } from "../../predictions/metrics/supervised.shared";

function tcase(name: string, corpus: string, t: number | "at a probability", C = 1): AnnexCase {
  let p1: number[] = [];
  let tt = 0;
  return {
    name: `${name}, threshold ${t}`, corpus,
    get input() { return { p1, t: tt }; },
    spino: (ex) => {
      const X = loadCorpus(corpus).matrix();
      const y = classIds(corpus).y.map((v) => (v === 0 ? 0 : 1));
      const spec = getAlgorithm("logistic_regression");
      const fit0 = spec.fit(ex, { X: X.flat(), nFeatures: X[0]!.length, nRows: X.length, y, nClasses: 2, task: "binary", featureNames: X[0]!.map((_, j) => `f${j}`) }, { fitIntercept: true, penalty: "l2", C, l1Ratio: 0.5, classWeight: "none", multiClass: "multinomial", threshold: 0.5, tol: 1e-6, maxIter: 1000, maxIterProx: 1000 } as never);
      const probe = spec.predict(ex, fit0.state, X.flat());
      tt = t === "at a probability" ? probe.proba![2 * 7 + 1]! : t;
      const fit = spec.fit(ex, { X: X.flat(), nFeatures: X[0]!.length, nRows: X.length, y, nClasses: 2, task: "binary", featureNames: X[0]!.map((_, j) => `f${j}`) }, { fitIntercept: true, penalty: "l2", C, l1Ratio: 0.5, classWeight: "none", multiClass: "multinomial", threshold: tt, tol: 1e-6, maxIter: 1000, maxIterProx: 1000 } as never);
      const out = spec.predict(ex, fit.state, X.flat());
      p1 = Array.from({ length: X.length }, (_, i) => out.proba![2 * i + 1]!);
      return out.predictions;
    },
  } as AnnexCase;
}
const BIN = ["bin_small", "bin_medium", "breast_cancer", "edge_imbalance", "edge_ties"];

annexSuite({
  url: import.meta.url,
  component: "threshold",
  script: "annex/threshold.py",
  tol: 0,
  items: {
    binary: {
      cases: () => BIN.flatMap((c, i) => [tcase(c, c, [0.3, 0.7, 0.5, 0.15, 0.9][i]!), tcase(`${c}, C 0.1`, c, [0.55, 0.25, 0.8, 0.45, 0.6][i]!, 0.1)]),
      fuzz: { seed: 61, count: 20, make: (r, i) => tcase(`fuzz ${i}: ${BIN[i % BIN.length]}`, BIN[i % BIN.length]!, Math.round(r() * 1e6) / 1e6, [0.01, 0.1, 1, 10][Math.floor(r() * 4)]!) },
      edge: () => [tcase("bin_small", "bin_small", 0), tcase("bin_small", "bin_small", 1), tcase("a probability equal to the threshold", "bin_medium", "at a probability")],
    },
  },
});
