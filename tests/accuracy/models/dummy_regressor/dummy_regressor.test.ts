/** Baseline regressor (dummy_regressor) against sklearn.dummy.DummyRegressor (mean, median). */
import { describe, it } from "vitest";
import { loadCorpus } from "../../corpus";
import { seeded } from "../../datasets";
import { runReference } from "../../python";
import { expectParity } from "../../record";
import { first70, fitPredict } from "../dummy.shared";

const TOL = 1e-12;
type Ref = { results: Array<{ predictions: number[] }> };

describe("dummy_regressor vs DummyRegressor", () => {
  it("corpus targets × strategies", async () => {
    const cases = [];
    for (const [corpus, target] of [["reg_small", "y"], ["reg_medium", "y"], ["diabetes", "target"], ["clusters", "x1"], ["anomaly", "x2"], ["wine", "alcohol"]] as const)
      for (const strategy of ["mean", "median"]) {
        const y = loadCorpus(corpus).numeric(target).map((v) => v!);
        const train = first70(y.length);
        cases.push({ corpus, target, strategy, train, got: await fitPredict("dummy_regressor", y, train, { strategy }) });
      }
    const ref = runReference<Ref>("models/dummy.py", { cases: cases.map((c) => ({ kind: "regressor", strategy: c.strategy, corpus: c.corpus, target: c.target, train: c.train })) });
    cases.forEach((c, i) => expectParity(import.meta.url, { area: "algorithm", id: "dummy_regressor", case: `${c.strategy} of ${c.target} on ${c.corpus}`, corpus: c.corpus, actual: c.got.predictions, expected: ref.results[i]!.predictions, tol: TOL }));
  });

  it("edge cases: even and odd counts, huge magnitudes, a single training row", async () => {
    const cases: Array<{ name: string; y: number[]; train: number[]; strategy: string }> = [
      { name: "median of an even count", y: [4, 1, 3, 2, 9, 9], train: [0, 1, 2, 3], strategy: "median" },
      { name: "median of an odd count", y: [4, 1, 3, 2, 9], train: [0, 1, 2], strategy: "median" },
      { name: "mean of huge values", y: loadCorpus("edge_magnitudes").numeric("huge").map((v) => v!), train: [0, 1, 2, 3, 4, 5, 6, 7], strategy: "mean" },
      { name: "one training row", y: [7.5, 1, 2], train: [0], strategy: "mean" },
    ];
    const got = await Promise.all(cases.map((c) => fitPredict("dummy_regressor", c.y, c.train, { strategy: c.strategy })));
    const ref = runReference<Ref>("models/dummy.py", { cases: cases.map((c) => ({ kind: "regressor", strategy: c.strategy, y: c.y, train: c.train })) });
    cases.forEach((c, i) => expectParity(import.meta.url, { area: "algorithm", id: "dummy_regressor", kind: "edge", case: c.name, actual: got[i]!.predictions, expected: ref.results[i]!.predictions, tol: TOL }));
  });

  it("differential fuzzing: 200 random targets", async () => {
    const r = seeded(161);
    const cases = Array.from({ length: 200 }, () => {
      const n = 2 + Math.floor(r() * 50);
      const scale = 10 ** (r() * 10 - 5);
      const y = Array.from({ length: n }, () => (r() - 0.3) * scale);
      return { y, train: Array.from({ length: Math.max(1, Math.floor(n * r())) }, (_, i) => i), strategy: r() < 0.5 ? "mean" : "median" };
    });
    const got = await Promise.all(cases.map((c) => fitPredict("dummy_regressor", c.y, c.train, { strategy: c.strategy })));
    const ref = runReference<Ref>("models/dummy.py", { cases: cases.map((c) => ({ kind: "regressor", strategy: c.strategy, y: c.y, train: c.train })) });
    expectParity(import.meta.url, { area: "algorithm", id: "dummy_regressor", kind: "fuzz", case: "fuzz seed 161 (200 inputs)", actual: got.flatMap((g) => g.predictions), expected: ref.results.flatMap((x) => x.predictions), tol: TOL });
  });
});
