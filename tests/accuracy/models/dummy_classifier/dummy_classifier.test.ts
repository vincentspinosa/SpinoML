/** Baseline classifier (dummy_classifier) against sklearn.dummy.DummyClassifier(strategy="prior"): predictions and probabilities. */
import { describe, it } from "vitest";
import { loadCorpus } from "../../corpus";
import { seeded } from "../../datasets";
import { runReference } from "../../python";
import { expectParity } from "../../record";
import { first70, fitPredict } from "../dummy.shared";

const TOL = 1e-12;
type Ref = { results: Array<{ predictions: number[]; proba: number[][] }> };

async function compare(cases: Array<{ name: string; y: number[]; train: number[]; k: number; corpus?: string; target?: string }>, kind: "parity" | "edge" | "fuzz", fuzzName?: string): Promise<void> {
  const got = await Promise.all(cases.map((c) => fitPredict("dummy_classifier", c.y, c.train, {}, c.k)));
  const ref = runReference<Ref>("models/dummy.py", { cases: cases.map((c) => ({ kind: "classifier", k: c.k, ...(c.corpus ? { corpus: c.corpus, target: c.target } : { y: c.y }), train: c.train })) });
  const flat = (i: number) => [...got[i]!.predictions, ...(got[i]!.proba ?? [])];
  const refFlat = (i: number) => [...ref.results[i]!.predictions, ...ref.results[i]!.proba.flat()];
  if (kind === "fuzz") expectParity(import.meta.url, { area: "algorithm", id: "dummy_classifier", kind, case: fuzzName!, actual: cases.flatMap((_, i) => flat(i)), expected: cases.flatMap((_, i) => refFlat(i)), tol: TOL });
  else cases.forEach((c, i) => expectParity(import.meta.url, { area: "algorithm", id: "dummy_classifier", kind, case: c.name, ...(c.corpus ? { corpus: c.corpus } : {}), actual: flat(i), expected: refFlat(i), tol: TOL }));
}

describe("dummy_classifier vs DummyClassifier(prior)", () => {
  it("corpus targets", async () => {
    const cases = [];
    for (const [corpus, target] of [["bin_small", "y"], ["bin_medium", "y"], ["multi_small", "y"], ["multi_medium", "y"], ["iris", "target"], ["wine", "target"], ["breast_cancer", "target"], ["digits", "target"], ["edge_imbalance", "y"], ["clusters", "cluster"]] as const) {
      const y = loadCorpus(corpus).numeric(target).map((v) => v!);
      cases.push({ name: `prior on ${corpus}`, corpus, target, y, train: first70(y.length), k: Math.max(...y) + 1 });
    }
    await compare(cases, "parity");
  });

  it("edge cases: tied majority, a class absent from the training rows, one class", async () => {
    await compare(
      [
        { name: "tied majority (lowest class wins)", y: [1, 0, 1, 0, 2], train: [0, 1, 2, 3], k: 3 },
        { name: "class absent from training rows", y: [0, 0, 1, 2], train: [0, 1, 2], k: 3 },
        { name: "one class", y: loadCorpus("edge_single_class").numeric("y").map(() => 0), train: [0, 1, 2, 3, 4, 5], k: 1 },
      ],
      "edge",
    );
  });

  it("differential fuzzing: 200 random targets", async () => {
    const r = seeded(271);
    const cases = Array.from({ length: 200 }, (_, j) => {
      const n = 2 + Math.floor(r() * 50);
      const k = 2 + Math.floor(r() * 4);
      const y = Array.from({ length: n }, () => Math.floor(r() * r() * k));
      y[0] = k - 1;
      return { name: `fuzz ${j}`, y, train: Array.from({ length: n }, (_, i) => i), k };
    });
    await compare(cases, "fuzz", "fuzz seed 271 (200 inputs)");
  });
});
