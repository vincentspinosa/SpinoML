/** Tree splitters: "best" against sklearn.tree (weighted, tie-free), "random" by statistical equivalence over 200 seeds (Proving scientific accuracy §3.2–3.3). */
import { fitDecisionTree, predictDecisionTree } from "../../../../src/engine/cart-api";
import type { EngineExports } from "../../../../src/engine/types";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { loadCorpus } from "../../corpus";
import { seeded } from "../../datasets";
import { classIds } from "../../predictions/metrics/supervised.shared";

const data = (c: string, clf: boolean) => { const t = loadCorpus(c); const X = t.matrix(); return { X, y: clf ? classIds(c).y : t.numeric(t.entry.target!).map((v) => v!) }; };
const trainRows = (n: number, seed: number) => { const r = seeded(seed); const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => ((a * 2654435761 + seed) % 1009) - ((b * 2654435761 + seed) % 1009)); void r; return idx.slice(0, Math.floor(0.7 * n)).sort((a, b) => a - b); };
const weights = (n: number, seed: number) => { const r = seeded(seed); return Array.from({ length: n }, () => 0.5 + 1.5 * r()); };

function score(ex: EngineExports, fit: ReturnType<typeof fitDecisionTree>, X: number[][], y: number[], rows: number[], clf: boolean): number {
  const pred = predictDecisionTree(ex, rows.flatMap((i) => X[i]!), fit) as unknown as { predictions?: number[] } | number[];
  const p = Array.isArray(pred) ? pred : pred.predictions!;
  if (clf) return rows.filter((i, k) => p[k] === y[i]).length / rows.length;
  const yt = rows.map((i) => y[i]!);
  const m = yt.reduce((a, b) => a + b, 0) / yt.length;
  return 1 - rows.reduce((s, i, k) => s + (y[i]! - p[k]!) ** 2, 0) / yt.reduce((s, v) => s + (v - m) ** 2, 0);
}

function bestCase(c: string, clf: boolean, depth: number, leaf: number, seed: number): AnnexCase {
  const { X, y } = data(c, clf);
  const train = trainRows(y.length, seed);
  const w = weights(y.length, seed + 1);
  return {
    name: `${c}: depth ${depth}, min leaf ${leaf}, weighted`, corpus: c,
    input: { X, y, train, w, clf, depth, leaf },
    spino: (ex) => {
      const fit = fitDecisionTree(ex, train.flatMap((i) => X[i]!), train.map((i) => y[i]!), X[0]!.length, { task: clf ? "classifier" : "regressor", splitter: "best", maxDepth: depth, minSamplesLeaf: leaf, sampleWeights: train.map((i) => w[i]!), ...(clf ? { nClasses: Math.max(...y) + 1 } : {}) });
      // Training rows: scikit-learn splits at midpoints of float32-cast features, SpinoML at float64 midpoints —
      // the same partitions of the training rows, but unseen values close to a threshold can fall either side.
      const rows = train;
      const pred = predictDecisionTree(ex, rows.flatMap((i) => X[i]!), fit) as unknown as { predictions?: number[] } | number[];
      return Array.isArray(pred) ? pred : pred.predictions!;
    },
  };
}
function randomCase(c: string, clf: boolean, depth: number, leaf: number, seed: number): AnnexCase {
  const { X, y } = data(c, clf);
  const train = trainRows(y.length, seed);
  const test = y.map((_, i) => i).filter((i) => !train.includes(i));
  let sp: number[] = [];
  return {
    name: `${c}: depth ${depth}, min leaf ${leaf}, 200 seeds`, corpus: c, tol: 4, statistic: true,
    get input() { return { X, y, train, clf, depth, leaf, spino: sp }; },
    spino: (ex) => {
      sp = Array.from({ length: 200 }, (_, s) => score(ex, fitDecisionTree(ex, train.flatMap((i) => X[i]!), train.map((i) => y[i]!), X[0]!.length, { task: clf ? "classifier" : "regressor", splitter: "random", maxDepth: depth, minSamplesLeaf: leaf, seed: BigInt(s), ...(clf ? { nClasses: Math.max(...y) + 1 } : {}) }), X, y, test, clf));
      return [0, 0];
    },
  } as AnnexCase;
}
const REG = ["reg_small", "reg_medium", "diabetes", "edge_collinear"];
const CLF = ["bin_medium", "breast_cancer", "wine", "multi_medium", "iris"];

annexSuite({
  url: import.meta.url,
  component: "tree-splitter",
  script: "annex/tree_splitter.py",
  items: {
    best: {
      cases: () => [...REG.map((c, i) => bestCase(c, false, 3 + i, 1 + (i % 3), 40 + i)), ...CLF.map((c, i) => bestCase(c, true, 3 + i, 1 + (i % 2), 50 + i)), bestCase("reg_medium", false, 8, 5, 60)],
      edge: () => [bestCase("reg_small", false, 1, 1, 61)],
    },
    random: {
      cases: () => [...REG.map((c, i) => randomCase(c, false, [4, 6, 5, 3][i]!, [1, 5, 3, 1][i]!, 70 + i)), ...CLF.map((c, i) => randomCase(c, true, [5, 4, 6, 8, 3][i]!, [1, 3, 1, 5, 2][i]!, 80 + i)), randomCase("diabetes", false, 8, 10, 90)],
      edge: () => [randomCase("reg_small", false, 1, 1, 91)],
    },
  },
});
