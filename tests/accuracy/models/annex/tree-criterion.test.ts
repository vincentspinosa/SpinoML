/** The 5 tree criteria: the impurity of every node of SpinoML's grown tree against scikit-learn's definitions, recomputed from the rows reaching the node. */
import { fitDecisionTree } from "../../../helpers/one-tree";
import { type TreeCriterion } from "../../../../src/engine/cart-api";
import { decodeNodes } from "../../../helpers/one-tree";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { loadCorpus } from "../../corpus";
import { seeded } from "../../datasets";
import { classIds } from "../../predictions/metrics/supervised.shared";

const weights = (n: number, seed: number) => { const r = seeded(seed); return Array.from({ length: n }, () => 0.5 + 1.5 * r()); };
function tcase(name: string, criterion: TreeCriterion, X: number[][], y: number[], clf: boolean, depth: number, leaf: number, w: number[] | null, corpus?: string): AnnexCase {
  let tree: Array<[number, number, number, number]> = [];
  let root = 0;
  return {
    name, ...(corpus ? { corpus } : {}),
    // SpinoML's tree structure is sent to the reference, which recomputes each node's impurity.
    get input() { return { X, y, w, criterion, clf, depth, leaf, tree, root }; },
    spino: (ex) => {
      const fit = fitDecisionTree(ex, X.flat(), y, X[0]!.length, { task: clf ? "classifier" : "regressor", criterion, maxDepth: depth, minSamplesLeaf: leaf, ...(clf ? { nClasses: Math.max(...y) + 1 } : {}), ...(w ? { sampleWeights: w } : {}) });
      const nodes = decodeNodes(fit);
      tree = nodes.map((n) => [n.feature, n.threshold, n.left, n.right]);
      root = fit.root;
      const out: number[] = [];
      const walk = (i: number) => { const n = nodes[i]!; out.push(fit.impurities[i]!); if (n.left >= 0) { walk(n.left); walk(n.right); } };
      walk(fit.root);
      return out;
    },
  } as AnnexCase;
}
const reg = (c: string) => { const t = loadCorpus(c); return { X: t.matrix(), y: t.numeric(t.entry.target!).map((v) => v!) }; };
const clf = (c: string) => ({ X: loadCorpus(c).matrix(), y: classIds(c).y });
const REG = ["reg_small", "reg_medium", "diabetes", "edge_collinear", "edge_categories"];
const CLF = ["bin_small", "bin_medium", "breast_cancer", "iris", "wine", "multi_medium", "digits"];
const counts = (y: number[]) => { const m = Math.min(...y); const r = (Math.max(...y) - m) / 8 || 1; return y.map((v) => Math.floor((v - m) / r)); };

function clfCases(criterion: TreeCriterion) {
  return CLF.flatMap((c, i) => { const d = clf(c); return [tcase(`${c}, weighted, depth 4`, criterion, d.X, d.y, true, 4, 1, weights(d.y.length, 50 + i), c), ...(i < 3 ? [tcase(`${c}, weighted, depth 6, min leaf 5`, criterion, d.X, d.y, true, 6, 5, weights(d.y.length, 60 + i), c)] : [])]; });
}
function regCases(criterion: TreeCriterion, weighted: boolean, ty: (y: number[]) => number[] = (y) => y) {
  return REG.flatMap((c, i) => { const d = reg(c); const y = ty(d.y); return [tcase(`${c}${weighted ? ", weighted" : ""}, depth 3`, criterion, d.X, y, false, 3, 1, weighted ? weights(y.length, 70 + i) : null, c), tcase(`${c}${weighted ? ", weighted" : ""}, depth 5, min leaf 4`, criterion, d.X, y, false, 5, 4, weighted ? weights(y.length, 80 + i) : null, c)]; });
}
const edgeClf = (criterion: TreeCriterion) => [tcase("a pure node (one class)", criterion, [[1], [2], [3], [4]], [1, 1, 1, 1], true, 3, 1, null), tcase("two rows", criterion, [[0], [1]], [0, 1], true, 3, 1, [1, 2])];
const fuzzClf = (criterion: TreeCriterion, seed: number) => ({ seed, count: 20, make: (r: () => number) => { const n = 20 + Math.floor(r() * 40); const X = Array.from({ length: n }, () => [r(), r(), r()]); const y = X.map((x) => (x[0]! + 0.3 * r() > 0.6 ? 1 : x[1]! > 0.5 ? 2 : 0)); return tcase("", criterion, X, y, true, 1 + Math.floor(r() * 5), 1, weights(n, Math.floor(r() * 1e6))); } });
const fuzzReg = (criterion: TreeCriterion, seed: number, weighted: boolean, ty: (y: number[]) => number[] = (y) => y) => ({ seed, count: 20, make: (r: () => number) => { const n = 20 + Math.floor(r() * 40); const X = Array.from({ length: n }, () => [r(), r(), r()]); const y = ty(X.map((x) => 3 * x[0]! - x[1]! * x[2]! + 0.2 * r())); return tcase("", criterion, X, y, false, 1 + Math.floor(r() * 4), 1, weighted ? weights(n, Math.floor(r() * 1e6)) : null); } });

annexSuite({
  url: import.meta.url,
  component: "tree-criterion",
  script: "annex/tree_criterion.py",
  items: {
    gini: { cases: () => clfCases("gini"), edge: () => edgeClf("gini"), fuzz: fuzzClf("gini", 9900) },
    entropy: { cases: () => clfCases("entropy"), edge: () => edgeClf("entropy"), fuzz: fuzzClf("entropy", 9901) },
    squared_error: { cases: () => regCases("squared_error", true), edge: () => [tcase("constant target", "squared_error", [[1], [2], [3]], [5, 5, 5], false, 3, 1, null)], fuzz: fuzzReg("squared_error", 9902, true) },
    absolute_error: { cases: () => regCases("absolute_error", false), edge: () => [tcase("constant target", "absolute_error", [[1], [2], [3]], [5, 5, 5], false, 3, 1, null)], fuzz: fuzzReg("absolute_error", 9903, false) },
    poisson: { cases: () => regCases("poisson", false, counts), edge: () => [tcase("a zero-mean child is never split off", "poisson", [[1], [2], [3], [4]], [0, 0, 3, 5], false, 3, 1, null)], fuzz: fuzzReg("poisson", 9904, false, (y) => y.map((v) => Math.max(0, Math.round(2 * v + 2)))) },
  },
});
