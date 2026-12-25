/** Hyperparameter search: grid = scikit-learn GridSearchCV on SpinoML's folds; random = SpinoML's drawn candidates scored by scikit-learn on the same folds, and the draws' distribution (Proving scientific accuracy §3.3). */
import type { EngineExports } from "../../../../src/engine/types";
import { planExperimentSplits } from "../../../../src/evaluation/protocol";
import { randomCandidates, runSearch } from "../../../../src/search/experiment-search";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { experimentData } from "./experiment.shared";

type Space = Record<string, { kind: "list"; values: (number | boolean | string)[] } | { kind: "uniform" | "log_uniform"; low: number; high: number }>;
const CLF = new Set(["logistic_regression", "knn_classifier"]);
const PARAMS: Record<string, Record<string, unknown>> = { lasso: { tol: 1e-12, maxIter: 1_000_000 }, logistic_regression: { tol: 1e-12, maxIter: 10_000 } };
const setup = (corpus: string, algo: string) => experimentData(corpus, CLF.has(algo) ? "classes" : "numeric");
function gridCase(corpus: string, algo: string, space: Space, folds: number): AnnexCase {
  let folds_: unknown = null, X: number[][] = [], y: number[] = [];
  let res: number[] = [];
  return {
    name: `${algo} on ${corpus}: ${Object.keys(space).join(" × ")}, ${folds} folds`, corpus, tol: 1e-9,
    get input() { return { algo, X, y, folds: folds_, grid: Object.fromEntries(Object.entries(space).map(([k, v]) => [k, (v as { values: unknown[] }).values])) }; },
    spino: async (ex: EngineExports) => {
      const s = await setup(corpus, algo);
      X = s.X; y = s.y;
      const protocol = { kind: "kfold" as const, nFolds: folds, shuffle: true, seed: 7 };
      folds_ = planExperimentSplits(ex, { dataset: s.dataset, roles: s.roles }, { algorithmId: algo, protocol });
      const out = await runSearch(ex, { dataset: s.dataset, roles: s.roles }, { algorithmId: algo, params: PARAMS[algo] ?? {}, protocol, search: { strategy: "grid", space } });
      res = [...out.trials.map((t) => t.score!), ...out.trials.map((t) => t.std!), out.bestIndex!];
      return res;
    },
  } as unknown as AnnexCase;
}
function randomCase(corpus: string, algo: string, space: Space, n: number, seed: number): AnnexCase {
  let folds_: unknown = null, X: number[][] = [], y: number[] = [], cands: unknown[] = [];
  return {
    name: `${algo} on ${corpus}: ${n} random candidates, seed ${seed}`, corpus, tol: 1e-9,
    get input() { return { algo, X, y, folds: folds_, candidates: cands }; },
    spino: async (ex: EngineExports) => {
      const s = await setup(corpus, algo);
      X = s.X; y = s.y;
      const protocol = { kind: "kfold" as const, nFolds: 5, shuffle: true, seed: 3 };
      folds_ = planExperimentSplits(ex, { dataset: s.dataset, roles: s.roles }, { algorithmId: algo, protocol });
      const out = await runSearch(ex, { dataset: s.dataset, roles: s.roles }, { algorithmId: algo, params: PARAMS[algo] ?? {}, protocol, search: { strategy: "random", space, nIter: n, seed } });
      cands = out.trials.map((t) => t.params);
      return [...out.trials.map((t) => t.score!), ...out.trials.map((t) => t.std!), out.bestIndex!];
    },
  } as unknown as AnnexCase;
}
function drawCase(space: Space, n: number, seed: bigint): AnnexCase {
  let draws: unknown[] = [];
  return {
    name: `${n} draws of ${Object.entries(space).map(([k, v]) => `${k} ${v.kind}`).join(", ")}, seed ${seed}`, tol: 0,
    get input() { return { space, draws }; },
    spino: (ex: EngineExports) => { draws = randomCandidates(ex, space as never, n, seed); return Object.keys(space).map(() => 1); },
  } as unknown as AnnexCase;
}
const A = (v: number[]) => ({ kind: "list" as const, values: v });

annexSuite({
  url: import.meta.url,
  component: "search",
  script: "annex/search.py",
  items: {
    grid: {
      cases: () => [
        gridCase("reg_small", "ridge", { alpha: A([0.01, 1, 30, 300]), fitIntercept: { kind: "list", values: [true, false] } }, 5),
        gridCase("diabetes", "ridge", { alpha: A([0.001, 0.1, 10]) }, 4),
        gridCase("reg_medium", "lasso", { alpha: A([0.001, 0.01, 0.1, 1]) }, 5),
        gridCase("diabetes", "lasso", { alpha: A([0.01, 0.1, 1]), fitIntercept: { kind: "list", values: [true, false] } }, 3),
        gridCase("bin_medium", "logistic_regression", { C: A([0.01, 0.1, 1, 10]) }, 5),
        gridCase("breast_cancer", "logistic_regression", { C: A([0.001, 0.01, 0.1]) }, 4),
        gridCase("wine", "logistic_regression", { C: A([0.01, 1, 100]) }, 3),
        gridCase("reg_medium", "knn_regressor", { nNeighbors: A([1, 3, 5, 9]), weights: { kind: "list", values: ["uniform", "distance"] } }, 5),
        gridCase("iris", "knn_classifier", { nNeighbors: A([1, 5, 15]) }, 5),
        gridCase("multi_medium", "knn_classifier", { nNeighbors: A([3, 7]), weights: { kind: "list", values: ["uniform", "distance"] } }, 4),
      ],
      edge: () => [gridCase("reg_small", "ridge", { alpha: A([1]) }, 2)],
    },
    random: {
      cases: () => [
        randomCase("reg_small", "ridge", { alpha: { kind: "log_uniform", low: 1e-3, high: 100 } }, 6, 1),
        randomCase("diabetes", "lasso", { alpha: { kind: "log_uniform", low: 1e-3, high: 1 } }, 5, 2),
        randomCase("bin_medium", "logistic_regression", { C: { kind: "log_uniform", low: 1e-3, high: 10 } }, 5, 3),
        randomCase("reg_medium", "knn_regressor", { nNeighbors: A([1, 2, 3, 4, 5, 6, 7, 8]), weights: { kind: "list", values: ["uniform", "distance"] } }, 6, 4),
        randomCase("iris", "knn_classifier", { nNeighbors: A([1, 3, 5, 7, 9, 11]) }, 4, 5),
        randomCase("reg_medium", "ridge", { alpha: { kind: "uniform", low: 0, high: 50 }, fitIntercept: { kind: "list", values: [true, false] } }, 6, 6),
        drawCase({ alpha: { kind: "log_uniform", low: 1e-4, high: 1e3 } }, 2000, 1n),
        drawCase({ alpha: { kind: "uniform", low: -2, high: 5 } }, 2000, 2n),
        drawCase({ C: { kind: "log_uniform", low: 0.01, high: 100 }, alpha: { kind: "uniform", low: 0, high: 1 } }, 2000, 3n),
        drawCase({ alpha: { kind: "log_uniform", low: 1, high: 1.5 } }, 2000, 4n),
      ],
      edge: () => [randomCase("reg_small", "ridge", { alpha: A([0.1, 10]) }, 5, 7)],
    },
  },
});
