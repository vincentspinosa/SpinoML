/** kNN distances (minkowski, euclidean, manhattan, chebyshev, cosine) as SpinoML's kNN computes them (brute force, kd tree, ball tree), against their definitions (Proving scientific accuracy §3.1). */
import { knnQueryNeighbors, type KnnMetric } from "../../../../src/engine/knn-api";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { loadCorpus } from "../../corpus";
import { normals } from "../../predictions/metrics/supervised.shared";

const ALGS = ["brute", "kd_tree", "ball_tree"] as const;
const dcase = (name: string, metric: KnnMetric, p: number, T: number[][], Q: number[][], alg: (typeof ALGS)[number], corpus?: string): AnnexCase => ({
  name: `${name}${metric === "minkowski" ? `, p ${p}` : ""}, ${metric === "cosine" ? "brute" : alg}`,
  ...(corpus ? { corpus } : {}),
  input: { metric, p, T, Q },
  spino: (ex) => Q.flatMap((q) => knnQueryNeighbors(ex, T.flat(), T[0]!.length, q, { nNeighbors: T.length, metric, p, algorithm: alg }).distances),
});
const CORPORA = ["reg_small", "reg_medium", "diabetes", "bin_medium", "iris", "wine", "breast_cancer", "digits", "clusters", "multi_medium", "edge_duplicates"];
const rows = (c: string) => loadCorpus(c).matrix().filter((r) => r.every(Number.isFinite));
const P: Record<KnnMetric, number[]> = { minkowski: [3, 1.5, 4], euclidean: [2], manhattan: [1], chebyshev: [2], cosine: [2] };

const items = Object.fromEntries(
  (["minkowski", "euclidean", "manhattan", "chebyshev", "cosine"] as KnnMetric[]).map((m) => [
    m,
    {
      cases: () => CORPORA.map((c, i) => { const X = rows(c); return dcase(c, m, P[m][i % P[m].length]!, X.slice(0, 150), X.slice(150, 153).length ? X.slice(150, 153) : X.slice(0, 3), ALGS[i % 3]!, c); }),
      edge: () => [
        dcase("duplicate training rows (zero distances, ties)", m, P[m][0]!, [[1, 2], [1, 2], [1, 2], [0, 0], [3, -1]], [[1, 2], [0, 0]], "kd_tree"),
        dcase("a zero vector (cosine: similarity 0)", m, P[m][0]!, [[0, 0, 0], [1, 2, 3], [-1, 0, 2]], [[0, 0, 0], [2, 4, 6]], "brute"),
        dcase("one feature", m, P[m][0]!, [[1], [5], [-3], [2.5]], [[0], [10]], "ball_tree"),
      ],
      fuzz: { seed: 9200 + m.length, count: 30, make: (r: () => number) => { const f = 1 + Math.floor(r() * 8); const T = Array.from({ length: 30 }, () => normals(r, f).map((v) => (r() < 0.2 ? Math.round(v) : v))); return dcase("", m, P[m][Math.floor(r() * P[m].length)]!, T, [normals(r, f), T[0]!], ALGS[Math.floor(r() * 3)]!); } },
    },
  ]),
);

annexSuite({ url: import.meta.url, component: "distance", script: "annex/kernels_distances.py", items });
