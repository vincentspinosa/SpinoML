/** SVM kernels (rbf, linear, poly, sigmoid) and γ = 'scale', as SpinoML's SVM evaluates them, against their definitions (Proving scientific accuracy §3.1). */
import { decisionKernelSvcBinaryRaw, gammaScale, type KernelSvcFitResult } from "../../../../src/engine/kernel-svm-api";
import type { EngineExports } from "../../../../src/engine/types";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { loadCorpus } from "../../corpus";
import { seeded } from "../../datasets";
import { normals } from "../../predictions/metrics/supervised.shared";

type K = "rbf" | "linear" | "poly" | "sigmoid";
const P: Record<K, Array<[number, number, number]>> = {
  rbf: [[0.1, 3, 0], [0.5, 3, 0], [0.01, 3, 0]],
  linear: [[1, 3, 0]],
  poly: [[0.1, 3, 1], [0.5, 2, 0], [0.05, 4, -0.5]],
  sigmoid: [[0.01, 3, 0], [0.1, 3, -1], [0.001, 3, 0.5]],
};

/** K(s, q) for every support row s and query row q: one decision call per s with a one-hot dual (ρ = 0). */
function matrix(ex: EngineExports, kernel: K, S: number[][], Q: number[][], gamma: number, degree: number, coef0: number): number[] {
  const nF = S[0]!.length;
  const out: number[] = [];
  for (let i = 0; i < S.length; i++) {
    const fit = { converged: true, dual: S.map((_, j) => (j === i ? 1 : 0)), rho: 0, nIter: 0, label0: 0, label1: 1, gamma, kernel, degree, coef0, C: 1, Xtrain: S.flat(), nFeatures: nF, nSamples: S.length } as KernelSvcFitResult;
    out.push(...decisionKernelSvcBinaryRaw(ex, Q.flat(), fit));
  }
  return out;
}

const kcase = (name: string, kernel: K, X: number[][], v: number, corpus?: string, withScale = false): AnnexCase => {
  const [g, d, c0] = P[kernel][v % P[kernel].length]!;
  const S = X.slice(0, 12);
  const Q = X.slice(12, 72);
  return {
    name: `${name}, γ ${g}${kernel === "poly" ? `, degree ${d}, coef0 ${c0}` : kernel === "sigmoid" ? `, coef0 ${c0}` : ""}`,
    ...(corpus ? { corpus } : {}),
    input: { kernel, S, Q, gamma: g, degree: d, coef0: c0, X: withScale ? X : null },
    spino: (ex) => [...matrix(ex, kernel, S, Q, g, d, c0), ...(withScale ? [gammaScale(ex, X.flat(), X[0]!.length)] : [])],
  };
};

const CORPORA = ["reg_small", "reg_medium", "diabetes", "bin_medium", "iris", "wine", "breast_cancer", "digits", "clusters", "multi_medium", "edge_collinear"];
const rows = (c: string) => loadCorpus(c).matrix().filter((r) => r.every(Number.isFinite));
const items = Object.fromEntries(
  (["rbf", "linear", "poly", "sigmoid"] as K[]).map((k) => [
    k,
    {
      cases: () => CORPORA.map((c, i) => kcase(c, k, rows(c), i, c, k === "rbf")),
      edge: () => [
        kcase("identical rows (K(x, x))", k, Array.from({ length: 80 }, (_, i) => [1, -2, 3.5, i % 3 === 0 ? 0 : 1e-8]), 0),
        kcase("large magnitudes", k, Array.from({ length: 80 }, (_, i) => [1e3 + i, -2e3 + 0.5 * i, 7 * i]), 2),
      ],
      fuzz: { seed: 9100 + k.length, count: 30, make: (r: () => number) => { const f = 1 + Math.floor(r() * 6); const X = Array.from({ length: 80 }, () => normals(r, f).map((v) => v * (r() < 0.2 ? 10 : 1))); return kcase("", k, X, Math.floor(r() * 3)); } },
    },
  ]),
);

annexSuite({ url: import.meta.url, component: "kernel", script: "annex/kernels_distances.py", items });
void seeded;
