/**
 * The 10 clustering metrics, through evaluateMetrics (the path the app uses), against
 * sklearn.metrics (Proving scientific accuracy §3.6): corpus datasets with deterministic
 * predicted labelings, edge cases, and a fuzzing batch.
 * Reference: tests/accuracy/reference/predictions/clustering_metrics.py.
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { evaluateMetrics } from "../../../../src/metrics/evaluate";
import "../../../../src/metrics/specs";
import { loadCorpus } from "../../corpus";
import { seeded } from "../../datasets";
import { runReference } from "../../python";
import { expectParity } from "../../record";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
const METRICS = ["silhouette", "calinski_harabasz", "davies_bouldin", "ari", "ami", "nmi", "homogeneity", "completeness", "v_measure", "fowlkes_mallows"];
const TOL = 1e-12;
let ex: EngineExports;

beforeAll(async () => {
  const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!s.ok) throw new Error(s.causes.join("; "));
  ex = s.exports;
});

interface Case { name: string; corpus: string | null; features: string[] | null; X: number[][]; yTrue: number[]; yPred: number[] }

function spino(c: Case): Record<string, number | null> {
  const r = evaluateMetrics(ex, { task: "clustering", yTrue: c.yTrue, yPred: c.yPred, X: c.X.flat(), nFeatures: c.X[0]!.length }, { ids: METRICS, ci: false, details: false });
  return Object.fromEntries(METRICS.map((id) => [id, r.metrics.find((m) => m.id === id)?.value ?? null]));
}

/** Deterministic predicted labelings derived from the true labels. */
function labelings(y: number[], seed: number): Array<[string, number[]]> {
  const r = seeded(seed);
  const k = Math.max(...y) + 1;
  const perm = Array.from({ length: k }, (_, i) => (i * 7 + 3) % k);
  return [
    ["exact", [...y]],
    ["relabelled", y.map((v) => perm[v]!)],
    ["10 % reassigned", y.map((v) => (r() < 0.1 ? Math.floor(r() * k) : v))],
    ["two clusters merged", y.map((v) => (v === 1 ? 0 : v))],
    ["one cluster split", y.map((v, i) => (v === 0 && i % 2 ? k : v))],
    ["5 % noise (−1)", y.map((v) => (r() < 0.05 ? -1 : v))],
  ];
}

function corpusCases(): Case[] {
  const out: Case[] = [];
  for (const [corpus, target, seed] of [["clusters", "cluster", 1], ["iris", "target", 2], ["wine", "target", 3], ["digits", "target", 4]] as const) {
    const t = loadCorpus(corpus);
    const features = t.header.filter((h) => h !== target);
    const X = t.matrix(features);
    const y = t.numeric(target).map((v) => v!);
    for (const [name, yPred] of labelings(y, seed)) out.push({ name: `${name} on ${corpus}`, corpus, features, X, yTrue: y, yPred });
  }
  return out;
}

type Ref = { results: Array<Record<string, number | null>>; exact: Array<Record<string, number | null>> };
const INTERNAL = new Set(["silhouette", "calinski_harabasz", "davies_bouldin"]);

/** scikit-learn's value, or the 60-digit result where scikit-learn's own rounding misses it by more than the tolerance (§3.1.3). */
function pick(ref: Ref, i: number, id: string): { value: number | null; exactUsed: boolean } {
  const sk = ref.results[i]![id] ?? null;
  const ex = INTERNAL.has(id) ? ref.exact[i]?.[id] : undefined;
  if (ex === undefined || ex === null || sk === null) return { value: sk, exactUsed: false };
  if (Math.abs(sk - ex) <= TOL * Math.max(1, Math.abs(ex))) return { value: sk, exactUsed: false };
  return { value: ex, exactUsed: true };
}

function check(cases: Case[], kind: "parity" | "edge"): void {
  const ref = runReference<Ref>("predictions/clustering_metrics.py", { metrics: METRICS, cases: cases.map((c) => ({ corpus: c.corpus, features: c.features, X: c.corpus ? null : c.X, yTrue: c.yTrue, yPred: c.yPred, exact: kind === "edge" })) });
  cases.forEach((c, i) => {
    const got = spino(c);
    for (const id of METRICS) {
      const e = pick(ref, i, id);
      expectParity(import.meta.url, { area: "metric", id, kind, case: `${c.name}${e.exactUsed ? " (60-digit reference)" : ""}`, ...(c.corpus ? { corpus: c.corpus } : {}), actual: got[id], expected: e.value, tol: TOL });
    }
  });
}

describe("clustering metrics vs sklearn.metrics", () => {
  it("corpus datasets × predicted labelings", () => {
    const cases = corpusCases();
    expect(cases.length).toBe(24);
    check(cases, "parity");
  });

  it("edge cases: one cluster, every row its own cluster, mostly noise, two-point clusters", () => {
    const t = loadCorpus("iris");
    const features = t.header.filter((h) => h !== "target");
    const X = t.matrix(features);
    const y = t.numeric("target").map((v) => v!);
    check(
      [
        { name: "one predicted cluster on iris", corpus: "iris", features, X, yTrue: y, yPred: y.map(() => 0) },
        { name: "every row its own cluster on iris", corpus: "iris", features, X, yTrue: y, yPred: y.map((_, i) => i) },
        { name: "90 % noise on iris", corpus: "iris", features, X, yTrue: y, yPred: y.map((v, i) => (i % 10 ? -1 : v)) },
        { name: "two-point clusters on iris", corpus: "iris", features, X, yTrue: y, yPred: y.map((_, i) => Math.floor(i / 2)) },
        { name: "three rows, two clusters (the fewest silhouette accepts)", corpus: null, X: [[0, 0], [0.1, 0], [5, 5]], features: ["a", "b"], yTrue: [0, 0, 1], yPred: [0, 0, 1] },
        { name: "a constant feature", corpus: null, features, X: X.map((r) => [...r.slice(0, 3), 1]), yTrue: y, yPred: y },
        { name: "extreme magnitudes (1e100)", corpus: null, X: X.map((r) => r.map((v) => v * 1e100)), features, yTrue: y, yPred: y.map((v, i) => (i % 7 ? v : (v + 1) % 3)) },
      ],
      "edge",
    );
  });

  it("differential fuzzing: 200 random labelings and feature matrices", () => {
    const r = seeded(31415);
    const cases: Case[] = [];
    for (let k = 0; k < 200; k++) {
      const n = 4 + Math.floor(r() * 60);
      const kt = 1 + Math.floor(r() * 5);
      const kp = 1 + Math.floor(r() * 5);
      const d = 1 + Math.floor(r() * 3);
      const yTrue = Array.from({ length: n }, () => Math.floor(r() * kt));
      const yPred = Array.from({ length: n }, () => (r() < 0.05 ? -1 : Math.floor(r() * kp)));
      const X = Array.from({ length: n }, (_, i) => Array.from({ length: d }, () => (r() - 0.5) * 10 + yPred[i]! * 3));
      cases.push({ name: `fuzz ${k}`, corpus: null, features: null, X, yTrue, yPred });
    }
    const ref = runReference<Ref>("predictions/clustering_metrics.py", { metrics: METRICS, cases: cases.map((c) => ({ X: c.X, yTrue: c.yTrue, yPred: c.yPred, exact: true })) });
    const got = cases.map(spino);
    for (const id of METRICS) {
      const picks = cases.map((_, i) => pick(ref, i, id));
      const used = picks.filter((p) => p.exactUsed).length;
      if (used) console.info(`${id} fuzz: ${used} input(s) where scikit-learn's float64 result misses the 60-digit result by more than ${TOL}`);
      expectParity(import.meta.url, { area: "metric", id, kind: "fuzz", case: "fuzz seed 31415 (200 inputs)", actual: got.map((g) => g[id]!), expected: picks.map((p) => p.value), tol: TOL });
    }
  });
});
