/**
 * Regression and classification metrics through evaluateMetrics, against scikit-learn / SciPy / exact
 * formulas (reference/predictions/metrics.py; Proving scientific accuracy §3.6). Predictions are made
 * deterministically from each corpus target (seeded noise), so every case is reproducible.
 */
import { beforeAll, describe, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { evaluateMetrics } from "../../../../src/metrics/evaluate";
import { listMetrics, type MetricInput } from "../../../../src/metrics/registry";
import "../../../../src/metrics/specs";
import { loadCorpus } from "../../corpus";
import { seeded } from "../../datasets";
import { runReference } from "../../python";
import { expectParity } from "../../record";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
export const TOL = 1e-12;
let ex: EngineExports;

export interface MCase {
  name: string;
  corpus?: string;
  input: MetricInput;
  params?: Record<string, Record<string, number>> | undefined;
}

export const idsFor = (task: "regression" | "binary" | "multiclass") => listMetrics().filter((m) => m.tasks.includes(task)).map((m) => m.id);

/** Approximately normal draws (Box–Muller on the seeded generator). */
export function normals(r: () => number, n: number): number[] {
  return Array.from({ length: n }, () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()));
}

const mean = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length;
const sd = (v: number[]) => {
  const m = mean(v);
  return Math.sqrt(v.reduce((s, x) => s + (x - m) ** 2, 0) / Math.max(1, v.length - 1)) || 1;
};

/** Regression cases of a corpus file: noisy and shrunk predictions, raw and positive (exp) scale. */
export function regressionCases(corpus: string, seed: number): MCase[] {
  const t = loadCorpus(corpus);
  const y = t.numeric(t.entry.target!).map((v) => v!);
  const p = t.header.length - 1;
  const r = seeded(seed);
  const m = mean(y);
  const s = sd(y);
  const z1 = normals(r, y.length);
  const z2 = normals(r, y.length);
  const noisy = y.map((v, i) => v + 0.5 * s * z1[i]!);
  const shrunk = y.map((v, i) => m + 0.6 * (v - m) + 0.3 * s * z2[i]!);
  const ex1 = (v: number) => Math.exp((v - m) / s);
  const mk = (name: string, yt: number[], yp: number[], q: number): MCase => ({
    name: `${name} on ${corpus}`,
    corpus,
    input: { task: "regression", yTrue: yt, yPred: yp, lower: yp.map((v, i) => v - (0.4 + 0.1 * (i % 7)) * sd(yt)), upper: yp.map((v, i) => v + (0.5 + 0.1 * (i % 5)) * sd(yt)), nModelFeatures: p },
    params: { tweedie_deviance: { power: [0, 1, 1.5, 2, 3][q % 5]! }, d2_tweedie: { power: [1, 2, 0, 3, 1.5][q % 5]! }, pinball_loss: { alpha: [0.1, 0.5, 0.9, 0.25][q % 4]! }, d2_pinball: { alpha: [0.9, 0.25, 0.5, 0.1][q % 4]! } },
  });
  return [
    mk("noisy predictions", y, noisy, seed),
    mk("shrunk predictions", y, shrunk, seed + 1),
    mk("noisy predictions, exp scale", y.map(ex1), noisy.map(ex1), seed + 2),
    mk("shrunk predictions, exp scale", y.map(ex1), shrunk.map(ex1), seed + 3),
  ];
}

/** Class ids 0..k−1 of a corpus target (sorted distinct values). */
export function classIds(corpus: string): { y: number[]; k: number } {
  const t = loadCorpus(corpus);
  const raw = t.text(t.entry.target!);
  const u = [...new Set(raw)].sort((a, b) => (Number.isFinite(+a) && Number.isFinite(+b) ? +a - +b : a < b ? -1 : 1));
  const at = new Map(u.map((v, i) => [v, i]));
  return { y: raw.map((v) => at.get(v)!), k: Math.max(2, u.length) };
}

/** Softmax probabilities around the true class (strength q), predictions = first argmax. */
export function classifierInput(y: number[], k: number, r: () => number, q: number, round?: number): MetricInput {
  const proba: number[] = [];
  const pred: number[] = [];
  for (const c of y) {
    const z = normals(r, k).map((v, j) => v + (j === c ? q : 0));
    const mx = Math.max(...z);
    let e = z.map((v) => Math.exp(v - mx));
    const s = e.reduce((a, b) => a + b, 0);
    e = e.map((v) => v / s);
    if (round && k === 2) {
      const p1 = Math.round(e[1]! / round) * round;
      e = [1 - p1, p1];
    }
    let b = 0;
    for (let j = 1; j < k; j++) if (e[j]! > e[b]!) b = j;
    proba.push(...e);
    pred.push(b);
  }
  return { task: k === 2 ? "binary" : "multiclass", yTrue: y, yPred: pred, proba, k };
}

export function classificationCases(corpus: string, seed: number): MCase[] {
  const { y, k } = classIds(corpus);
  const r = seeded(seed);
  const params = (q: number) => ({ top_k_accuracy: { k: [2, 1, 3][q % 3]! }, ece: { nBins: [10, 5, 15][q % 3]! }, mce: { nBins: [15, 10, 5][q % 3]! } });
  const out: MCase[] = [
    { name: `confident classifier on ${corpus}`, corpus, input: classifierInput(y, k, r, 2.5), params: params(seed) },
    { name: `weak classifier on ${corpus}`, corpus, input: classifierInput(y, k, r, 0.7), params: params(seed + 1) },
  ];
  if (k === 2) out.push({ name: `scores rounded to 0.05 (ties) on ${corpus}`, corpus, input: classifierInput(y, k, r, 1.2, 0.05), params: params(seed + 2) });
  return out;
}

function spino(c: MCase, ids: string[]): Record<string, number | null> {
  const r = evaluateMetrics(ex, c.input, { ids, ci: false, details: false, params: c.params ?? {} });
  return Object.fromEntries(ids.map((id) => [id, r.metrics.find((m) => m.id === id)?.value ?? null]));
}

/** Compare every metric of `ids` on the cases. Parity cases where both sides are undefined are not recorded. */
export function check(url: string, cases: MCase[], ids: string[], kind: "parity" | "edge" | "fuzz", fuzzName?: string): void {
  const ref = runReference<{ results: Array<Record<string, number | null>> }>("predictions/metrics.py", {
    cases: cases.map((c) => ({ ...c.input, ids, params: c.params ?? {} })),
  });
  const got = cases.map((c) => spino(c, ids));
  const failures: string[] = [];
  const expectOne = (c: Parameters<typeof expectParity>[1]) => {
    try {
      expectParity(url, c);
    } catch (e) {
      failures.push(e instanceof Error ? e.message.split("\n")[0]! : String(e));
    }
  };
  for (const id of ids) {
    if (kind === "fuzz") {
      expectOne({ area: "metric", id, kind, case: fuzzName!, actual: got.map((g) => g[id]!), expected: ref.results.map((r) => r[id]!), tol: TOL });
      continue;
    }
    cases.forEach((c, i) => {
      const a = got[i]![id] ?? null;
      const b = ref.results[i]![id] ?? null;
      if (kind === "parity" && a === null && b === null) return;
      const p = c.params?.[id];
      expectOne({ area: "metric", id, kind, case: p ? `${c.name} (${Object.entries(p).map(([k, v]) => `${k} ${v}`).join(", ")})` : c.name, ...(c.corpus ? { corpus: c.corpus } : {}), actual: a, expected: b, tol: TOL });
    });
  }
  if (failures.length) throw new Error(`${failures.length} metric comparison(s) failed:\n${failures.join("\n")}`);
}

export function metricSuite(spec: { url: string; task: "regression" | "binary" | "multiclass"; corpus: () => MCase[]; edge: () => MCase[]; fuzz: (r: () => number) => MCase; fuzzCount: number; seed: number }): void {
  const ids = idsFor(spec.task);
  describe(`${spec.task} metrics vs scikit-learn / SciPy`, () => {
    beforeAll(async () => {
      const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
      if (!s.ok) throw new Error(s.causes.join("; "));
      ex = s.exports;
    });
    it("corpus cases", () => check(spec.url, spec.corpus(), ids, "parity"), 600_000);
    it("edge cases", () => check(spec.url, spec.edge(), ids, "edge"), 600_000);
    it(`differential fuzzing (${spec.fuzzCount} inputs)`, () => {
      const r = seeded(spec.seed);
      check(spec.url, Array.from({ length: spec.fuzzCount }, () => spec.fuzz(r)), ids, "fuzz", `fuzz seed ${spec.seed} (${spec.fuzzCount} inputs)`);
    }, 600_000);
  });
}
