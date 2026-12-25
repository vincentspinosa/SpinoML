/**
 * The 3 anomaly metrics, through evaluateMetrics, against sklearn.metrics / NumPy
 * (Proving scientific accuracy §3.6). Scores are computed deterministically from the hashed
 * "anomaly" corpus file (several scorings, ties included) and sent to both sides.
 */
import { beforeAll, describe, it } from "vitest";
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
const METRICS = ["anomaly_roc_auc", "anomaly_average_precision", "outlier_share"];
const TOL = 1e-12;
let ex: EngineExports;

beforeAll(async () => {
  const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!s.ok) throw new Error(s.causes.join("; "));
  ex = s.exports;
});

interface Case { name: string; yTrue: number[]; yPred: number[]; scores: number[] }

function spino(c: Case): Record<string, number | null> {
  const r = evaluateMetrics(ex, { task: "anomaly", yTrue: c.yTrue, yPred: c.yPred, scores: c.scores }, { ids: METRICS, ci: false, details: false });
  return Object.fromEntries(METRICS.map((id) => [id, r.metrics.find((m) => m.id === id)?.value ?? null]));
}

/** −1 (outlier) for the `share` highest scores, 1 otherwise (ties broken by row order). */
const flagTop = (s: number[], share: number) => {
  const order = s.map((v, i) => [v, i] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  const top = new Set(order.slice(0, Math.round(share * s.length)).map((x) => x[1]));
  return s.map((_, i) => (top.has(i) ? -1 : 1));
};

function check(cases: Case[], kind: "parity" | "edge" | "fuzz", fuzzName?: string): void {
  const ref = runReference<{ results: Array<Record<string, number | null>> }>("predictions/anomaly_metrics.py", { cases });
  const got = cases.map(spino);
  for (const id of METRICS) {
    if (kind === "fuzz") expectParity(import.meta.url, { area: "metric", id, kind, case: fuzzName!, actual: got.map((g) => g[id]!), expected: ref.results.map((r) => r[id]!), tol: TOL });
    else cases.forEach((c, i) => expectParity(import.meta.url, { area: "metric", id, kind, case: c.name, corpus: "anomaly", actual: got[i]![id], expected: ref.results[i]![id], tol: TOL }));
  }
}

describe("anomaly metrics vs sklearn.metrics", () => {
  const t = loadCorpus("anomaly");
  const X = t.matrix();
  const y = t.numeric("outlier").map((v) => v!);
  const norm = X.map((r) => Math.sqrt(r.reduce((s, v) => s + v * v, 0)));
  const scorings: Array<[string, number[]]> = [
    ["euclidean norm", norm],
    ["max |feature|", X.map((r) => Math.max(...r.map(Math.abs)))],
    ["first feature", X.map((r) => r[0]!)],
    ["rounded norm (many ties)", norm.map((v) => Math.round(v))],
    ["reversed norm (worst)", norm.map((v) => -v)],
    ["norm + noise", norm.map((v, i) => v + Math.sin(i * 12.9898) * 0.8)],
  ];

  it("corpus scorings × flagged shares", () => {
    const cases: Case[] = [];
    for (const [name, s] of scorings) for (const share of [0.05, 0.1]) cases.push({ name: `${name}, top ${share * 100} % flagged`, yTrue: y, yPred: flagTop(s, share), scores: s });
    check(cases, "parity");
  });

  it("edge cases: one class only, constant scores, every row flagged", () => {
    check(
      [
        { name: "no outlier in the truth", yTrue: y.map(() => 0), yPred: flagTop(norm, 0.05), scores: norm },
        { name: "constant scores", yTrue: y, yPred: y.map(() => 1), scores: y.map(() => 1) },
        { name: "every row flagged", yTrue: y, yPred: y.map(() => -1), scores: norm },
      ],
      "edge",
    );
  });

  it("differential fuzzing: 200 random inputs", () => {
    const r = seeded(2718);
    const cases: Case[] = [];
    for (let k = 0; k < 200; k++) {
      const n = 4 + Math.floor(r() * 80);
      const yTrue = Array.from({ length: n }, (_, i) => (i < 2 ? i : r() < 0.2 ? 1 : 0));
      const scores = yTrue.map((v) => Math.round((r() + v * r()) * (r() < 0.3 ? 4 : 1000)) / 7);
      cases.push({ name: `fuzz ${k}`, yTrue, yPred: flagTop(scores, r() * 0.5), scores });
    }
    check(cases, "fuzz", "fuzz seed 2718 (200 inputs)");
  });
});
