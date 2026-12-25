/**
 * Harness for the algorithm suites (Proving scientific accuracy §3.3, A1): fit an algorithm on the training
 * rows (a seeded 70 / 30 permutation, or every row), predict every row, and compare the outputs the case
 * names with reference/models/algos.py (scikit-learn, or an exact / convex counterpart):
 * - predictions (regression values, class ids, anomaly labels), proba, decision, scores, components;
 * - labels: cluster labels renumbered by order of first appearance (noise stays −1), with the mixture
 *   probabilities' columns permuted the same way.
 * Class ids are the indexes of the sorted class labels (scikit-learn's classes_ order).
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../src/engine/load";
import type { EngineExports } from "../../../src/engine/types";
import { getAlgorithm, resolveAlgorithmParams, type ResolvedTask } from "../../../src/models/registry";
import "../../../src/models/specs";
import { loadCorpus } from "../corpus";
import { seeded } from "../datasets";
import { runReference } from "../python";
import { expectParity } from "../record";

export type Output = "predictions" | "proba" | "decision" | "scores" | "components" | "labels";
export interface ModelCase {
  name: string;
  corpus?: string;
  /** Inline data: column name → numbers (or class labels for the target). */
  data?: Record<string, (number | string)[]>;
  features?: string[];
  target?: string;
  task: ResolvedTask;
  params: Record<string, unknown>;
  /** Fit on a seeded 70 % of the rows (seed below), predict all; default: fit and predict every row. */
  split?: boolean;
  compare: Output[];
  tol?: number;
  /** Rows of the comparison (default: all); "test" / "train" = rows outside / inside the training part. */
  rows?: "test" | "train";
  /** Random sample weights in [0.5, 2) (seeded, per row): weighted impurity gains essentially never tie. */
  weighted?: boolean;
  /**
   * Tie-prone fits (e.g. the absolute-error criterion: equal gains are common): scikit-learn breaks ties by
   * a random feature order drawn from random_state, so each random_state in 0..anySeed−1 gives one of its
   * legitimate trees. The reference returns the first whose outputs equal SpinoML's within the tolerance
   * (else random_state 0): an exact match on every row says SpinoML made a choice scikit-learn makes.
   */
  anySeed?: number;
  /** SpinoML must refuse this input with a message matching this pattern (scikit-learn raises too, or the input has no meaning); nothing is compared. */
  refuse?: RegExp;
}

export function rowWeights(n: number): number[] {
  const r = seeded(99);
  return Array.from({ length: n }, () => 0.5 + 1.5 * r());
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
let ex: EngineExports;
async function engine(): Promise<EngineExports> {
  if (ex) return ex;
  const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!s.ok) throw new Error(s.causes.join("; "));
  return (ex = s.exports);
}

export function corpusTable(name: string): Record<string, (number | string)[]> {
  const t = loadCorpus(name);
  const out: Record<string, (number | string)[]> = {};
  t.header.forEach((h, j) => {
    const raw = t.cells.map((r) => r[j]!);
    out[h] = raw.every((s) => s !== "" && Number.isFinite(Number(s))) ? raw.map(Number) : raw;
  });
  return out;
}

export function trainRows(n: number, split?: boolean): number[] {
  if (!split) return Array.from({ length: n }, (_, i) => i);
  const r = seeded(70);
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [idx[i], idx[j]] = [idx[j]!, idx[i]!];
  }
  return idx.slice(0, Math.round(0.7 * n)).sort((a, b) => a - b);
}

/** Renumber cluster labels by first appearance (−1 kept); returns the new labels and the old → new map. */
export function canonical(labels: number[]): { labels: number[]; map: Map<number, number> } {
  const map = new Map<number, number>();
  for (const l of labels) if (l >= 0 && !map.has(l)) map.set(l, map.size);
  return { labels: labels.map((l) => (l < 0 ? l : map.get(l)!)), map };
}

interface Prepared { X: number[][]; y: (number | string)[] | null; train: number[]; features: string[] }

function prepare(c: ModelCase): Prepared {
  const d = c.data ?? corpusTable(c.corpus!);
  const names = Object.keys(d);
  const target = c.target ?? (c.task === "clustering" || c.task === "anomaly" || c.task === "decomposition" ? undefined : names.at(-1));
  const features = c.features ?? names.filter((n) => n !== target && !(c.task === "anomaly" && n === "outlier") && !(c.task === "clustering" && n === "cluster"));
  const n = d[features[0]!]!.length;
  return { X: Array.from({ length: n }, (_, i) => features.map((f) => d[f]![i] as number)), y: target ? d[target]! : null, train: trainRows(n, c.split), features };
}

async function spino(id: string, c: ModelCase, p: Prepared): Promise<Record<string, number[]>> {
  const e = await engine();
  const spec = getAlgorithm(id);
  const classify = c.task === "binary" || c.task === "multiclass";
  const classes = classify ? [...new Set(p.y!)].sort((a, b) => (typeof a === "number" && typeof b === "number" ? a - b : String(a) < String(b) ? -1 : 1)) : [];
  const yy = p.y ? (classify ? p.y.map((v) => classes.indexOf(v)) : (p.y as number[])) : undefined;
  const w = c.weighted ? rowWeights(p.X.length) : null;
  const fit = spec.fit(e, { X: p.train.flatMap((i) => p.X[i]!), nFeatures: p.features.length, nRows: p.train.length, ...(w ? { sampleWeights: p.train.map((i) => w[i]!) } : {}), ...(yy ? { y: p.train.map((i) => yy[i]!) } : {}), ...(classify ? { nClasses: classes.length } : {}), task: c.task, featureNames: p.features }, c.params as never);
  // Algorithms that predict new rows are asked for every row; the others (DBSCAN, agglomerative) give the training rows.
  const out = spec.supports.predictsNewData ? spec.predict(e, fit.state, p.X.flat()) : fit.trainOutput!;
  const res: Record<string, number[]> = {};
  for (const k of c.compare) {
    if (k === "labels") {
      const can = canonical(out.predictions);
      res.labels = can.labels;
      if (out.proba && out.width) {
        const w = out.width;
        const perm = Array.from({ length: w }, (_, j) => j).sort((a, b) => (can.map.get(a) ?? w + a) - (can.map.get(b) ?? w + b));
        res.labelProba = out.proba.flatMap((_, i) => (i % w === 0 ? perm.map((j) => out.proba![i + j]!) : [])).flat();
      }
    } else {
      const v = (out as unknown as Record<string, number[] | undefined>)[k];
      if (!v) throw new Error(`${id}: no ${k} output`);
      res[k] = v;
    }
  }
  return res;
}

export function modelSuite(spec: { id: string; reference: string; tol?: number; corpus: ModelCase[]; edge: ModelCase[]; fuzz?: { seed: number; count: number; make: (r: () => number) => ModelCase } }): void {
  const url = new URL(`./${spec.id}.test.ts`, import.meta.url).href;
  const tol = spec.tol ?? 1e-9;
  const batch = async (all: ModelCase[], kind: "parity" | "edge" | "fuzz", fuzzName?: string) => {
    for (const c of all.filter((x) => x.refuse)) {
      await expect((async () => { resolveAlgorithmParams(getAlgorithm(spec.id), c.params as never); return spino(spec.id, c, prepare(c)); })(), `${spec.id} — ${c.name}: must be refused`).rejects.toThrow(c.refuse!);
      expectParity(url, { area: "algorithm", id: spec.id, kind, case: c.name, actual: [1], expected: [1], tol });
    }
    const cases = all.filter((x) => !x.refuse);
    if (!cases.length) return;
    const prep = cases.map(prepare);
    const got: Record<string, number[]>[] = [];
    for (let i = 0; i < cases.length; i++) got.push(await spino(spec.id, cases[i]!, prep[i]!));
    const ref = runReference<{ results: Array<Record<string, number[]> | { error: string }> }>("models/algos.py", {
      cases: cases.map((c, i) => ({ id: spec.id, task: c.task, params: c.params, X: prep[i]!.X, y: prep[i]!.y, train: prep[i]!.train, compare: c.compare, weights: c.weighted ? rowWeights(prep[i]!.X.length) : null, anySeed: c.anySeed ?? 0, spino: c.anySeed ? got[i] : null, tol: c.tol ?? tol })),
    });
    const pairs = cases.map((c, i) => {
      const r = ref.results[i]!;
      if ("error" in r) throw new Error(`reference failed on ${c.name}: ${r.error}`);
      const tr = new Set(prep[i]!.train);
      const n = prep[i]!.X.length;
      const pick = (k: string, v: number[]) => {
        if (!c.rows) return v;
        const w = v.length / n;
        return v.filter((_, q) => tr.has(Math.floor(q / w)) === (c.rows === "train"));
      };
      const keys = Object.keys(got[i]!).sort();
      return { c, actual: keys.flatMap((k) => pick(k, got[i]![k]!)), expected: keys.flatMap((k) => pick(k, r[k] ?? [])) };
    });
    if (kind === "fuzz") expectParity(url, { area: "algorithm", id: spec.id, kind, case: fuzzName!, actual: pairs.flatMap((p) => p.actual), expected: pairs.flatMap((p) => p.expected), tol });
    else for (const p of pairs) expectParity(url, { area: "algorithm", id: spec.id, kind, case: p.c.name, ...(p.c.corpus ? { corpus: p.c.corpus } : {}), actual: p.actual, expected: p.expected, tol: p.c.tol ?? tol });
  };
  describe(`${spec.id} vs ${spec.reference}`, () => {
    beforeAll(async () => void (await engine()));
    it("corpus cases", async () => batch(spec.corpus, "parity"), 600_000);
    it("edge cases", async () => batch(spec.edge, "edge"), 600_000);
    if (spec.fuzz) {
      const fz = spec.fuzz;
      it(`differential fuzzing (${fz.count} inputs)`, async () => {
        const r = seeded(fz.seed);
        await batch(Array.from({ length: fz.count }, () => fz.make(r)), "fuzz", `fuzz seed ${fz.seed} (${fz.count} inputs)`);
      }, 600_000);
    }
  });
}
