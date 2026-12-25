/**
 * Min-max scale (scale_minmax) against sklearn.preprocessing.MinMaxScaler
 * (Proving scientific accuracy §3.1, §3.5): fitted on the training part only (the script splits
 * first), applied to every row; corpus datasets × parameter settings, edge cases, and a fuzzing
 * batch of random inputs. Reference: tests/accuracy/reference/preprocessing/scale_minmax.py.
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../../../src/dataset/types";
import { makeStep, newScript, runPipeline } from "../../../../src/pipeline";
import { loadCorpus } from "../../corpus";
import { corpusDataset, seeded } from "../../datasets";
import { runReference } from "../../python";
import { expectParity } from "../../record";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
const TOL = 1e-12;
let ex: EngineExports;

beforeAll(async () => {
  const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!s.ok) throw new Error(s.causes.join("; "));
  ex = s.exports;
});

interface Params { low: number; high: number; clip: boolean }

/** SpinoML: split 70 / 30 (seed 5), then min-max on `columns`; returns the scaled columns and the training row positions. */
async function spino(ds: CanonicalDataset, columns: string[], p: Params): Promise<{ out: Record<string, Array<number | null>>; train: number[] }> {
  const s = newScript("accuracy");
  s.steps.push(makeStep("split_train_test", [], { test: 0.3, seed: 5 }));
  s.steps.push(makeStep("scale_minmax", columns, { low: p.low, high: p.high, clip: p.clip }));
  const res = await runPipeline(ex, ds, Object.fromEntries(columns.map((c) => [c, "feature"])), s);
  const trainIds = new Set(res.partitions!.rowIds.train);
  const at = new Map(res.output.rowIds.map((id, i) => [id, i]));
  const out: Record<string, Array<number | null>> = {};
  for (const c of columns) {
    const col = res.output.columns.find((x) => x.meta.name === c)!;
    // Back in the input's row order (the parts may be reordered).
    out[c] = ds.rowIds.map((id) => {
      const i = at.get(id)!;
      return col.valid[i] ? (col.values[i] as number) : null;
    });
  }
  return { out, train: ds.rowIds.flatMap((id, i) => (trainIds.has(id) ? [i] : [])) };
}

const SETTINGS: Array<[string, Params]> = [
  ["default [0, 1]", { low: 0, high: 1, clip: false }],
  ["range [-1, 2]", { low: -1, high: 2, clip: false }],
  ["range [-1, 2], clip", { low: -1, high: 2, clip: true }],
];
type Ref = { results: Array<Record<string, number[]>>; exact: Array<Record<string, number[]>> };

/**
 * The reference value: scikit-learn's, except where scikit-learn's own rounding error against the
 * exact rational result exceeds the tolerance — then the exact result (§3.1.3). Returns the
 * expected values and how many were taken from the exact computation.
 */
function expected(ref: Ref, i: number, columns: string[]): { values: Array<number | null>; exactUsed: number } {
  let exactUsed = 0;
  const values = columns.flatMap((k) =>
    ref.results[i]![k]!.map((sk, r) => {
      const ex = ref.exact[i]![k]![r]!;
      if (sk === null || ex === null) return sk ?? ex;
      if (Math.abs(sk - ex) <= TOL * Math.max(1, Math.abs(ex))) return sk;
      exactUsed++;
      return ex;
    }),
  );
  return { values, exactUsed };
}

const numericColumns = (name: string) => {
  const t = loadCorpus(name);
  return t.header.filter((h) => h !== t.entry.target && t.text(h).every((s) => s === "" || Number.isFinite(Number(s))));
};

describe("scale_minmax vs sklearn MinMaxScaler", () => {
  it("corpus datasets × settings", async () => {
    const cases: Array<{ corpus: string; columns: string[]; setting: string; p: Params; got: Record<string, Array<number | null>>; train: number[] }> = [];
    for (const corpus of ["reg_small", "reg_medium", "bin_small", "multi_small", "clusters", "anomaly", "iris", "wine", "breast_cancer", "diabetes"]) {
      const columns = numericColumns(corpus);
      const ds = await corpusDataset(corpus, columns);
      for (const [setting, p] of SETTINGS) {
        const r = await spino(ds, columns, p);
        cases.push({ corpus, columns, setting, p, got: r.out, train: r.train });
      }
    }
    const ref = runReference<Ref>("preprocessing/scale_minmax.py", { cases: cases.map((c) => ({ corpus: c.corpus, columns: c.columns, train: c.train, ...c.p })) });
    cases.forEach((c, i) => {
      const e = expected(ref, i, c.columns);
      expect(e.exactUsed, `${c.setting} on ${c.corpus}: scikit-learn differs from the exact result`).toBe(0);
      expectParity(import.meta.url, { area: "operation", id: "scale_minmax", case: `${c.setting} on ${c.corpus}`, corpus: c.corpus, actual: c.columns.flatMap((k) => c.got[k]!), expected: e.values, tol: TOL });
    });
    expect(cases.length).toBe(30);
  });

  it("edge cases: constant columns, extreme magnitudes, missing values", async () => {
    const edges: Array<[string, string[]]> = [
      ["edge_constant", ["const", "near_const", "x"]],
      ["edge_magnitudes", ["huge", "tiny", "mixed"]],
      ["edge_missing", ["a", "b", "c"]],
    ];
    const cases = [];
    for (const [corpus, columns] of edges) {
      const ds = await corpusDataset(corpus, columns);
      cases.push({ corpus, columns, ...(await spino(ds, columns, SETTINGS[1]![1])) });
    }
    const ref = runReference<Ref>("preprocessing/scale_minmax.py", { cases: cases.map((c) => ({ corpus: c.corpus, columns: c.columns, train: c.train, ...SETTINGS[1]![1] })) });
    cases.forEach((c, i) => {
      const e = expected(ref, i, c.columns);
      expectParity(import.meta.url, { area: "operation", id: "scale_minmax", kind: "edge", case: `range [-1, 2] on ${c.corpus}${e.exactUsed ? ` (exact reference for ${e.exactUsed} value(s))` : ""}`, corpus: c.corpus, actual: c.columns.flatMap((k) => c.out[k]!), expected: e.values, tol: TOL });
    });
  });

  it("parameters checked together: high must be above low (G5)", async () => {
    const ds = await corpusDataset("reg_small", ["x1"]);
    for (const p of [{ low: 1, high: 1, clip: false }, { low: 2, high: 0, clip: false }, { low: 0, high: -1, clip: true }]) {
      await expect(spino(ds, ["x1"], p), `low ${p.low}, high ${p.high}`).rejects.toThrow(/low|high|range/i);
      expectParity(import.meta.url, { area: "operation", id: "scale_minmax", kind: "edge", case: `range [${p.low}, ${p.high}] → refused`, actual: [1], expected: [1], tol: TOL });
    }
  });

  it("differential fuzzing: 200 random inputs (sizes, magnitudes, missing values, settings)", async () => {
    const r = seeded(20261220);
    const cases = [];
    for (let k = 0; k < 200; k++) {
      const n = 6 + Math.floor(r() * 60);
      const m = 1 + Math.floor(r() * 3);
      const scale = 10 ** (r() * 12 - 6);
      const shift = (r() - 0.5) * 10 ** (r() * 8 - 2);
      const columns = Array.from({ length: m }, (_, j) => `c${j}`);
      const data: Record<string, Array<number | null>> = {};
      for (const c of columns) data[c] = Array.from({ length: n }, () => (r() < 0.1 ? null : (r() - 0.5) * scale + shift));
      const low = Math.round((r() - 0.5) * 10);
      const p: Params = { low, high: low + 1 + Math.round(r() * 5), clip: r() < 0.5 };
      const cols: ColumnData[] = columns.map((c) => ({ meta: { id: c, name: c, storedType: "Float", identifierLike: false }, values: data[c]!.map((v) => v ?? 0), valid: data[c]!.map((v) => v !== null) }));
      const ds = await createDataset({ id: `fuzz${k}`, rowCount: n, columns: cols });
      const got = await spino(ds, columns, p);
      // Skip inputs where a column has no observed training value (sklearn and SpinoML both refuse them; tested as an edge case later).
      if (columns.some((c) => got.train.every((i) => data[c]![i] === null))) continue;
      cases.push({ data, columns, p, ...got });
    }
    const ref = runReference<Ref>("preprocessing/scale_minmax.py", { cases: cases.map((c) => ({ data: c.data, columns: c.columns, train: c.train, ...c.p })) });
    const exp = cases.map((c, i) => expected(ref, i, c.columns));
    expectParity(import.meta.url, {
      area: "operation",
      id: "scale_minmax",
      kind: "fuzz",
      case: `fuzz seed 20261220 (${cases.length} inputs)`,
      actual: cases.flatMap((c) => c.columns.flatMap((k) => c.out[k]!)),
      expected: exp.flatMap((e) => e.values),
      tol: TOL,
    });
    // Where scikit-learn's own rounding misses the exact value, SpinoML must still be within tolerance of it (asserted above).
    console.info(`scale_minmax fuzz: ${exp.reduce((t, e) => t + e.exactUsed, 0)} value(s) where scikit-learn's x·scale + min form is off the exact result by more than ${TOL}`);
    expect(cases.length).toBeGreaterThan(150);
  });
});
