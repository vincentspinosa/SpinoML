/** Profiling extensions (engines plan 5.9) vs pandas / scipy / statsmodels. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../../../src/dataset/types";
import {
  associationMatrix,
  classBalanceProfile,
  coMissingness,
  computeCorrelationMatrix,
  normalityTests,
  profileCategoricalColumn,
  profileNumericColumn,
  vifProfile,
} from "../../../../src/profiling";
import { pyRef, py } from "../../py-ref";
import { recordNear } from "../../validation-record";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s + 0.5) / 4294967296;
  };
}
const N = 70;
const r = rng(3);
const g = () => r() + r() + r() + r() - 2;
const A = Array.from({ length: N }, () => Math.round((Math.exp(g()) * 3 - 1) * 4) / 4);
const B = A.map((a) => a * 0.7 + g());
const C = Array.from({ length: N }, () => g() * 2);
const AOK = A.map((_, i) => i % 9 !== 2);
const COK = C.map((_, i) => i % 9 !== 2 && i % 13 !== 6);
const CAT = Array.from({ length: N }, (_, i) => (B[i]! > 1 ? "hi" : r() < 0.5 ? "mid" : "lo"));
const BIN = Array.from({ length: N }, () => (r() < 0.3 ? "yes" : "no"));

const fcol = (id: string, v: number[], ok?: boolean[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: ok ?? v.map(() => true) });
const scol = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });

const HEAD = py("preprocessing/profiling-ext/01.py");
const ref = <T,>(script: string): T => pyRef<T>(HEAD + script, { a: A.map((v, i) => (AOK[i] ? v : null)), b: B, c: C.map((v, i) => (COK[i] ? v : null)), cat: CAT, bin: BIN });

const near0 = (a: number | null, b: number | null, tol: number, msg = "") => {
  if (b === null) return expect(a, msg).toBeNull();
  expect(a, msg).not.toBeNull();
  expect(Math.abs(a! - b), `${msg}: ${a} vs ${b}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(b)));
};

const near = (...args: Parameters<typeof near0>) => {
  recordNear(import.meta.url, String(args[3] ?? ""), args[0] as never, args[1] as never, args[2]);
  return near0(...args);
};

describe("profiling extensions", () => {
  let ex: EngineExports;
  let ds: CanonicalDataset;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
    ds = await createDataset({ id: "p", rowCount: N, columns: [fcol("a", A, AOK), fcol("b", B), fcol("c", C, COK), scol("cat", CAT), scol("bin", BIN)] });
  });

  it("numeric and categorical column profiles = pandas", () => {
    const p = profileNumericColumn(ex, ds.columns[0]!);
    const e = ref<Record<string, number>>(
      py("preprocessing/profiling-ext/04.py"),
    );
    near(p.skewness, e.skew!, 1e-12, "skew");
    near(p.kurtosis, e.kurt!, 1e-12, "kurt");
    expect(p.uniqueCount).toBe(e.nu);
    expect(p.mode).toBe(e.mode);
    expect(p.modeCount).toBe(e.modec);
    near(p.cv, e.cv!, 1e-12, "cv");
    expect(p.zeroCount).toBe(e.z);
    near(p.zeroFraction, e.zf!, 1e-15, "zero fraction");
    const c = profileCategoricalColumn(ds.columns[3]!);
    const counts = new Map<string, number>();
    CAT.forEach((v) => counts.set(v, (counts.get(v) ?? 0) + 1));
    expect(c.uniqueCount).toBe(counts.size);
    expect(c.modeCount).toBe(Math.max(...counts.values()));
  });

  it("correlation matrix with Kendall and p-values = scipy (pairwise complete)", () => {
    for (const method of ["pearson", "spearman", "kendall"] as const) {
      const m = computeCorrelationMatrix(ex, ds, { method, columns: ["a", "b", "c"] });
      const fn = { pearson: "st.pearsonr", spearman: "st.spearmanr", kendall: "st.kendalltau" }[method];
      const e = ref<number[][]>(
        py("preprocessing/profiling-ext/02.py", { fn }),
      );
      [[0, 1], [0, 2], [1, 2]].forEach(([i, j], k) => {
        const cell = m.cells.find((c) => c.i === i && c.j === j)!;
        near(cell.value, e[k]![0]!, 1e-10, `${method} r ${i}${j}`);
        near(cell.pValue, e[k]![1]!, 1e-7, `${method} p ${i}${j}`);
      });
    }
  });

  it("mixed associations: Cramér's V, point-biserial, correlation ratio η with ANOVA p", () => {
    const cells = associationMatrix(ex, ds, { columns: ["b", "cat", "bin"] });
    const e = ref<Record<string, number[]>>(py("preprocessing/profiling-ext/03.py"));
    const get = (a: string, b: string) => cells.find((c) => (c.a === a && c.b === b) || (c.a === b && c.b === a))!;
    const cv = get("cat", "bin");
    expect(cv.method).toBe("cramers_v");
    near(cv.value, e.v![0]!, 1e-10, "V");
    near(cv.pValue, e.v![1]!, 1e-8, "V p");
    const pb = get("b", "bin");
    expect(pb.method).toBe("point_biserial");
    near(pb.value, e.pb![0]!, 1e-10, "r_pb");
    near(pb.pValue, e.pb![1]!, 1e-8, "r_pb p");
    const eta = get("b", "cat");
    expect(eta.method).toBe("correlation_ratio");
    near(eta.value, e.eta![0]!, 1e-10, "eta");
    near(eta.pValue, e.eta![1]!, 1e-8, "anova p");
  });

  it("VIF = statsmodels (with constant, complete rows); co-missingness = df.isna().corr()", () => {
    const v = vifProfile(ex, ds, ["a", "b", "c"]);
    const e = ref<number[]>(
      py("preprocessing/profiling-ext/05.py"),
    );
    v.vif.forEach((x, j) => near(x, e[j]!, 1e-9, `vif ${j}`));
    const cm = coMissingness(ex, ds);
    expect(cm.columns).toEqual(["a", "c"]);
    const e2 = ref<{ corr: number; both: number }>(py("preprocessing/profiling-ext/06.py"));
    near(cm.indicatorCorrelation[0]![1]!, e2.corr, 1e-12, "indicator corr");
    expect(cm.bothMissing[0]![1]).toBe(e2.both);
  });

  it("normality tests and class balance", () => {
    const n = normalityTests(ex, ds.columns[1]!);
    const e = ref<number[]>(py("preprocessing/profiling-ext/07.py"));
    near(n.shapiroWilk!.pValue, e[0]!, 1e-6, "shapiro");
    near(n.dagostinoK2!.pValue, e[1]!, 1e-8, "k2");
    near(n.jarqueBera!.pValue, e[2]!, 1e-8, "jb");
    expect(n.andersonDarling).not.toBeNull();
    const small = normalityTests(ex, { ...ds.columns[1]!, values: [1, 2], valid: [true, true] });
    expect(small.shapiroWilk).toBeNull();
    expect(small.notes.join(" ")).toMatch(/3 to 5000/);

    const cb = classBalanceProfile(ex, ds.columns[3]!);
    const e3 = ref<number[]>(py("preprocessing/profiling-ext/08.py"));
    near(cb.entropy, e3[0]!, 1e-12, "H");
    near(cb.normalizedEntropy, e3[1]!, 1e-12, "H norm");
    near(cb.imbalanceRatio, e3[2]!, 1e-12, "ratio");
    near(cb.majorityShare, e3[3]!, 1e-12, "majority");
  });
});
