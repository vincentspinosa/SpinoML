/**
 * Phase 5 operations through the executor, after a seeded split, vs
 * scikit-learn / pandas fitted on the SAME training rows.
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../../../src/dataset/types";
import { makeStep, newScript, runPipeline, type RunResult } from "../../../../src/pipeline";
import type { RoleMap } from "../../../../src/workspace/roles";
import { pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s + 0.5) / 4294967296;
  };
}

const N = 60;
const r = rng(99);
const g = () => r() + r() + r() + r() - 2;
const A = Array.from({ length: N }, () => g() * 3 + 1);
const B = Array.from({ length: N }, () => Math.exp(g()) * 4 + 0.1);
const C = Array.from({ length: N }, () => g() * 10 - 2);
const D = Array.from({ length: N }, () => r() * 5);
const AMISS = A.map((_, i) => i % 7 !== 3);
const CATS = ["red", "green", "blue"];
const CAT = Array.from({ length: N }, (_, i) => (i === 5 || i === 40 ? "rare" : CATS[Math.floor(r() * 3)]!));
const GRP = Array.from({ length: N }, (_, i) => `g${i % 4}`);
const Y = A.map((a, i) => 2 * a - 0.5 * C[i]! + g());

const fcol = (id: string, v: number[], valid?: boolean[]): ColumnData => ({
  meta: { id, name: id, storedType: "Float", identifierLike: false },
  values: v,
  valid: valid ?? v.map(() => true),
});
const scol = (id: string, v: string[]): ColumnData => ({
  meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] },
  values: v,
  valid: v.map(() => true),
});

let ds: CanonicalDataset;
const roles: RoleMap = { a: "feature", b: "feature", c: "feature", d: "feature", cat: "feature", grp: "feature", y: "target" };

async function run(ex: EngineExports, opId: string, cols: string[], params: Record<string, unknown> = {}): Promise<{ res: RunResult; train: boolean[] }> {
  const s = newScript("t");
  s.steps.push(makeStep("split_train_test", [], { test: 0.3, seed: 5 }));
  s.steps.push(makeStep(opId, cols, params));
  const res = await runPipeline(ex, ds, roles, s);
  const tr = new Set(res.partitions!.rowIds.train);
  return { res, train: ds.rowIds.map((id) => tr.has(id)) };
}

const col = (res: RunResult, name: string) => {
  const c = res.output.columns.find((x) => x.meta.name === name);
  if (!c) throw new Error(`no column ${name}: ${res.output.columns.map((x) => x.meta.name).join(",")}`);
  return (c.values as number[]).map((v, i) => (c.valid[i] ? v : null));
};

function close(got: (number | null)[], exp: (number | null)[], tol: number): void {
  expect(got.length).toBe(exp.length);
  got.forEach((v, i) => {
    const e = exp[i]!;
    if (e === null || (typeof e === "number" && Number.isNaN(e))) expect(v).toBeNull();
    else {
      expect(v).not.toBeNull();
      expect(Math.abs(v! - e)).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(e)));
    }
  });
}

const PY_HEAD = py("preprocessing/pipeline-ops/01.py");

function ref(script: string, train: boolean[]): Record<string, (number | null)[]> {
  return pyRef(PY_HEAD + script, {
    cols: { a: A.map((v, i) => (AMISS[i] ? v : null)), b: B, c: C, d: D, cat: CAT, grp: GRP, y: Y },
    train,
  });
}

describe("pipeline operations vs scikit-learn / pandas (fit on the training partition)", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
    ds = await createDataset({
      id: "t",
      rowCount: N,
      columns: [fcol("a", A, AMISS), fcol("b", B), fcol("c", C), fcol("d", D), scol("cat", CAT), scol("grp", GRP), fcol("y", Y)],
    });
  });

  it("scalers: standard (NaN-aware), min-max (range + clip), robust (10–90), max-abs, normalizer", async () => {
    const cases: Array<[string, string[], Record<string, unknown>, string]> = [
      ["scale_standard", ["a", "c"], {}, py("preprocessing/pipeline-ops/04.py")],
      ["scale_minmax", ["a", "c"], { low: -1, high: 2, clip: true }, py("preprocessing/pipeline-ops/05.py")],
      ["scale_robust", ["a", "c"], { quantileLow: 10, quantileHigh: 90 }, py("preprocessing/pipeline-ops/06.py")],
      ["scale_maxabs", ["a", "c"], {}, py("preprocessing/pipeline-ops/07.py")],
    ];
    for (const [op, cols, params, py] of cases) {
      const { res, train } = await run(ex, op, cols, params);
      const e = ref(`${py}\nout({"a": o[:,0], "c": o[:,1]})`, train);
      close(col(res, "a"), e.a!, 1e-12);
      close(col(res, "c"), e.c!, 1e-12);
    }
    for (const norm of ["l1", "l2", "max"]) {
      const { res, train } = await run(ex, "normalize_rows", ["b", "c", "d"], { norm });
      const e = ref(py("preprocessing/pipeline-ops/02.py", { v0: JSON.stringify(norm) }), train);
      for (const k of ["b", "c", "d"]) close(col(res, k), e[k]!, 1e-12);
    }
  });

  it("imputation (median + indicator, most frequent) and power / quantile transforms", async () => {
    let { res, train } = await run(ex, "impute_simple", ["a"], { strategy: "median", addIndicator: true });
    let e = ref(py("preprocessing/pipeline-ops/08.py"), train);
    close(col(res, "a"), e.a!, 1e-12);
    close(col(res, "a_missing"), e.m!, 0);

    ({ res, train } = await run(ex, "box_cox", ["b"], {}));
    e = ref(py("preprocessing/pipeline-ops/09.py"), train);
    close(col(res, "b"), e.b!, 1e-5);

    ({ res, train } = await run(ex, "yeo_johnson", ["c"], { standardize: false }));
    e = ref(py("preprocessing/pipeline-ops/10.py"), train);
    close(col(res, "c"), e.c!, 1e-5);

    ({ res, train } = await run(ex, "quantile_transform", ["c"], { output: "normal", nQuantiles: 20 }));
    e = ref(py("preprocessing/pipeline-ops/11.py"), train);
    close(col(res, "c"), e.c!, 1e-9);
  });

  it("binning (quantile, one-hot), one-hot (infrequent, unknown ignore), ordinal", async () => {
    let { res, train } = await run(ex, "binning", ["c"], { strategy: "quantile", nBins: 4, output: "onehot" });
    let e = ref(py("preprocessing/pipeline-ops/12.py"), train);
    for (let j = 0; j < 4; j++) close(col(res, `c_bin${j}`), e[`b${j}`]!, 0);

    ({ res, train } = await run(ex, "one_hot", ["cat"], { minFrequency: 3, handleUnknown: "ignore", missing: "ignore" }));
    e = ref(py("preprocessing/pipeline-ops/13.py"), train);
    const names = Object.keys(e);
    expect(res.output.columns.filter((c) => c.meta.name.startsWith("cat_")).map((c) => c.meta.name)).toEqual(
      names.map((n) => n.replace("infrequent_sklearn", "infrequent")),
    );
    for (const n of names) close(col(res, n.replace("infrequent_sklearn", "infrequent")), e[n]!, 0);

    ({ res, train } = await run(ex, "encode_ordinal", ["cat"], {}));
    e = ref(py("preprocessing/pipeline-ops/14.py"), train);
    // sklearn → NaN for a category absent from training; SpinoML "error" by default, so compare with handleUnknown=missing
    ({ res } = await run(ex, "encode_ordinal", ["cat"], { handleUnknown: "missing" }));
    close(col(res, "cat"), e.cat!, 0);
  });

  it("polynomial features (degree 3; interaction only) in scikit-learn order", async () => {
    let { res, train } = await run(ex, "polynomial_features", ["b", "c"], { degree: 3 });
    let e = ref(py("preprocessing/pipeline-ops/15.py"), train);
    const polyCols = res.output.columns.filter((c) => c.meta.id.startsWith("poly:"));
    expect(polyCols.map((c) => c.meta.name)).toEqual(["b^2", "b*c", "c^2", "b^3", "b^2*c", "b*c^2", "c^3"]);
    polyCols.forEach((c, j) => close(col(res, c.meta.name), e[`t${j + 2}`]!, 1e-12));
    ({ res, train } = await run(ex, "polynomial_features", ["b", "c", "d"], { degree: 3, interactionOnly: true }));
    e = ref(py("preprocessing/pipeline-ops/16.py"), train);
    const ia = res.output.columns.filter((c) => c.meta.id.startsWith("poly:"));
    expect(ia.map((c) => c.meta.name)).toEqual(["b*c", "b*d", "c*d", "b*c*d"]);
    ia.forEach((c, j) => close(col(res, c.meta.name), e[`t${j + 3}`]!, 1e-12));
  });

  it("selection: F-test scores and p-values, FDR, variance threshold (training rows only)", async () => {
    const { res, train } = await run(ex, "select_univariate", ["b", "c", "d"], { score: "f_regression", mode: "fdr", alpha: 0.05 });
    const e = ref(py("preprocessing/pipeline-ops/17.py"), train);
    const st = res.record.steps[1]!.fittedState as { scores: Record<string, number>; pValues: Record<string, number>; dropped: string[] };
    close(["b", "c", "d"].map((k) => st.scores[k]!), e.F!, 1e-9);
    close(["b", "c", "d"].map((k) => st.pValues[k]!), e.p!, 1e-9);
    expect(st.dropped).toEqual(["b", "c", "d"].filter((_, j) => e.k![j] === 0));
    const vt = await run(ex, "variance_threshold", ["b", "c", "d"], { threshold: 5 });
    const ev = ref(py("preprocessing/pipeline-ops/18.py"), vt.train);
    expect((vt.res.record.steps[1]!.fittedState as { dropped: string[] }).dropped).toEqual(["b", "c", "d"].filter((_, j) => ev.k![j] === 0));
  });

  it("window operations = pandas (lead, pct_change, grouped rolling closed=left, cumulative mean)", async () => {
    const cases: Array<[string, Record<string, unknown>, string, string]> = [
      ["lag", { periods: -2 }, "c_lead2", "df['c'].shift(-2)"],
      ["diff", { periods: 1, mode: "pct_change" }, "c_pct1", "df['c'].pct_change(1, fill_method=None)"],
      ["rolling", { window: 3, stat: "mean", minPeriods: 2, closed: "left", groupBy: "grp" }, "c_roll3_mean_prev", "df.groupby('grp')['c'].transform(lambda s: s.rolling(3, min_periods=2, closed='left').mean())"],
      ["rolling", { window: 4, stat: "std" }, "c_roll4_std", "df['c'].rolling(4).std()"],
      ["cumulative", { stat: "mean", groupBy: "grp" }, "c_cummean", "df.groupby('grp')['c'].transform(lambda s: s.expanding().mean())"],
    ];
    for (const [op, params, name, expr] of cases) {
      const { res, train } = await run(ex, op, ["c"], params);
      const e = ref(py("preprocessing/pipeline-ops/03.py", { expr }), train);
      close(col(res, name), e.v!, 1e-9);
    }
  });

  it("outliers: IQR cap with bounds from the training rows (pandas type-7 quantiles)", async () => {
    const { res, train } = await run(ex, "outliers", ["c"], { method: "iqr", iqrMultiplier: 0.5, action: "cap" });
    const e = ref(py("preprocessing/pipeline-ops/19.py"), train);
    close(col(res, "c"), e.c!, 1e-12);
  });
});
