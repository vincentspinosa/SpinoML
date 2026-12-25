/**
 * Phase 5 part 2 operations through the executor, after a seeded split, vs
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

const N = 80;
const r = rng(7);
const g = () => r() + r() + r() + r() - 2;
const A = Array.from({ length: N }, () => g() * 3 + 1);
const B = Array.from({ length: N }, (_, i) => A[i]! * 0.8 + g() * 2);
const C = Array.from({ length: N }, () => g() * 10 - 2);
const D = Array.from({ length: N }, () => r() * 5);
const T = Array.from({ length: N }, () => Math.floor(r() * 6)); // ties for rank
const AMISS = A.map((_, i) => i % 7 !== 3);
const CMISS = C.map((_, i) => i % 11 !== 5);
const CATS = ["red", "green", "blue", "teal"];
const CAT = Array.from({ length: N }, () => CATS[Math.floor(r() * 4)]!);
const GRP = Array.from({ length: N }, (_, i) => `g${i % 4}`);
const Y = A.map((a, i) => 2 * a - 0.3 * C[i]! + (CAT[i] === "red" ? 3 : 0) + g());
const CLS = Y.map((y) => (y > 2 ? "hi" : "lo"));
const DATES = Array.from({ length: N }, () => Date.UTC(2018, 0, 1) + Math.floor(r() * 2600) * 86_400_000 + Math.floor(r() * 86_400) * 1000);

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
let dsCls: CanonicalDataset;
const roles: RoleMap = { a: "feature", b: "feature", c: "feature", d: "feature", t: "feature", cat: "feature", grp: "feature", when: "feature", y: "target" };
const rolesCls: RoleMap = { ...roles, y: "feature", cls: "target" };

async function run(ex: EngineExports, opId: string, cols: string[], params: Record<string, unknown> = {}, cls = false): Promise<{ res: RunResult; train: boolean[] }> {
  const s = newScript("t");
  s.steps.push(makeStep("split_train_test", [], { test: 0.3, seed: 5 }));
  s.steps.push(makeStep(opId, cols, params));
  const input = cls ? dsCls : ds;
  const res = await runPipeline(ex, input, cls ? rolesCls : roles, s);
  const tr = new Set(res.partitions!.rowIds.train);
  return { res, train: input.rowIds.map((id) => tr.has(id)) };
}

const col = (res: RunResult, name: string) => {
  const c = res.output.columns.find((x) => x.meta.name === name);
  if (!c) throw new Error(`no column ${name}: ${res.output.columns.map((x) => x.meta.name).join(",")}`);
  return (c.values as Array<number | bigint>).map((v, i) => (c.valid[i] ? Number(v) : null));
};

function close(got: (number | null)[], exp: (number | null)[], tol: number): void {
  expect(got.length).toBe(exp.length);
  got.forEach((v, i) => {
    const e = exp[i]!;
    if (e === null || (typeof e === "number" && Number.isNaN(e))) expect(v, `row ${i}`).toBeNull();
    else {
      expect(v, `row ${i}`).not.toBeNull();
      expect(Math.abs(v! - e), `row ${i}: ${v} vs ${e}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(e)));
    }
  });
}

const PY_HEAD = py("preprocessing/pipeline-ops2/01.py");

function ref(script: string, train: boolean[]): Record<string, (number | null)[]> {
  return pyRef(PY_HEAD + script, {
    cols: { a: A.map((v, i) => (AMISS[i] ? v : null)), b: B, c: C.map((v, i) => (CMISS[i] ? v : null)), d: D, t: T, cat: CAT, grp: GRP, y: Y, cls: CLS },
    dates: DATES,
    train,
  });
}

describe("pipeline operations part 2 vs scikit-learn / pandas", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
    const when: ColumnData = {
      meta: { id: "when", name: "when", storedType: "Datetime", identifierLike: false },
      values: DATES.map((t) => ({ epochMs: t, offsetMinutes: null, naive: true })),
      valid: DATES.map(() => true),
    };
    const base = [fcol("a", A, AMISS), fcol("b", B), fcol("c", C, CMISS), fcol("d", D), fcol("t", T), scol("cat", CAT), scol("grp", GRP), when, fcol("y", Y)];
    ds = await createDataset({ id: "t", rowCount: N, columns: base });
    dsCls = await createDataset({ id: "t", rowCount: N, columns: [...base, scol("cls", CLS)] });
  });

  it("KNN imputation (uniform and distance weights) = KNNImputer", async () => {
    for (const weights of ["uniform", "distance"]) {
      const { res, train } = await run(ex, "impute_knn", ["a", "b", "c"], { k: 4, weights });
      const e = ref(py("preprocessing/pipeline-ops2/02.py", { v0: JSON.stringify(weights) }), train);
      close(col(res, "a"), e.a!, 1e-10);
      close(col(res, "c"), e.c!, 1e-10);
    }
  });

  it("iterative imputation = IterativeImputer(Ridge(alpha), tol=0)", async () => {
    const { res, train } = await run(ex, "impute_iterative", ["a", "b", "c", "d"], { maxIter: 5, alpha: 0.5 });
    const e = ref(
      py("preprocessing/pipeline-ops2/06.py") +
        py("preprocessing/pipeline-ops2/07.py"),
      train,
    );
    close(col(res, "a"), e.a!, 1e-8);
    close(col(res, "c"), e.c!, 1e-8);
  });

  it("group imputation = training group means mapped by pandas", async () => {
    const { res, train } = await run(ex, "impute_group", ["a"], { groupBy: "grp", strategy: "mean" });
    const e = ref(py("preprocessing/pipeline-ops2/08.py"), train);
    close(col(res, "a"), e.a!, 1e-12);
  });

  it("multivariate outliers: Mahalanobis = EmpiricalCovariance, LOF = LocalOutlierFactor (fit and novelty)", async () => {
    let { res, train } = await run(ex, "outliers_multivariate", ["b", "d", "y"], { method: "mahalanobis", output: "score" });
    let e = ref(py("preprocessing/pipeline-ops2/09.py"), train);
    close(col(res, "outlier_score"), e.s!, 1e-9);

    ({ res, train } = await run(ex, "outliers_multivariate", ["b", "d", "y"], { method: "lof", nNeighbors: 10, output: "score" }));
    e = ref(
      py("preprocessing/pipeline-ops2/10.py"),
      train,
    );
    close(col(res, "outlier_score"), e.s!, 1e-9);
  });

  it("target encoding: test rows = TargetEncoder.encodings_, training rows out-of-fold", async () => {
    for (const smooth of [null, 10]) {
      const { res, train } = await run(ex, "target_encode", ["cat"], { smooth });
      const e = ref(
        py("preprocessing/pipeline-ops2/03.py", { v0: smooth === null ? "'auto'" : smooth }),
        train,
      );
      const got = col(res, "cat");
      close(got.filter((_, i) => !train[i]), e.e!.filter((_, i) => !train[i]), 1e-10);
      // Out-of-fold: training values differ from the full-fit encoding for most rows.
      const same = got.filter((v, i) => train[i] && Math.abs(v! - e.e![i]!) < 1e-12).length;
      expect(same).toBeLessThan(train.filter(Boolean).length / 4);
    }
  });

  it("rank methods and pct = pandas; rolling median / var = pandas", async () => {
    for (const method of ["average", "min", "max", "first", "dense"]) {
      for (const pct of [false, true]) {
        const { res, train } = await run(ex, "rank", ["t", "a"], { method, pct });
        const e = ref(py("preprocessing/pipeline-ops2/04.py", { v0: JSON.stringify(method), v1: pct ? "True" : "False" }), train);
        close(col(res, "t"), e.t!, 1e-12);
        close(col(res, "a"), e.a!, 1e-12);
      }
    }
    for (const stat of ["median", "var"]) {
      const { res, train } = await run(ex, "rolling", ["c"], { window: 5, minPeriods: 2, stat });
      const name = res.output.columns.find((x) => x.meta.name.includes("roll5"))!.meta.name;
      const e = ref(py("preprocessing/pipeline-ops2/05.py", { stat }), train);
      close(col(res, name), e.r!, 1e-10);
    }
  });

  it("feature selection: chi² and mutual information scores = sklearn", async () => {
    // b has negative values: χ² refuses them.
    await expect(run(ex, "select_univariate", ["b", "d"], { score: "chi2", mode: "k_best", k: 1 }, true)).rejects.toThrow(/non-negative/);
    let { res, train } = await run(ex, "select_univariate", ["d", "t"], { score: "chi2", mode: "k_best", k: 1 }, true);
    let st = res.record.steps[1]!.fittedState as { scores: Record<string, number>; pValues: Record<string, number> };
    let e = ref(py("preprocessing/pipeline-ops2/11.py"), train);
    close([st.scores.d!, st.scores.t!], e.s!, 1e-10);
    close([st.pValues.d!, st.pValues.t!], e.p!, 1e-9);

    ({ res, train } = await run(ex, "select_univariate", ["b", "d"], { score: "mutual_info_regression", mode: "k_best", k: 1, nNeighbors: 3 }));
    st = res.record.steps[1]!.fittedState as typeof st;
    e = ref(py("preprocessing/pipeline-ops2/12.py"), train);
    close([st.scores.b!, st.scores.d!], e.s!, 1e-6);

    ({ res, train } = await run(ex, "select_univariate", ["b", "d", "y"], { score: "mutual_info_classif", mode: "k_best", k: 1, nNeighbors: 3 }, true));
    st = res.record.steps[1]!.fittedState as typeof st;
    e = ref(py("preprocessing/pipeline-ops2/13.py"), train);
    close([st.scores.b!, st.scores.d!, st.scores.y!], e.s!, 1e-6);
  });

  it("row aggregates, vector operations and PCA features", async () => {
    let { res, train } = await run(ex, "row_aggregate", ["a", "c", "d"], { stats: ["sum", "mean", "std", "min", "max", "count"] });
    let e = ref(
      py("preprocessing/pipeline-ops2/14.py"),
      train,
    );
    for (const k of ["sum", "mean", "std", "min", "max", "count"]) close(col(res, `row_${k}`), e[k]!, 1e-12);

    ({ res, train } = await run(ex, "vector_operation", ["b", "d"], { columnsB: ["y", "t"], operation: "cosine", name: "cos" }));
    e = ref(py("preprocessing/pipeline-ops2/15.py"), train);
    close(col(res, "cos"), e.c!, 1e-12);

    ({ res, train } = await run(ex, "pca_features", ["b", "d", "y"], { k: 2 }));
    e = ref(py("preprocessing/pipeline-ops2/16.py"), train);
    close(col(res, "PC1"), e.p1!, 1e-9);
    close(col(res, "PC2"), e.p2!, 1e-9);
  });

  it("date parts, differences and cyclical encoding = pandas / numpy", async () => {
    const parts = ["year", "quarter", "month", "day", "dayofweek", "dayofyear", "weekofyear", "hour", "minute", "second", "is_month_end"];
    let { res, train } = await run(ex, "date_parts", ["when"], { parts });
    let e = ref(
      py("preprocessing/pipeline-ops2/17.py"),
      train,
    );
    for (const p of parts) close(col(res, `when_${p}`), e[p]!, 0);

    ({ res, train } = await run(ex, "date_difference", ["when"], { reference: "2020-02-29", unit: "hours" }));
    e = ref(py("preprocessing/pipeline-ops2/18.py"), train);
    close(col(res, "when_minus_ref_hours"), e.h!, 1e-12);

    ({ res, train } = await run(ex, "cyclical_encode", ["t"], { period: 6 }));
    e = ref(py("preprocessing/pipeline-ops2/19.py"), train);
    close(col(res, "t_sin"), e.s!, 1e-12);
    close(col(res, "t_cos"), e.c!, 1e-12);
  });

  it("group statistics learned on training rows = pandas groupby on the training partition", async () => {
    const { res, train } = await run(ex, "group_stats", ["b"], { groupBy: "grp", stat: "median" });
    const e = ref(py("preprocessing/pipeline-ops2/20.py"), train);
    close(col(res, "b_median_by_grp"), e.m!, 1e-12);
  });
});
