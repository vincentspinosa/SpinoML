/**
 * Combine, reshape and imbalance operations (Phase 5 part 2): joins and
 * group-by vs pandas; partition safety; resampling properties.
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
import { compareSchemas } from "../../../../src/pipeline/ops/combine";
import type { RoleMap } from "../../../../src/workspace/roles";
import { pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

const fcol = (id: string, v: (number | null)[]): ColumnData => ({
  meta: { id, name: id, storedType: "Float", identifierLike: false },
  values: v.map((x) => x ?? 0),
  valid: v.map((x) => x !== null),
});
const icol = (id: string, v: number[]): ColumnData => ({
  meta: { id, name: id, storedType: "Integer", identifierLike: false },
  values: v.map((x) => BigInt(x)),
  valid: v.map(() => true),
});
const scol = (id: string, v: string[]): ColumnData => ({
  meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] },
  values: v,
  valid: v.map(() => true),
});

const L_KEY = [1, 2, 3, 4, 5, 2, 7];
const L_V = [10, 20, 30, 40, 50, 21, 70];
const R_KEY = [2, 3, 3, 6, 1];
const R_W = [0.2, 0.3, 0.33, 0.6, 0.1];

let left: CanonicalDataset;
let right: CanonicalDataset;
const roles: RoleMap = { k: "feature", v: "feature" };

async function run(ex: EngineExports, input: CanonicalDataset, opId: string, cols: string[], params: Record<string, unknown>, r: RoleMap = roles, split = false): Promise<RunResult> {
  const s = newScript("t");
  if (split) s.steps.push(makeStep("split_train_test", [], { test: 0.3, seed: 5 }));
  s.steps.push(makeStep(opId, cols, params));
  return runPipeline(ex, input, r, s, { datasets: new Map([["right", right]]) });
}

const num = (res: RunResult, name: string) => {
  const c = res.output.columns.find((x) => x.meta.name === name);
  if (!c) throw new Error(`no column ${name}: ${res.output.columns.map((x) => x.meta.name).join(",")}`);
  return (c.values as Array<number | bigint>).map((v, i) => (c.valid[i] ? Number(v) : null));
};

describe("combine / reshape / imbalance operations", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
    left = await createDataset({ id: "left", rowCount: L_KEY.length, columns: [icol("k", L_KEY), fcol("v", L_V)] });
    // right key stored as Float: numeric keys match whatever the storage.
    right = await createDataset({ id: "right", rowCount: R_KEY.length, columns: [fcol("key", R_KEY), fcol("w", R_W)] });
  });

  it("joins (inner / left / right / full / semi / anti / cross) = pandas merge", async () => {
    for (const how of ["inner", "left", "right", "full", "semi", "anti", "cross"]) {
      const res = await run(ex, left, "join", [], { other: "right", how, leftKeys: ["k"], rightKeys: ["key"] });
      const e = pyRef<Record<string, (number | null)[]>>(
        py("preprocessing/pipeline-combine/01.py"),
        { lk: L_KEY, lv: L_V, rk: R_KEY, rw: R_W, how },
      );
      expect(num(res, "v"), how).toEqual(e.v);
      expect(num(res, "k"), how).toEqual(e.k);
      if (e.w) expect(num(res, "w"), how).toEqual(e.w);
    }
    const res = await run(ex, left, "join", [], { other: "right", how: "left", leftKeys: ["k"], rightKeys: ["key"] });
    expect(res.record.steps[0]!.warnings.join(" ")).toMatch(/3 row\(s\) of this dataset have no match/);
  });

  it("join checks: cardinality validation, key types, row duplication after a split", async () => {
    await expect(run(ex, left, "join", [], { other: "right", how: "left", leftKeys: ["k"], rightKeys: ["key"], validate: "many_to_one" })).rejects.toThrow(/keys repeat in "right"/);
    await expect(run(ex, left, "join", [], { other: "right", how: "left", leftKeys: ["k"], rightKeys: ["key"], validate: "one_to_many" })).rejects.toThrow(/keys repeat in this dataset/);
    const txt = await createDataset({ id: "left", rowCount: 2, columns: [scol("k", ["a", "b"]), fcol("v", [1, 2])] });
    await expect(run(ex, txt, "join", [], { other: "right", how: "left", leftKeys: ["k"], rightKeys: ["key"] })).rejects.toThrow(/Key types differ/);
    // key 3 matches two right rows → a left row would be repeated after the split
    await expect(run(ex, left, "join", [], { other: "right", how: "left", leftKeys: ["k"], rightKeys: ["key"] }, roles, true)).rejects.toThrow(/After a split/);
  });

  it("stacking by column name, row set operations, schema comparison", async () => {
    const other = await createDataset({ id: "right", rowCount: 2, columns: [fcol("v", [99, 10]), fcol("extra", [1, 2])] });
    const s = newScript("t");
    s.steps.push(makeStep("concat_rows", [], { others: ["right"], columns: "union", sourceColumn: "source" }));
    const res = await runPipeline(ex, left, roles, s, { datasets: new Map([["right", other]]) });
    expect(res.output.rowIds.length).toBe(9);
    expect(num(res, "v").slice(-2)).toEqual([99, 10]);
    expect(num(res, "k").slice(-2)).toEqual([null, null]);
    expect(num(res, "extra").slice(0, 2)).toEqual([null, null]);
    expect(res.output.columns.find((c) => c.meta.name === "k")!.meta.storedType).toBe("Integer");
    expect((res.output.columns.find((c) => c.meta.name === "source")!.values as string[]).slice(-1)).toEqual(["right"]);

    const s2 = newScript("t");
    s2.steps.push(makeStep("concat_rows", [], { others: ["right"], columns: "intersection" }));
    const r2 = await runPipeline(ex, left, roles, s2, { datasets: new Map([["right", other]]) });
    expect(r2.output.columns.map((c) => c.meta.name)).toEqual(["v"]);

    const sub = await createDataset({ id: "right", rowCount: 2, columns: [icol("k", [2, 9]), fcol("v", [20, 90])] });
    const s3 = newScript("t");
    s3.steps.push(makeStep("row_set_operation", [], { other: "right", operation: "difference" }));
    const r3 = await runPipeline(ex, left, roles, s3, { datasets: new Map([["right", sub]]) });
    expect(num(r3, "v")).toEqual([10, 30, 40, 50, 21, 70]);

    const cmp = compareSchemas(left, other);
    expect(cmp.onlyInA).toEqual(["k"]);
    expect(cmp.onlyInB).toEqual(["extra"]);
  });

  it("group-by aggregates = pandas groupby(sort=False).agg", async () => {
    const G = ["x", "y", "x", "z", "y", "x", "z", "x"];
    const V = [1.5, 2, 3.25, 4, 8, 6, 7, 1.5];
    const ds = await createDataset({ id: "g", rowCount: G.length, columns: [scol("g", G), fcol("val", V)] });
    const aggs = ["count", "sum", "mean", "median", "min", "max", "std", "var", "first", "last", "nunique", "quantile"];
    const res = await run(ex, ds, "group_by", ["val"], { keys: ["g"], aggregations: aggs, q: 0.3 }, { g: "feature", val: "feature" });
    const e = pyRef<Record<string, number[]>>(
      py("preprocessing/pipeline-combine/02.py"),
      { g: G, v: V, aggs },
    );
    for (const a of aggs) {
      const got = num(res, `val_${a}`);
      e[a]!.forEach((x, i) => expect(Math.abs(got[i]! - x), `${a}[${i}]`).toBeLessThan(1e-12));
    }
    const pv = await run(ex, ds, "group_by", ["val"], { keys: ["g"], aggregations: ["mode"] }, { g: "feature", val: "feature" });
    expect(num(pv, "val_mode")).toEqual([1.5, 2, 4]);
  });

  it("group-by is refused after a split; pivot and melt reshape", async () => {
    const ds = await createDataset({
      id: "p",
      rowCount: 6,
      columns: [scol("id", ["a", "a", "b", "b", "c", "c"]), scol("var", ["u", "w", "u", "w", "u", "w"]), fcol("val", [1, 2, 3, 4, 5, 6])],
    });
    const r: RoleMap = { id: "feature", var: "feature", val: "feature" };
    await expect(run(ex, ds, "group_by", ["val"], { keys: ["id"], aggregations: ["sum"] }, r, true)).rejects.toThrow();
    const wide = await run(ex, ds, "pivot_wider", [], { index: ["id"], columnsFrom: "var", valuesFrom: "val" }, r);
    expect(wide.output.rowIds.length).toBe(3);
    expect(num(wide, "w")).toEqual([2, 4, 6]);
    const idOf = (nm: string) => wide.output.columns.find((c) => c.meta.name === nm)!.meta.id;
    const long = await run(ex, wide.output, "melt_longer", [idOf("u"), idOf("w")], { idVars: ["id"] }, Object.fromEntries(wide.output.columns.map((c) => [c.meta.id, "feature" as const])));
    expect(long.output.rowIds.length).toBe(6);
  });

  it("resampling touches training rows only and balances them; SMOTE points lie between same-class neighbours", async () => {
    const n = 60;
    const X1 = Array.from({ length: n }, (_, i) => Math.sin(i * 1.7) * 3);
    const X2 = Array.from({ length: n }, (_, i) => Math.cos(i * 0.9) * 2 + i / 30);
    const Yc = Array.from({ length: n }, (_, i) => (i % 5 === 0 ? "min" : "maj"));
    const ds = await createDataset({ id: "imb", rowCount: n, columns: [fcol("x1", X1), fcol("x2", X2), scol("y", Yc)] });
    const r: RoleMap = { x1: "feature", x2: "feature", y: "target" };
    for (const op of ["undersample", "oversample", "smote"]) {
      const res = await run(ex, ds, op, op === "undersample" || op === "oversample" ? [] : ["x1", "x2"], op === "smote" ? { k: 3 } : {}, r, true);
      const parts = res.partitions!;
      const ids = res.output.rowIds;
      const y = res.output.columns.find((c) => c.meta.name === "y")!.values as string[];
      const train = new Set(parts.rowIds.train);
      const count = (lab: string) => ids.filter((id, i) => train.has(id) && y[i] === lab).length;
      expect(count("min"), op).toBe(count("maj"));
      // test rows unchanged
      const inTest = new Set(parts.rowIds.test);
      expect(ids.filter((id) => inTest.has(id)).length, op).toBe(parts.rowIds.test!.length);
      expect([...inTest].every((id) => ids.includes(id)), op).toBe(true);
      if (op === "smote") {
        const x1 = num(res, "x1");
        const x2 = num(res, "x2");
        const minTrain = ds.rowIds.map((id, i) => ({ id, i })).filter(({ id, i }) => train.has(id) && Yc[i] === "min").map(({ i }) => [X1[i]!, X2[i]!] as const);
        ids.forEach((id, i) => {
          if (!id.startsWith("smote#")) return;
          // on a segment between two minority training points
          const ok = minTrain.some((a) =>
            minTrain.some((b) => {
              if (a === b) return false;
              const dx = b[0] - a[0];
              const dy = b[1] - a[1];
              const u = Math.abs(dx) > Math.abs(dy) ? (x1[i]! - a[0]) / dx : (x2[i]! - a[1]) / dy;
              return u >= -1e-12 && u <= 1 + 1e-12 && Math.abs(a[0] + u * dx - x1[i]!) < 1e-9 && Math.abs(a[1] + u * dy - x2[i]!) < 1e-9;
            }),
          );
          expect(ok, id).toBe(true);
        });
      }
    }
  });
});
