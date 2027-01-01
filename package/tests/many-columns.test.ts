/** A linear regression on many rows and columns: as fast as it can be, with the numbers of the exact equations. And the checks of the data that came with it. */
import { beforeAll, describe, expect, it } from "vitest";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { fitLinearSvd } from "../../src/engine/linear-api";
import { olsInference } from "../../src/engine/linear-inference-api";
import { freeAfter } from "../../src/engine/memory";
import type { EngineExports } from "../../src/engine/types";
import { contaminationCheck, leakageWarnings } from "../../src/pipeline/checks";
import type { Partitions } from "../../src/pipeline/spec";
import { unitTestEngine } from "./helpers";

let ex: EngineExports;
beforeAll(async () => {
  ex = (await unitTestEngine()).ex;
});
let seed = 11;
const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
const whole = (below: number) => Math.floor(random() * below);

/** A⁻¹ by elimination, with the largest pivots. */
function inverse(A: number[][]): number[][] {
  const M = A.map((row, i) => [...row, ...A.map((_, j) => Number(i === j))]);
  for (let k = 0; k < A.length; k++) {
    const p = M.reduce((best, row, i) => (i >= k && Math.abs(row[k]!) > Math.abs(M[best]![k]!) ? i : best), k);
    [M[k], M[p]] = [M[p]!, M[k]!];
    const pivot = M[k]![k]!;
    M[k] = M[k]!.map((v) => v / pivot);
    M.forEach((row, i) => i !== k && (M[i] = row.map((v, j) => v - row[k]! * M[k]![j]!)));
  }
  return M.map((row) => row.slice(A.length));
}
const dot = (a: readonly number[], b: readonly number[]) => a.reduce((s, v, i) => s + v * b[i]!, 0);
const close = (got: readonly number[], exact: readonly number[], what: string) => {
  expect(got.length, what).toBe(exact.length);
  const scale = Math.max(...exact.map(Math.abs));
  got.forEach((v, i) => expect(Math.abs(v - exact[i]!), `${what}[${i}]: ${v}, and not ${exact[i]}`).toBeLessThan(1e-11 * scale));
};

describe("a linear regression", () => {
  // Whole numbers: their sums of products are exact. 32 rows are read together, so the sizes around it count.
  it.each([14, 32, 33, 64, 65, 3001])("with %i rows and 12 columns: the coefficients and the five standard errors of the equations", (n) => {
    const p = 12;
    const rows = Array.from({ length: n }, () => Array.from({ length: p }, () => whole(10)));
    const y = rows.map((r) => 3 * r[0]! - 2 * r[1]! + r[5]! + whole(7) * (1 + r[2]!));
    const Z = rows.map((r) => [1, ...r]);
    const cols = Z[0]!.map((_, j) => Z.map((z) => z[j]!));
    const inv = inverse(cols.map((a) => cols.map((b) => dot(a, b))));
    const zy = cols.map((c) => dot(c, y));
    const coef = inv.map((row) => dot(row, zy));
    const G = Z.map((z) => inv.map((row) => dot(row, z)));
    const e = Z.map((z, i) => y[i]! - dot(z, coef));
    const left = Z.map((z, i) => 1 - dot(G[i]!, z));
    const errors = (c: (i: number) => number) => coef.map((_, j) => Math.sqrt(G.reduce((s, g, i) => s + c(i) * g[j]! ** 2, 0)));
    const s2 = dot(e, e) / (n - p - 1);

    const fit = freeAfter(ex, () => fitLinearSvd(ex, rows.flat(), y, p));
    close([fit.intercept, ...fit.coef], coef, "fit");
    const found = freeAfter(ex, () => olsInference(ex, rows.flat(), y, p, rows[0]!.map((_, j) => `x${j}`)));
    close(found.coef, coef, "coef");
    close(found.se, inv.map((row, j) => Math.sqrt(s2 * row[j]!)), "se");
    if (n < 20) return; // With as few rows, 1 − leverage is almost 0.
    close(found.seHC.HC0, errors((i) => e[i]! ** 2), "HC0");
    close(found.seHC.HC1, errors((i) => (e[i]! ** 2 * n) / (n - p - 1)), "HC1");
    close(found.seHC.HC2, errors((i) => e[i]! ** 2 / left[i]!), "HC2");
    close(found.seHC.HC3, errors((i) => (e[i]! / left[i]!) ** 2), "HC3");
  });

  it("columns that are exactly collinear: the rank, and the predictions of the other columns", () => {
    const rows = Array.from({ length: 500 }, () => [whole(10), whole(10), whole(10)]);
    const y = rows.map((r) => r[0]! + 2 * r[1]! - r[2]! + whole(3));
    const all = freeAfter(ex, () => fitLinearSvd(ex, rows.flatMap((r) => [...r, r[0]! + r[1]!]), y, 4));
    const some = freeAfter(ex, () => fitLinearSvd(ex, rows.flat(), y, 3));
    expect([all.rank, some.rank]).toEqual([3, 3]);
    const predict = (f: { coef: number[]; intercept: number }, r: readonly number[]) => f.intercept + dot(f.coef, r);
    close(rows.map((r) => predict(all, [...r, r[0]! + r[1]!])), rows.map((r) => predict(some, r)), "predictions");
  });

  it("with 15,000 rows and 100 columns: in a moment", () => {
    const [n, p] = [15_000, 100];
    const X = Array.from({ length: n * p }, random);
    const y = Array.from({ length: n }, (_, i) => X[p * i]! + random());
    const t = performance.now();
    freeAfter(ex, () => fitLinearSvd(ex, X, y, p));
    freeAfter(ex, () => olsInference(ex, X, y, p, Array.from({ length: p }, (_, j) => `x${j}`)));
    expect((performance.now() - t) / 1000).toBeLessThan(4); // 0.4 second, and 8 before.
  }, 60_000);
});

describe("the checks before a training find the same things", () => {
  type Kind = "Float" | "Integer" | "Categorical" | "Boolean";
  const column = (id: string, storedType: Kind, values: ColumnData["values"]): ColumnData => ({ meta: { id, name: id, storedType, identifierLike: false }, values, valid: values.map(() => random() > 0.03) });
  /** Few different values, so that rows, and a column with the target, are often alike. */
  const table = async (n: number): Promise<CanonicalDataset> => {
    const few = 2 + whole(4);
    const a = Array.from({ length: n }, () => whole(few) / 2);
    return createDataset({ id: "t", rowCount: n, columns: [
      column("g", "Categorical", a.map((v) => `city ${v}`)), column("a", "Float", a), column("b", "Integer", a.map((v) => BigInt(v * 4))),
      column("c", "Float", a.map((_, i) => (random() > 0.2 ? 0 : i))), column("d", "Boolean", a.map((v) => v > 0)), column("y", "Categorical", a.map((v, i) => (random() > 0.02 || i % 2 ? `class ${v > 1}` : "other"))),
    ] });
  };
  const text = (c: ColumnData, i: number) => (c.valid[i] ? `${typeof c.values[i]} ${String(c.values[i])}` : "missing");

  it("identical rows on both sides of a split, and a column that gives the target", async () => {
    const found = { rows: 0, mapping: 0 };
    for (let k = 0; k < 60; k++) {
      const n = 30 + whole(200);
      const ds = await table(n);
      const train = ds.rowIds.filter((_, i) => i % 3 !== 0);
      const test = ds.rowIds.filter((_, i) => i % 3 === 0);
      const parts = { names: ["train", "test"], fitPartition: "train", rowIds: { train, test } } as unknown as Partitions;
      const roles = { y: "target" } as const;
      const line = (i: number) => ds.columns.map((c) => text(c, i)).join("|");
      const known = new Set(ds.rowIds.flatMap((_, i) => (i % 3 ? [line(i)] : [])));
      const same = ds.rowIds.filter((_, i) => i % 3 === 0 && known.has(line(i))).length;
      const rows = contaminationCheck(ds, roles, parts).find((c) => c.id === "contamination_rows");
      expect(rows?.details?.rows ?? 0).toBe(same);
      found.rows += Number(same > 0);

      const y = ds.columns.at(-1)!;
      const expected = ds.columns.slice(0, -1).filter((f) => {
        const both = ds.rowIds.flatMap((_, i) => (i % 3 && f.valid[i] && y.valid[i] ? [i] : []));
        const pairs = new Map<string, Set<string>>();
        for (const i of both) pairs.set(text(f, i), (pairs.get(text(f, i)) ?? new Set()).add(text(y, i)));
        return [...pairs.values()].every((s) => s.size === 1) && pairs.size >= 2 && pairs.size <= both.length / 2 && new Set(both.map((i) => text(y, i))).size > 1;
      });
      const mapping = leakageWarnings(ex, ds, roles, {}, parts).filter((c) => c.id === "leak_mapping");
      expect(mapping.map((c) => c.columns![0])).toEqual(expected.map((f) => f.meta.id));
      found.mapping += expected.length;
    }
    expect(Math.min(found.rows, found.mapping)).toBeGreaterThan(5);
  });
});
