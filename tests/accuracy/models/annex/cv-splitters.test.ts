/** Leave-one-out and leave-P-groups-out vs scikit-learn; repeated stratified K-fold properties. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import { leaveOneOut, leavePGroupsOut, stratifiedKFold } from "../../../../src/preprocessing/splits";
import { pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

describe("cross-validation splitters", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
  });

  it("leave-one-out and leave-P-groups-out = sklearn folds (numeric and text groups)", async () => {
    const G = [3, 1, 2, 3, 10, 1, 2, 10, 3, 1];
    const GT = ["b", "a", "c", "b", "aa", "a", "c", "aa", "b", "a"];
    const ds = await createDataset({
      id: "g",
      rowCount: G.length,
      columns: [
        { meta: { id: "g", name: "g", storedType: "Integer", identifierLike: false }, values: G.map(BigInt), valid: G.map(() => true) },
        { meta: { id: "gt", name: "gt", storedType: "Categorical", identifierLike: false, categories: ["a", "aa", "b", "c"] }, values: GT, valid: GT.map(() => true) },
      ],
    });
    const loo = leaveOneOut(ds);
    expect(loo.folds.length).toBe(G.length);
    expect(loo.folds[3]!.testIndices).toEqual([3]);
    expect(loo.folds[3]!.trainIndices).toEqual([0, 1, 2, 4, 5, 6, 7, 8, 9]);
    for (const [colName, groups] of [["g", G], ["gt", GT]] as const) {
      for (const p of [1, 2, 3]) {
        const e = pyRef<number[][][]>(
          py("models/cv-splitters/01.py"),
          { g: groups, p },
        );
        const got = leavePGroupsOut(ds, { groupColumn: colName, p });
        expect(got.folds.map((f) => [f.trainIndices, f.testIndices]), `${colName} p=${p}`).toEqual(e);
      }
    }
    expect(() => leavePGroupsOut(ds, { groupColumn: "g", p: 4 })).toThrow(/p must be/);
  });

  it("repeated stratified K-fold: every repeat is a partition with class-balanced folds, and repeats differ", async () => {
    const y = Array.from({ length: 41 }, (_, i) => (i % 3 === 0 ? "a" : i % 3 === 1 ? "b" : "c"));
    const ds = await createDataset({ id: "s", rowCount: y.length, columns: [{ meta: { id: "y", name: "y", storedType: "Categorical", identifierLike: false, categories: ["a", "b", "c"] }, values: y, valid: y.map(() => true) }] });
    const cv = stratifiedKFold(ex, ds, { stratifyColumn: "y", nFolds: 4, nRepeats: 3, shuffle: true, seed: 11n });
    for (let r = 0; r < 3; r++) {
      const folds = cv.folds.filter((f) => f.repeat === r);
      const all = folds.flatMap((f) => f.testIndices).sort((a, b) => a - b);
      expect(all).toEqual(y.map((_, i) => i));
      for (const f of folds) {
        for (const c of ["a", "b", "c"]) {
          const k = f.testIndices.filter((i) => y[i] === c).length;
          const total = y.filter((v) => v === c).length;
          expect(Math.abs(k - total / 4)).toBeLessThan(1);
        }
      }
    }
    const first = (r: number) => JSON.stringify(cv.folds.filter((f) => f.repeat === r).map((f) => [...f.testIndices].sort((a, b) => a - b)));
    expect(first(0)).not.toBe(first(1));
    expect(first(1)).not.toBe(first(2));
  });
});
