/** Engines plan 9.2: cost estimate from capacity data; one arena scope per run. */
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createDataset } from "../../src/dataset/canonical";
import type { ColumnData } from "../../src/dataset/types";
import { instantiateEngine } from "../../src/engine/load";
import { withArenaScope, alloc } from "../../src/engine/memory";
import { runExperiment } from "../../src/evaluation/protocol";
import "../../src/models/specs";
import { estimateCost, type CapacityData } from "../../src/validation/cost";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const col = (id: string, n: number): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: Array.from({ length: n }, (_, i) => Math.sin(i * 0.37 + id.length)), valid: Array.from({ length: n }, () => true) });
// ms = 2 · n^1.5 ; bytes = 1000 · n
const data: CapacityData = {
  generatedAt: "t", environment: "test", benchFeatures: 8, operation: {},
  algorithm: { svc: { label: "SVC", points: [{ rows: 1000, ms: 63245.55, engineBytes: 1e6 }, { rows: 4000, ms: 505964.4, engineBytes: 4e6 }], stoppedAt: { rows: 16000, reason: "over the 15 s budget" }, fit: { timeLogA: Math.log(2), timeExponent: 1.5, memLogA: Math.log(1000), memExponent: 1 } } },
};

describe("capacity and memory (9.2)", () => {
  it("estimates time and memory from the fitted power law, scaled by feature count, with warnings", async () => {
    const ds = await createDataset({ id: "c", rowCount: 2000, columns: Array.from({ length: 16 }, (_, j) => col(`x${j}`, 2000)) });
    const e = estimateCost("algorithm", "svc", ds, 0, data);
    expect(e.basis).toBe("measured"); // 2000 ≤ 4000 rows measured
    expect(e.rows).toBe(2000);
    expect(e.seconds!).toBeCloseTo((2 * 2000 ** 1.5 * 2) / 1000, 6);
    expect(e.engineBytes!).toBeCloseTo(1000 * 2000 * 2, 3);
    expect(e.warnings.some((w) => /about/.test(w))).toBe(true);
    const big = await createDataset({ id: "b", rowCount: 20000, columns: [col("x0", 20000)] });
    const f = estimateCost("algorithm", "svc", big, 0, data);
    expect(f.basis).toBe("extrapolated");
    expect(f.warnings.join(" ")).toMatch(/stopped at 16,000 rows/);
    expect(f.warnings.join(" ")).toMatch(/Extrapolated far/);
    expect(estimateCost("algorithm", "nope", big, 0, data).seconds).toBeNull();
  });

  it("a run frees its engine buffers; overlapping runs share one scope", async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    const ex = s.exports;
    const n = 300;
    const ds = await createDataset({ id: "r", rowCount: n, columns: [col("a", n), col("b", n), col("y", n)] });
    const before = ex.heapMark();
    const r1 = await runExperiment(ex, { dataset: ds, roles: { a: "feature", b: "feature", y: "target" } }, { algorithmId: "linear_regression", protocol: { kind: "kfold", nFolds: 3, seed: 1 } });
    expect(ex.heapMark()).toBe(before);
    const again = await runExperiment(ex, { dataset: ds, roles: { a: "feature", b: "feature", y: "target" } }, { algorithmId: "linear_regression", protocol: { kind: "kfold", nFolds: 3, seed: 1 } });
    expect(again.summary).toEqual(r1.summary);
    let inner = 0;
    await Promise.all([
      withArenaScope(ex, async () => {
        alloc(ex, 1024);
        await new Promise((r) => setTimeout(r, 20));
        inner = ex.heapMark();
      }),
      withArenaScope(ex, async () => {
        alloc(ex, 2048);
      }),
    ]);
    expect(inner).toBeGreaterThan(before); // the second scope ended first without freeing the first one's buffer
    expect(ex.heapMark()).toBe(before);
  });
});
