/** The memory of the engine: one arena scope per run. */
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

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const col = (id: string, n: number): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: Array.from({ length: n }, (_, i) => Math.sin(i * 0.37 + id.length)), valid: Array.from({ length: n }, () => true) });

describe("memory", () => {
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
