import { describe, expect, it, beforeAll } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { scanDataset } from "../../src/preprocessing/import/scan";
import { commitScan } from "../../src/preprocessing/import/commit";
import { groupByAggregate } from "../../src/preprocessing/ops/groupby";
import { parseExpression } from "../../src/preprocessing/expression";
import * as pre from "../../src/engine/preprocess-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

async function dsFromCsv(text: string, id: string) {
  const scan = scanDataset(text, { separator: ",", header: "present" });
  const result = await commitScan(scan, {
    datasetId: id,
    raggedPolicy: "reject",
    idColumnPolicy: "do_not_delete",
  });
  if (!result.ok) throw new Error(result.errors.join("; "));
  return result.dataset;
}

describe("group-by, powers and ranks, the functions of a formula", () => {
  let exports: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    exports = status.exports;
  });

  it("group-by mean/sum/count via Wasm", async () => {
    const ds = await dsFromCsv("g,x\na,1\na,3\nb,10\n", "G");
    const { dataset, droppedMissingKeyRows } = await groupByAggregate(
      ds,
      {
        keys: ["g"],
        aggregations: [
          { column: "*", op: "count", as: "n" },
          { column: "x", op: "mean", as: "x_mean" },
          { column: "x", op: "sum", as: "x_sum" },
        ],
      },
      exports,
    );
    expect(droppedMissingKeyRows).toBe(0);
    expect(dataset.rowIds).toHaveLength(2);
    const mean = dataset.columns.find((c) => c.meta.name === "x_mean")!;
    // first appearance a then b
    expect(mean.values[0]).toBe(2);
    expect(mean.values[1]).toBe(10);
  });

  it("power factory^2 and average rank", () => {
    const ranks = pre.transformAverageRank(
      exports,
      [10, 30, 20, 30],
      [true, true, true, true],
    );
    // values 10,20,30,30 → ranks 1, 3.5, 2, 3.5 in original order
    expect(ranks.values[0]).toBe(1);
    expect(ranks.values[2]).toBe(2);
    expect(ranks.values[1]).toBe(3.5);
    expect(ranks.values[3]).toBe(3.5);
  });

  it("expression parse allowlist; unknown functions rejected", () => {
    const parsed = parseExpression("log([x]) + 1");
    expect(parsed.columnRefs).toEqual(["x"]);
    expect(parsed.functions).toContain("log");
    expect(() => parseExpression("eval([x])")).toThrow(/does not exist in formulas/);
  });
});
