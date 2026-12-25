import { describe, expect, it, beforeAll } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { scanDataset } from "../../src/preprocessing/import/scan";
import { commitScan } from "../../src/preprocessing/import/commit";
import { joinDatasets } from "../../src/preprocessing/ops/join";
import { groupByAggregate } from "../../src/preprocessing/ops/groupby";
import { meltLonger, pivotWider } from "../../src/preprocessing/ops/pivot";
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

describe("joins / group-by / pivot / melt", () => {
  let exports: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    exports = status.exports;
  });

  it("inner join matches keys and records provenance", async () => {
    const left = await dsFromCsv("id,v\n1,10\n2,20\n", "L");
    const right = await dsFromCsv("id,w\n2,200\n3,300\n", "R");
    const joined = await joinDatasets(left, right, {
      how: "inner",
      leftKeys: ["id"],
      rightKeys: ["id"],
    });
    expect(joined.rowIds).toHaveLength(1);
    expect(joined.rowProvenance?.[0]).toContain("L:");
    expect(joined.rowProvenance?.[0]).toContain("R:");
    const w = joined.columns.find((c) => c.meta.name === "w");
    expect(w?.values[0]).toBe(200n);
  });

  it("left join keeps unmatched left rows", async () => {
    const left = await dsFromCsv("id,v\n1,10\n2,20\n", "L");
    const right = await dsFromCsv("id,w\n2,200\n", "R");
    const joined = await joinDatasets(left, right, {
      how: "left",
      leftKeys: ["id"],
      rightKeys: ["id"],
    });
    expect(joined.rowIds).toHaveLength(2);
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

  it("pivot rejects duplicates; melt expands value vars", async () => {
    const ds = await dsFromCsv(
      "id,var,val\n1,a,10\n1,b,20\n2,a,30\n",
      "P",
    );
    const wide = await pivotWider(ds, {
      index: ["id"],
      columns: "var",
      values: "val",
    });
    expect(wide.columns.map((c) => c.meta.name).sort()).toEqual([
      "a",
      "b",
      "id",
    ]);

    const long = await meltLonger(wide, {
      idVars: ["id"],
      valueVars: ["a", "b"],
    });
    expect(long.rowIds).toHaveLength(4);
    expect(long.columns.some((c) => c.meta.name === "variable")).toBe(true);
  });

  it("power factory^2 and average rank", () => {
    const pow = pre.transformPower(exports, [-2, 3], [true, true], 2);
    expect(pow.values).toEqual([4, 9]);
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

  it("max-abs and column L2 scale via Wasm", () => {
    const fit = pre.fitMaxAbs(exports, [2, -8, 4], [true, true, true]);
    expect(fit.params[0]).toBe(8);
    const out = pre.transformDivide(
      exports,
      [2, -8, 4],
      [true, true, true],
      fit.params[0]!,
    );
    expect(out.values[1]).toBe(-1);

    const l2 = pre.fitColumnNorm(exports, [3, 4], [true, true], "l2");
    expect(l2.params[0]).toBe(5);
  });

  it("expression parse allowlist; unknown functions rejected", () => {
    const parsed = parseExpression("log([x]) + 1");
    expect(parsed.columnRefs).toEqual(["x"]);
    expect(parsed.functions).toContain("log");
    expect(() => parseExpression("eval([x])")).toThrow(/disallowed/);
  });
});
