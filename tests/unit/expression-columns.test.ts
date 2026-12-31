/** A formula on the columns of a dataset: its result, and its messages. */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { createDataset } from "../../src/dataset/canonical";
import {
  prepareExpression,
} from "../../src/preprocessing/expression";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

describe("a formula on a dataset", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  async function toyDataset() {
    return createDataset({
      id: "toy",
      rowCount: 4,
      columns: [
        {
          meta: {
            id: "c0",
            name: "price",
            storedType: "Float",
            identifierLike: false,
          },
          valid: [true, true, true, false],
          values: [1, 4, 9, 0],
        },
        {
          meta: {
            id: "c1",
            name: "label",
            storedType: "Text",
            identifierLike: false,
          },
          valid: [true, true, true, true],
          values: ["a", "b", "c", "d"],
        },
      ],
    });
  }

  it("clear parse / allowlist / column errors", async () => {
    const ds = await toyDataset();
    expect(() => prepareExpression("", ds)).toThrow(/empty/i);
    expect(() => prepareExpression("eval([price])", ds)).toThrow(/does not exist in formulas/);
    expect(() => prepareExpression("log([missing])", ds)).toThrow(/not found/i);
    expect(() => prepareExpression("log([label])", ds)).toThrow(/numeric/i);
  });
});
