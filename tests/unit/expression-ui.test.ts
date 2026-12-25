/**
 * Expression authoring UI helpers (SPI-52) — Wasm-only eval.
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { createDataset } from "../../src/dataset/canonical";
import {
  EXPRESSION_ALLOWLIST,
  applyExpressionColumn,
  classifyExpressionError,
  expressionAllowlistSorted,
  previewExpression,
  prepareExpression,
} from "../../src/preprocessing/expression";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

describe("Expression UI polish (SPI-52)", () => {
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
      id: "expr_ui",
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
    expect(() => prepareExpression("eval([price])", ds)).toThrow(/disallowed/i);
    expect(() => prepareExpression("log([missing])", ds)).toThrow(/not found/i);
    expect(() => prepareExpression("log([label])", ds)).toThrow(/numeric/i);

    const empty = classifyExpressionError(new Error("Expression is empty"));
    expect(empty.kind).toBe("empty");
    const allow = classifyExpressionError(
      new Error("Unknown or disallowed function: eval (P-15)"),
    );
    expect(allow.kind).toBe("allowlist");
  });

  it("preview and apply via Wasm only", async () => {
    const ds = await toyDataset();
    const preview = previewExpression(ex, "sqrt([price])", ds);
    expect(preview.parsed.functions).toContain("sqrt");
    expect(preview.rows[0]!.value).toBeCloseTo(1, 12);
    expect(preview.rows[1]!.value).toBeCloseTo(2, 12);
    expect(preview.rows[2]!.value).toBeCloseTo(3, 12);
    expect(preview.rows[3]!.valid).toBe(false); // missing propagates
    expect(preview.validCount).toBe(3);
    expect(preview.invalidCount).toBe(1);

    const applied = await applyExpressionColumn(
      ex,
      "sqrt([price])",
      ds,
      "price_sqrt",
    );
    expect(applied.dataset.columns.some((c) => c.meta.name === "price_sqrt")).toBe(
      true,
    );
    expect(applied.log).toMatch(/Wasm/);
    await expect(
      applyExpressionColumn(ex, "sqrt([price])", ds, "price"),
    ).rejects.toThrow(/already exists/);
  });

  it("IEEE div-by-zero stays present Inf (not missing)", async () => {
    const ds = await createDataset({
      id: "div0",
      rowCount: 2,
      columns: [
        {
          meta: {
            id: "a",
            name: "a",
            storedType: "Float",
            identifierLike: false,
          },
          valid: [true, true],
          values: [1, 2],
        },
        {
          meta: {
            id: "b",
            name: "b",
            storedType: "Float",
            identifierLike: false,
          },
          valid: [true, true],
          values: [0, 1],
        },
      ],
    });
    const preview = previewExpression(ex, "[a] / [b]", ds);
    expect(preview.rows[0]!.valid).toBe(true);
    expect(preview.rows[0]!.value).toBe(Infinity);
    expect(preview.infOrNanCount).toBeGreaterThanOrEqual(1);
  });
});
