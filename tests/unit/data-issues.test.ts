/** The warnings about the data given with a training or its preflight check. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { createDataset } from "../../src/dataset/canonical";
import type { ColumnData } from "../../src/dataset/types";
import { dataIssues } from "../../src/workflow/data-issues";
import { t } from "../../src/i18n/translate";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
let ex: EngineExports;
const f = (id: string, v: Array<number | null>): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v.map((x) => x ?? 0), valid: v.map((x) => x !== null) });
const s = (id: string, v: string[]): ColumnData => ({ meta: { id, name: id, storedType: "Categorical", identifierLike: false, categories: [...new Set(v)] }, values: v, valid: v.map(() => true) });

beforeAll(async () => {
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  ex = st.exports;
});

describe("issues in the data", () => {
  it("finds missing values, non-numeric features, unscaled features for scale-sensitive models and class imbalance", async () => {
    const n = 60;
    const ds = await createDataset({
      id: "w",
      rowCount: n,
      columns: [
        f("small", Array.from({ length: n }, (_, i) => (i % 5) * 0.01)),
        f("large", Array.from({ length: n }, (_, i) => (i % 5) * 100 + (i === 3 ? null! : 0))),
        s("city", Array.from({ length: n }, (_, i) => ["a", "b"][i % 2]!)),
        s("y", Array.from({ length: n }, (_, i) => (i < 5 ? "rare" : "common"))),
      ],
    });
    const ids = (ctx: Parameters<typeof dataIssues>[2]) => dataIssues(ds, ex, ctx, t).map((i) => i.id);
    expect(ids({ target: "y", scaleSensitive: true })).toEqual(["non_numeric", "unscaled", "imbalance"]);
    expect(ids({ target: "y", scaleSensitive: false })).toEqual(["non_numeric", "imbalance"]);
    expect(ids({ target: "y", features: ["small", "large"], scaleSensitive: true })).toEqual(["unscaled", "imbalance"]);
    const withMissing = await createDataset({ id: "m", rowCount: 3, columns: [f("a", [1, null, 2])] });
    expect(dataIssues(withMissing, ex, {}, t)[0]!.text).toBe("1 missing value(s) in 1 column(s).");
  });
});
