/** Every registered operation belongs to exactly one category. */
import { describe, expect, it } from "vitest";
import { listOperations } from "../../src/pipeline/registry";
import "../../src/pipeline/ops";
import { CATEGORIES } from "../../src/workflow/categories";

describe("the categories of the operations", () => {
  it("every operation in exactly one category, and no unknown id", () => {
    const ids = listOperations().map((o) => o.id);
    const seen = new Map<string, string[]>();
    for (const c of CATEGORIES) for (const op of c.ops) seen.set(op, [...(seen.get(op) ?? []), c.id]);
    expect(ids.filter((id) => !seen.has(id)), "operations without a category").toEqual([]);
    expect([...seen].filter(([, cs]) => cs.length > 1), "operations in several categories").toEqual([]);
    expect([...seen.keys()].filter((id) => !ids.includes(id)), "unknown ids").toEqual([]);
  });

  it("the categories, in order", () => {
    expect(CATEGORIES.map((c) => c.id)).toEqual([
      "feature_selection", "row_selection", "one_hot", "other_encodings", "normalization", "scaling", "transform",
      "missing", "outliers", "text", "dates", "combine", "reshape", "imbalance", "formula", "split",
    ]);
  });
});
