import { describe, expect, it } from "vitest";
import {
  TEXT_DERIVED_OPS,
  textLength,
  textMissingFlag,
  textEquals,
  textInList,
  textStartsWith,
  textEndsWith,
  textContains,
  textTrim,
  textLower,
  textUpper,
  textSplitPart,
} from "../../src/preprocessing/text";
import {
  deriveTextLength,
  deriveTextMissingFlag,
  deriveTextSplitPart,
  applyTextLower,
} from "../../src/preprocessing/text";
import { createDataset } from "../../src/dataset/canonical";

describe("P-19 text-derived features", () => {
  const series = {
    values: ["  Hello ", "café", "a,b,c", "", "XYZ"],
    valid: [true, true, true, false, true],
  };

  it("exposes the closed op catalogue (no hashing/TF-IDF/embeddings)", () => {
    expect(TEXT_DERIVED_OPS).toEqual([
      "length",
      "missing_flag",
      "equals",
      "in_list",
      "prefix",
      "suffix",
      "contains",
      "trim",
      "lower",
      "upper",
      "split_part",
    ]);
    expect(TEXT_DERIVED_OPS).not.toContain("hash");
    expect(TEXT_DERIVED_OPS).not.toContain("tfidf");
    expect(TEXT_DERIVED_OPS).not.toContain("embedding");
  });

  it("length is Unicode code-point count; missing stays missing", () => {
    const out = textLength(series);
    expect(out.values[0]).toBe(Array.from("  Hello ").length);
    expect(out.values[1]).toBe(4); // café
    expect(out.valid[3]).toBe(false);
  });

  it("missing flag is always present", () => {
    const out = textMissingFlag(series);
    expect(out.values).toEqual([false, false, false, true, false]);
    expect(out.valid.every(Boolean)).toBe(true);
  });

  it("equals / in_list / prefix / suffix / contains are case-sensitive", () => {
    expect(textEquals(series, "XYZ").values[4]).toBe(true);
    expect(textEquals(series, "xyz").values[4]).toBe(false);
    expect(textInList(series, ["café", "nope"]).values[1]).toBe(true);
    expect(textStartsWith(series, "  He").values[0]).toBe(true);
    expect(textEndsWith(series, "lo ").values[0]).toBe(true);
    expect(textContains(series, "fé").values[1]).toBe(true);
    expect(textContains(series, "FE").values[1]).toBe(false);
    expect(textEquals(series, "x").valid[3]).toBe(false);
  });

  it("trim / lower / upper", () => {
    expect(textTrim(series).values[0]).toBe("Hello");
    expect(textLower(series).values[4]).toBe("xyz");
    expect(textUpper(series).values[1]).toBe("CAFÉ");
    expect(textTrim(series).valid[3]).toBe(false);
  });

  it("split-part is 1-based; empty delimiter and bad index rejected", () => {
    const parts = textSplitPart(
      { values: ["a,b,c", "only"], valid: [true, true] },
      ",",
      2,
    );
    expect(parts.values[0]).toBe("b");
    expect(parts.valid[1]).toBe(false); // only one part
    expect(() => textSplitPart(series, "", 1)).toThrow(/non-empty/);
    expect(() => textSplitPart(series, ",", 0)).toThrow(/≥ 1/);
  });

  it("dataset helpers append derived columns", async () => {
    const ds = await createDataset({
      id: "t",
      rowCount: 3,
      columns: [
        {
          meta: {
            id: "c0",
            name: "label",
            storedType: "Text",
            identifierLike: false,
          },
          valid: [true, false, true],
          values: ["Ab-Cd", "", "x"],
        },
      ],
    });
    const withLen = await deriveTextLength(ds, "c0");
    expect(withLen.columns).toHaveLength(2);
    expect(withLen.columns[1]!.values[0]).toBe(5);

    const withMiss = await deriveTextMissingFlag(ds, "c0");
    expect(withMiss.columns[1]!.values).toEqual([false, true, false]);

    const withPart = await deriveTextSplitPart(ds, "c0", "-", 1);
    expect(withPart.columns[1]!.values[0]).toBe("Ab");

    const lowered = await applyTextLower(ds, "c0", { inplace: true });
    expect(lowered.columns[0]!.values[0]).toBe("ab-cd");
  });
});
