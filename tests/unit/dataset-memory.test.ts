/** The memory estimate of a dataset. */
import { describe, expect, it } from "vitest";
import { createDataset } from "../../src/dataset/canonical";
import { WARN_BYTES, WARN_CELLS, columnBytes, datasetSize, validityBytes } from "../../src/dataset/memory";

describe("the memory of a dataset", () => {
  it("a training warns above 512 MiB, or 20 million values", () => {
    expect(WARN_BYTES).toBe(512 * 1024 * 1024);
    expect(WARN_CELLS).toBe(20_000_000);
  });

  it("the values, and the bits that say which ones are present", async () => {
    expect([1, 64, 65].map(validityBytes)).toEqual([8, 8, 16]);
    const column = (id: string, name: string, storedType: "Float" | "Text", values: Array<number | string>, valid: boolean[]) => ({ meta: { id, name, storedType, identifierLike: false }, valid, values });
    const ds = await createDataset({
      id: "e",
      rowCount: 4,
      columns: [column("c0", "x", "Float", [1, 2, 3, 4], [true, true, true, true]), column("c1", "t", "Text", ["ab", "", "c", "dé"], [true, false, true, true])] as never,
    });
    expect(columnBytes(ds.columns[0]!, 4)).toBe(32);
    expect(columnBytes(ds.columns[1]!, 4)).toBe(2 + 1 + 3); // é takes 2 bytes
    expect(datasetSize(ds)).toEqual({ bytes: 32 + 6 + 2 * 8, cells: 4 });
  });
});
