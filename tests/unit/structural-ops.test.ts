import { describe, expect, it } from "vitest";
import { scanDataset } from "../../src/preprocessing/import/scan";
import { commitScan } from "../../src/preprocessing/import/commit";
import {
  dropByMissingProportion,
  oneHotEncode,
  sortRows,
} from "../../src/preprocessing/ops/structural";

async function sample() {
  // Enough repeats so F-09 categorical rule fires (unique ≤ 50% of rows).
  const text = "cat,x\na,3\nb,1\na,2\na,4\nb,5\na,6\n";
  const scan = scanDataset(text, { separator: ",", header: "present" });
  const result = await commitScan(scan, {
    datasetId: "ds",
    raggedPolicy: "reject",
    idColumnPolicy: "do_not_delete",
  });
  if (!result.ok) throw new Error(result.errors.join("; "));
  return result.dataset;
}

describe("columnar structural ops", () => {
  it("sorts with missing last and preserves row ids", async () => {
    const text = "x\n2\nNA\n1\n";
    const scan = scanDataset(text, { separator: ",", header: "present" });
    const committed = await commitScan(scan, {
      datasetId: "ds",
      raggedPolicy: "reject",
      idColumnPolicy: "do_not_delete",
    });
    if (!committed.ok) throw new Error(committed.errors.join("; "));
    const col = committed.dataset.columns[0]!;
    const sorted = await sortRows(committed.dataset, [
      { columnId: col.meta.id, ascending: true },
    ]);
    expect(sorted.columns[0]!.valid).toEqual([true, true, false]);
    expect(sorted.columns[0]!.values.slice(0, 2)).toEqual([1n, 2n]);
    expect(sorted.rowIds).toEqual([
      committed.dataset.rowIds[2],
      committed.dataset.rowIds[0],
      committed.dataset.rowIds[1],
    ]);
    expect(sorted.version).toBe(committed.dataset.version + 1);
  });

  it("multi-key sort: first key is primary; text in code-point order", async () => {
    const text = "g,v\nb,2\na,3\nB,1\nb,1\né,0\nz,5\n";
    const scan = scanDataset(text, { separator: ",", header: "present" });
    const committed = await commitScan(scan, {
      datasetId: "ds2",
      raggedPolicy: "reject",
      idColumnPolicy: "do_not_delete",
    });
    if (!committed.ok) throw new Error(committed.errors.join("; "));
    const [g, v] = committed.dataset.columns;
    const sorted = await sortRows(committed.dataset, [
      { columnId: g!.meta.id, ascending: true },
      { columnId: v!.meta.id, ascending: false },
    ]);
    // Python: sorted(rows, key=lambda r: (r[0], -r[1])) → B < a < b < z < é
    expect(sorted.columns[0]!.values).toEqual(["B", "a", "b", "b", "z", "é"]);
    expect(sorted.columns[1]!.values.map(Number)).toEqual([1, 3, 2, 1, 5, 0]);
  });

  it("one-hot encodes categorical in F-08 first-appearance order", async () => {
    const ds = await sample();
    const cat = ds.columns.find((c) => c.meta.name === "cat")!;
    const encoded = await oneHotEncode(ds, cat.meta.id);
    const names = encoded.columns.map((c) => c.meta.name);
    expect(names.filter((n) => n.startsWith("cat_"))).toEqual([
      "cat_a",
      "cat_b",
    ]);
    const a = encoded.columns.find((c) => c.meta.name === "cat_a")!;
    expect(a.values).toEqual([1, 0, 1, 1, 0, 1]);
  });

  it("drops columns with missingness > 0.5 (P-12)", async () => {
    const text = "a,b\n1,\n2,\n3,9\n";
    const scan = scanDataset(text, { separator: ",", header: "present" });
    const committed = await commitScan(scan, {
      datasetId: "ds",
      raggedPolicy: "reject",
      idColumnPolicy: "do_not_delete",
    });
    if (!committed.ok) throw new Error(committed.errors.join("; "));
    const dropped = await dropByMissingProportion(committed.dataset, "column");
    expect(dropped.columns.map((c) => c.meta.name)).toEqual(["a"]);
  });
});
