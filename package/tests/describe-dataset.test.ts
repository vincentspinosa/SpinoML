/** describeDataset: a file or a Dataset at a glance. */
import path from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { Dataset, describeDataset } from "../src/data/index";
import { SpinoML } from "../src/runtime/spinoml";
import { edgeDir, tmpDir, writeFile } from "./data-helpers";

afterAll(() => SpinoML.close());
const dir = tmpDir("describe");

describe("describeDataset", () => {
  it("counts data rows only: blank lines, comments, skipped rows, header-only", async () => {
    expect(await describeDataset(path.join(edgeDir, "07-blank-lines.csv"))).toMatchObject({ rows: 3, cols: 2 });
    expect(await describeDataset(path.join(edgeDir, "08-comments.csv"))).toMatchObject({ rows: 2, cols: 2 });
    expect(await describeDataset(path.join(edgeDir, "20b-header-only.csv"))).toMatchObject({ rows: 0, cols: 3 });
    const f = writeFile(dir, "skip.csv", "junk\na,b,c\n1,2,3\n4,5,6\nfooter\n");
    expect(await describeDataset(f, { skipRows: 1, skipFooterRows: 1 })).toMatchObject({ rows: 2, cols: 3 });
    expect(await describeDataset(await Dataset.tutorial())).toMatchObject({ rows: 569, cols: 32 });
  });

  it("each column: type, role, missing cells, different values, examples; what to check; what to repair", async () => {
    const d = await describeDataset(await Dataset.fromText("id,city,price,day\n1,Paris,10,25/12/2024\n2,,12.5,26/12/2024\n3,Paris,,27/12/2024\n", { target: "price" }));
    expect(d.columns).toEqual([
      { name: "id", type: "Integer", role: "id", missing: 0, unique: 3, examples: [1, 2, 3] },
      { name: "city", type: "Categorical", role: "feature", missing: 1, unique: 1, examples: ["Paris"] },
      { name: "price", type: "Float", role: "target", missing: 1, unique: 2, examples: [10, 12.5] },
      { name: "day", type: "Text", role: "feature", missing: 0, unique: 3, examples: ["25/12/2024", "26/12/2024", "27/12/2024"] },
    ]);
    expect(d.warnings).toEqual([expect.stringContaining('columnDateFormats: { "day": "DD/MM/YYYY" }')]);
    expect(d.needsFixing).toBeNull();
    expect((await describeDataset(await Dataset.fromText("a,b\n1,2,3\n"))).needsFixing).toEqual([expect.stringContaining("more fields")]);
    expect(() => JSON.stringify(d)).not.toThrow();
  });
});
