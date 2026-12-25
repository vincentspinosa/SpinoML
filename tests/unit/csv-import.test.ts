import { describe, expect, it } from "vitest";
import { DEFAULT_ID_COLUMN_POLICY } from "../../src/preprocessing/import/id-policy";
import { scanDataset } from "../../src/preprocessing/import/scan";

describe("CSV scan gating and naming", () => {
  it("defaults ID policy to do-not-delete", () => {
    expect(DEFAULT_ID_COLUMN_POLICY).toBe("do_not_delete");
  });

  it("detects comma delimiter and header", () => {
    const text = "a,b\n1,2\n3,4\n";
    const scan = scanDataset(text, { separator: "", header: "auto" });
    expect(scan.separator).toBe(",");
    expect(scan.headerPresent).toBe(true);
    expect(scan.columnNames).toEqual(["a", "b"]);
    expect(scan.previewRows).toEqual([
      ["1", "2"],
      ["3", "4"],
    ]);
  });

  it("names headerless columns column_1… (P-04)", () => {
    const text = "1;2;3\n4;5;6\n";
    const scan = scanDataset(text, { separator: ";", header: "absent" });
    expect(scan.columnNames).toEqual(["column_1", "column_2", "column_3"]);
  });

  it("supports multi-character delimiter override", () => {
    const text = "x::y\n1::2\n";
    const scan = scanDataset(text, { separator: "::", header: "present" });
    expect(scan.separator).toBe("::");
    expect(scan.columnNames).toEqual(["x", "y"]);
  });
});
