import { describe, expect, it } from "vitest";
import { scanDataset } from "../../src/preprocessing/import/scan";
import { inferColumnType } from "../../src/preprocessing/import/infer";
import { commitScan } from "../../src/preprocessing/import/commit";

describe("CSV infer + commit", () => {
  it("infers boolean, integer, float, categorical, text", () => {
    expect(inferColumnType("flag", ["true", "false", "YES"]).storedType).toBe(
      "Boolean",
    );
    expect(inferColumnType("n", ["1", "2", "3"]).storedType).toBe("Integer");
    expect(inferColumnType("x", ["1.5", "2"]).storedType).toBe("Float");
    expect(
      inferColumnType("city", ["Paris", "Paris", "Lyon", "Paris"]).storedType,
    ).toBe("Categorical");
    expect(
      inferColumnType("note", ["a", "b", "c", "d"]).storedType,
    ).toBe("Text");
  });

  it("keeps leading-zero tokens as non-integer", () => {
    expect(inferColumnType("code", ["01", "02"]).storedType).toBe("Text");
  });

  it("all-unique text is identifier-like; all-unique integer is not", () => {
    expect(inferColumnType("code", Array.from({ length: 20 }, (_, i) => `a${i}`)).identifierLike).toBe(true);
    expect(inferColumnType("city", ["Paris", "Lyon", "Nice"]).identifierLike).toBe(false); // three rows say nothing
    expect(inferColumnType("year", ["1999", "2004", "2010"]).identifierLike).toBe(false);
    expect(inferColumnType("user_id", ["1", "1", "2"]).identifierLike).toBe(true);
  });

  it("deletes ID column only when explicitly selected", async () => {
    const text = "id,value\n1,10\n2,20\n";
    const scan = scanDataset(text, { separator: ",", header: "present" });
    const kept = await commitScan(scan, {
      datasetId: "ds1",
      raggedPolicy: "reject",
      idColumnPolicy: "do_not_delete",
    });
    expect(kept.ok && kept.dataset.columns.map((c) => c.meta.name)).toEqual([
      "id",
      "value",
    ]);

    const deleted = await commitScan(scan, {
      datasetId: "ds1",
      raggedPolicy: "reject",
      idColumnPolicy: "delete_selected",
      selectedIdColumn: "id",
    });
    expect(
      deleted.ok && deleted.dataset.columns.map((c) => c.meta.name),
    ).toEqual(["value"]);
  });

  it("blocks type override without confirmed loss", async () => {
    const text = "a\n1\nx\n";
    const scan = scanDataset(text, { separator: ",", header: "present" });
    const blocked = await commitScan(scan, {
      datasetId: "ds1",
      raggedPolicy: "reject",
      idColumnPolicy: "do_not_delete",
      overrides: [
        {
          columnName: "a",
          storedType: "Integer",
          convertFailuresToMissing: false,
        },
      ],
    });
    expect(blocked.ok).toBe(false);

    const allowed = await commitScan(scan, {
      datasetId: "ds1",
      raggedPolicy: "reject",
      idColumnPolicy: "do_not_delete",
      overrides: [
        {
          columnName: "a",
          storedType: "Integer",
          convertFailuresToMissing: true,
        },
      ],
    });
    expect(allowed.ok).toBe(true);
    if (!allowed.ok) return;
    expect(allowed.dataset.columns[0]!.valid).toEqual([true, false]);
  });

  it("blocks ragged rows until pad or reject", () => {
    const text = "a,b\n1,2\n3\n";
    const scan = scanDataset(text, { separator: ",", header: "present" });
    expect(scan.blockedByRagged).toBe(true);
  });
});

describe("delimiter detection by consistent field count", () => {
  it("semicolon file with decimal commas → ';'", () => {
    const text = "x;y;z\n1,5;2,5;3,5\n1,25;2,75;3,1\n";
    expect(scanDataset(text, { separator: "", header: "present" }).separator).toBe(";");
  });

  it("commas inside quoted fields do not count → '|'", () => {
    const text = 'name|note\n"a, b, c"|x\n"d, e"|y\n';
    const scan = scanDataset(text, { separator: "", header: "present" });
    expect(scan.separator).toBe("|");
    expect(scan.columnNames).toEqual(["name", "note"]);
  });

  it("plain CSV stays ','; a tab that is given is kept", () => {
    expect(scanDataset("a,b\n1,2\n3,4\n", { separator: "", header: "present" }).separator).toBe(",");
    const tsv = scanDataset("a\tb\n1\t2\n", { separator: "\t", header: "present" });
    expect(tsv.separator).toBe("\t");
  });
});
