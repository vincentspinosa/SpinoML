/**
 * Export, compare and versions (SDK Implementation, Step 5 F): toCsv is No-Code's CSV export,
 * compare is its schema diff, and each handle records its versions and lineage.
 */
import { afterAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { datasetToCsv, DEFAULT_CSV_EXPORT } from "../../../src/dataset/csv-export";
import { Dataset, setCell } from "../src/data/index";
import { stateOf } from "../src/data/dataset";
import { OptionError, OutputCollisionError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { tmpDir, writeFile } from "./data-helpers";

afterAll(() => SpinoML.close());
const dir = tmpDir("export");

describe("toCsv", () => {
  it("writes No-Code's CSV export; options are checked; the input is never overwritten", async () => {
    const d = await Dataset.fromText("a,b\n1.5,x\n,y\n", { name: "e.csv" });
    const out = await d.toCsv(path.join(dir, "out"));
    expect(out).toBe(path.join(dir, "out.csv"));
    expect(fs.readFileSync(out, "utf8")).toBe(datasetToCsv(stateOf(d).ds, DEFAULT_CSV_EXPORT));
    const o = await d.toCsv(path.join(dir, "o2.csv"), { separator: ";", decimal: ",", na_token: "NA", bom: true, line_ending: "\r\n", include_row_ids: true });
    expect(fs.readFileSync(o, "utf8")).toBe(datasetToCsv(stateOf(d).ds, { separator: ";", decimal: ",", naToken: "NA", bom: true, lineEnding: "\r\n", includeRowIds: true }));
    await expect(d.toCsv(path.join(dir, "x.csv"), { decimal: "," })).rejects.toThrow(/decimal mark and the separator are both a comma/);
    await expect(d.toCsv(path.join(dir, "x.csv"), { sep: ";" } as never)).rejects.toThrow(/did you mean "separator"/);
    await expect(d.toCsv(path.join(dir, "x.csv"), { separator: ":" as never })).rejects.toBeInstanceOf(OptionError);
    const src = writeFile(dir, "src.csv", "a\n1\n");
    const f = await Dataset.load(src);
    await expect(f.toCsv(src)).rejects.toBeInstanceOf(OutputCollisionError);
    fs.mkdirSync(path.join(dir, "sub"));
    expect(await f.toCsv(`${path.join(dir, "sub")}${path.sep}`)).toBe(path.join(dir, "sub", "src.csv"));
    await expect(f.toCsv(`${dir}${path.sep}`)).rejects.toBeInstanceOf(OutputCollisionError);
  });
});

describe("compare", () => {
  it("is No-Code's schema diff, in snake_case", async () => {
    const a = await Dataset.fromText("x,y,z\n10,a,2\n20,b,3\n30,c,4\n");
    const b = await Dataset.fromText("x,y,w\n1.5,b,1\n2.5,d,2\n");
    const [ta, tb] = [a.columns[0]!.type, b.columns[0]!.type];
    expect([ta, tb]).toEqual(["Integer", "Float"]);
    expect(a.compare(b)).toEqual({ only_a: ["z"], only_b: ["w"], type_changed: [{ name: "x", a: ta, b: tb }], same: ["y"], rows_a: 3, rows_b: 2 });
  });
});

describe("versions and lineage", () => {
  it("each change is a version, with what made it", async () => {
    const d = await Dataset.fromText("a\n1\n2\n", { name: "v.csv" });
    expect(d.versions).toEqual([{ version: 1, fingerprint: d.fingerprint, made_by: null }]);
    expect(d.parent).toBeNull();
    await setCell(0, 0, "5", d);
    expect(d.versions.map((v) => v.made_by)).toEqual([null, "setCell"]);
    expect(d.lineage).toEqual([{ name: "v.csv", version: 2, fingerprint: d.fingerprint, made_by: "setCell" }]);
  });
});
