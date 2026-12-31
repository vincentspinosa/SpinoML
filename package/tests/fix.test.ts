/**
 * fixData: the errors found become the core's Fix steps, options replace their values, `ignore` leaves them, `steps`
 * replays a script exactly, and the result equals the core's own steps and re-import.
 */
import { afterAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { reimportFixed } from "../../src/workflow/fix";
import { rawTableOfScan } from "../../src/workflow/import";
import { rawOf } from "../../src/preprocessing/fix/raw-dataset";
import { proposeFixes, runFixSteps, tableToCsv, type FixStep, type RawTable } from "../../src/preprocessing/fix/steps";
import { readArtifact } from "../../src/registry/formats";
import { Dataset, fixData, type FixOptions } from "../src/data/index";
import { rowSelection } from "../src/preprocessing/index";
import { stateOf } from "../src/data/dataset";
import { FixFailedError, OptionError, OutputCollisionError, UnsupportedFormatError } from "../src/internal/errors";
import { sha256Hex } from "../src/runtime/fs";
import { SpinoML } from "../src/runtime/spinoml";
import { tmpDir, writeFile } from "./data-helpers";

afterAll(() => SpinoML.close());
const dir = tmpDir("fix");
const MESSY = "id,a,,a,when,flag,price,score,empty\n1,NA,x,1,2024-01-15,yes,\"1 234,5\",1.5,\n2,null,y,2,15/03/2024,no,\"2 000,25\",2.5,\n3,7,z,3,2024-04-01,True,\"300,75\",abc,\n,,,,,,,,\n4,8,w,4,03/04/2024,N,\"10,5\",4,\n5,9,v,5,2024-05-06,false,\"20,5\",5,\n6,10,u,6,2024-06-07,Y,\"30,5\",6,\n7,11\n";
/** Read as written (one short row: "Needs fixing"), as the core sees such a file. */
const messy = () => Dataset.fromText(MESSY, { name: "messy.csv", raggedPolicy: "reject" });
const table = (d: Dataset): RawTable => {
  const s = stateOf(d);
  return s.needsFixing ? s.needsFixing.raw : s.source ? rawTableOfScan(s.source.bytes, s.mapped.settings, s.scanResult!) : rawOf(s.ds);
};

/** The core's own path: the steps on the table, then the re-import. */
async function direct(d: Dataset, steps: FixStep[]) {
  const s = stateOf(d);
  const result = runFixSteps(table(d), steps);
  const imported = await reimportFixed(result, s.ds.id);
  if (!imported.ok) throw new Error(imported.errors.join(" "));
  return { result, ds: imported.commit.dataset };
}

/** The steps, and the rows, of a text repaired with these options. */
async function fixed(text: string, options: FixOptions = {}) {
  const r = await fixData(await Dataset.fromText(text), null, { ...options, into: "new" });
  return { r, rows: r.dataset.rows(), ops: r.stepsApplied.map((s) => s.op), column: (c: string) => r.dataset.rows().map((x) => x[c]) };
}
const refused = (text: string, options: unknown) => fixed(text, options as FixOptions).then(() => "accepted", (e: Error) => (e instanceof OptionError ? e.message : `${e.name}: ${e.message}`));

describe("the problems found become steps", () => {
  it("default: every error is repaired, in the documented order", async () => {
    const d = await messy();
    const { found } = proposeFixes(table(d));
    expect(found.map((p) => [p.error, p.column])).toEqual([["rows", null], ["names", null], ["missing", null], ["dates", "when"], ["booleans", "flag"], ["numbers", "price"], ["numbers", "score"]]);
    const r = await fixData(d, null, { into: "new" });
    expect(r.stepsApplied).toEqual(found.map((p) => p.step));
    expect(r.problemsFound).toEqual(found.map((p) => ({ error: p.error, column: p.column, text: p.advice ? `${p.text} ${p.advice}` : p.text, fixed: true, toCheck: false })));
    const ref = await direct(d, r.stepsApplied);
    expect(stateOf(r.dataset).ds.columns).toEqual(ref.ds.columns);
    // An empty row and an empty column stay: they are for the preprocessing.
    expect(r.dataset.nRows).toBe(8);
    expect(r.dataset.columns.some((c) => c.name === "empty")).toBe(true);
  });

  it("ignore: leaves the errors it names; an empty list does nothing", async () => {
    const all = await fixed(MESSY);
    expect((await fixed(MESSY, { ignore: [] })).r.stepsApplied).toEqual(all.r.stepsApplied);
    for (const [error, ops] of [["names", ["renameHeaders"]], ["missing", ["unifyMissing"]], ["dates", ["unifyDates"]], ["booleans", ["unifyBooleans"]], ["numbers", ["normalizeNumbers", "toNumber"]]] as const) {
      const [before, after] = [await fixed(MESSY), await fixed(MESSY, { ignore: [error] })];
      expect(before.ops, error).toEqual(expect.arrayContaining([...ops]));
      expect(after.ops.filter((x) => (ops as readonly string[]).includes(x)), error).toEqual([]);
      expect(after.r.problemsFound.filter((p) => p.error === error).every((p) => !p.fixed), error).toBe(true);
    }
    expect((await fixed(MESSY, { ignore: ["dates", "booleans", "numbers"] })).ops).toEqual(["ragged", "renameHeaders", "unifyMissing"]);
    await expect(fixed("a,b\n1,2\n3,4,5\n", { ignore: ["rows"] })).rejects.toBeInstanceOf(FixFailedError);
    await expect(fixed("Sales\na,b\n1,2\n3,4\n", { ignore: ["title"] }).then((x) => x.r.dataset.columns.map((c) => c.name))).resolves.not.toEqual(["a", "b"]);
    // What stays: the word as written; a text column. Two columns can't have the same name, so the reader still numbers them.
    expect((await fixed("c,w,p\nNA,NA,$1\nParis,3,$2\n", { ignore: ["missing", "numbers"] })).rows).toEqual([{ c: "NA", w: "NA", p: "$1" }, { c: "Paris", w: "3", p: "$2" }]);
    expect((await fixed("v,n\nyes,1\nTRUE,2\nyes,3\nNO,4\n", { ignore: ["booleans"] })).column("v")).toEqual(["yes", "TRUE", "yes", "NO"]);
    expect((await fixed("a,a,\n1,2,3\n", { ignore: ["names"] })).r.dataset.columns.map((c) => c.name)).toEqual(["a", "a_2", "column_3"]);
    expect(await refused(MESSY, { ignore: ["dats"] })).toMatch(/unknown error: "dats".*dates.*title, rows, names, missing, numbers, units, dates, booleans/);
    expect(await refused(MESSY, { ignore: "dates" })).toMatch(/"ignore" is a list of errors/);
    expect(await refused(MESSY, { ignore: ["dates"], dates: "DD/MM/YYYY" })).toMatch(/"dates" is both in "ignore" and given/);
  });

  it("title: the lines above the names", async () => {
    const text = "Sales 2024\nParis\nname,p\nAna,1\nBen,2\n";
    const r = await fixed(text);
    expect(r.rows).toEqual([{ name: "Ana", p: 1 }, { name: "Ben", p: 2 }]);
    expect(r.r.notes[0]!.message).toBe("Removed above the names: “Sales 2024”, “Paris”.");
    expect(r.r.stepsApplied[0]).toEqual({ op: "dropTitle", lines: 2 });
    // Fewer lines than what was found: "Paris" gives the names.
    expect((await fixed(text, { title: 1 })).r.dataset.columns[0]!.name).toBe("Paris");
    for (const title of [0, 1.5, "1", true]) expect(await refused(text, { title }), String(title)).toMatch(/number of lines above the names/);
    // The rows keep the numbers they have in the file, in the notes.
    expect((await fixed("Sales\nd,n\n2024-01-01,1\n2024-01-02,2\n2024-01-03,3\n2024-01-04,4\nxx,5\n")).r.notes[1]).toMatchObject({ column: "d", row: 5, value: "xx" });
  });

  it("rows: pad, drop, join", async () => {
    const text = "a,b,c\n1,2,x\n4,5\n6,7,y,z\n";
    expect((await fixed(text)).rows).toEqual([{ a: 1, b: 2, c: "x" }, { a: 4, b: 5, c: null }, { a: 6, b: 7, c: "y,z" }]);
    expect((await fixed(text)).r.stepsApplied[0]).toEqual({ op: "ragged", mode: "join" });
    expect((await fixed(text, { rows: "join" })).column("c")).toEqual(["x", null, "y,z"]);
    expect((await fixed(text, { rows: "pad" })).column("c")).toEqual(["x", null, "y,z"]);
    expect((await fixed(text, { rows: "drop" })).rows).toEqual([{ a: 1, b: 2, c: "x" }]);
    expect(await refused(text, { rows: "fill" })).toMatch(/"rows" is "pad", "drop" or "join"/);
  });

  it("missing: the words found, or those given", async () => {
    const text = "c,n\nParis,1\nNA,2\nunknown,3\n?,4\n";
    expect((await fixed(text)).column("c")).toEqual(["Paris", null, "unknown", null]);
    expect((await fixed(text, { missing: ["unknown", "?"] })).column("c")).toEqual(["Paris", "NA", null, null]);
    expect((await fixed("p,q\n1,a\nunknown,b\n3,c\n", { missing: ["unknown"] })).column("p")).toEqual([1, null, 3]);
    expect(await refused(text, { missing: true })).toMatch(/"missing" is a list of texts/);
  });

  it("numbers: the marks of the whole table, or of one column", async () => {
    const text = 'p,q,t\n"1,234",$1,a\n"5,678",$2,b\n';
    expect((await fixed(text)).column("p")).toEqual([1234, 5678]);
    const file = writeFile(dir, "marks.csv", text);
    const whole = await fixData(file, null, { numbers: { decimal: "," } });
    expect(whole.dataset.rows().map((x) => [x.p, x.q])).toEqual([[1.234, 1], [5.678, 2]]);
    const amounts = 'p,q\n"$1,234",$1\n"$5,678 ",x\n';
    expect((await fixed(amounts, { numbers: { p: { decimal: ",", thousands: null } } })).column("p")).toEqual([1.234, 5.678]);
    expect((await fixed("p,q\n1.234 €,a\n12.5 €,b\n", { numbers: { p: { decimal: ".", thousands: null } } })).column("p")).toEqual([1.234, 12.5]);
    expect(await refused(text, { numbers: { t: { decimal: "." } } })).toMatch(/"t", which holds no number/);
    expect(await refused(text, { numbers: { z: { decimal: "." } } })).toMatch(/column that does not exist/);
    expect(await refused(text, { numbers: { decimal: ";" } })).toMatch(/"numbers" is \{ decimal/);
    expect(await refused(text, { numbers: { decimal: ",", thousands: "," } })).toMatch(/same mark/);
    // A column may be called "decimal".
    expect((await fixed("decimal,b\n\"$1,5\",a\n\"$2,5\",b\n", { numbers: { decimal: { decimal: "," } } })).column("decimal")).toEqual([1.5, 2.5]);
  });

  it("units: one, several, or what each is worth", async () => {
    const mixed = "w,s,n\n3 kg,10 cm,1\n10 lb,20 cm,2\n5,30 cm,3\n";
    const kept = await fixed(mixed);
    expect(kept.column("w")).toEqual(["3 kg", "10 lb", "5"]);
    expect(kept.r.problemsFound.find((p) => p.error === "units")).toMatchObject({ column: "w", fixed: false, toCheck: false, text: expect.stringMatching(/kg, lb, none.*stays a text.*units: \{ "w": \{ "kg": 1, "lb": …/) });
    expect((await fixed(mixed, { units: { w: { kg: 1, lb: 0.4536 } } })).column("w")).toEqual([3, 4.536, 5]);
    expect((await fixed(mixed, { units: { kg: 1, lb: 0.4536 } })).rows).toEqual([{ w: 3, s: 10, n: 1 }, { w: 4.536, s: 20, n: 2 }, { w: 5, s: 30, n: 3 }]);
    expect((await fixed(mixed, { units: { w: { kg: 1, lb: 1 } } })).column("w")).toEqual([3, 10, 5]);
    expect((await fixed(mixed, { units: { w: { kg: 1, lb: 0.4536 }, s: { m: 1, cm: 0.01 } } })).column("s")).toEqual([0.1, 0.2, 0.3]);
    const two = "w,s,t\n3kg,10 cm,a\n10 kg,20cm,b\n";
    for (const units of ["kg", ["kg", "cm"], { w: "kg", s: ["cm"] }]) expect((await fixed(two, { units })).rows, JSON.stringify(units)).toEqual([{ w: 3, s: 10, t: "a" }, { w: 10, s: 20, t: "b" }]);
    // A unit that fixData doesn't know, and decimal commas.
    expect((await fixed('v,b\n"1.234,5 widgets",a\n"2,5 widgets",b\n', { units: "widgets" })).column("v")).toEqual([1234.5, 2.5]);
    expect((await fixed("r,b\n45%,a\n0.5,b\n", { units: { r: { "": 1, "%": 0.01 } } })).column("r")).toEqual([0.45, 0.5]);
    expect(await refused(mixed, { units: "kg" })).toMatch(/“w” holds numbers in kg, lb. Say what each unit is worth: units: \{ "w": \{ "kg": 1, "lb": …/);
    expect(await refused(mixed, { units: ["kg", "lb"] })).toMatch(/holds numbers in kg, lb/);
    expect(await refused(mixed, { units: { kg: 2, lb: 0.9 } })).toMatch(/one unit must be worth 1/);
    expect(await refused(mixed, { units: { kg: 1, lb: 0 } })).toMatch(/other than 0/);
    expect(await refused(mixed, { units: { n: "kg" } })).toMatch(/"n", which holds no number in kg/);
    expect(await refused(mixed, { units: 3 })).toMatch(/"units" is "kg"/);
    expect(await refused(mixed, { numbers: { w: { decimal: "." } } })).toMatch(/holds several units/);
    // A list of units that a file doesn't have changes nothing.
    expect((await fixed("a,b\nx,$1\ny,$2\n", { units: ["kg"] })).rows).toEqual([{ a: "x", b: 1 }, { a: "y", b: 2 }]);
  });

  it("dates: the column decides, then the other columns, then the month beside the year", async () => {
    const d = async (text: string, o: FixOptions = {}) => {
      const x = await fixed(text, o);
      return [...x.column("d"), x.r.problemsFound.find((p) => p.error === "dates" && p.column === "d")?.toCheck ?? null];
    };
    expect(await d("d,n\n03/25/2024,1\n03/04/2024,2\n")).toEqual(["2024-03-25", "2024-03-04", false]);
    expect(await d("d,n\n25/03/2024,1\n03/04/2024,2\n")).toEqual(["2024-03-25", "2024-04-03", false]);
    expect(await d("d,e\n03/04/2024,12/31/2024\n05/06/2024,01/02/2024\n")).toEqual(["2024-03-04", "2024-05-06", true]);
    expect(await d("d,e\n03/04/2024,31/12/2024\n05/06/2024,01/02/2024\n")).toEqual(["2024-04-03", "2024-06-05", true]);
    expect(await d("d,e,f\n03/04/2024,31/12/2024,12/31/2024\n05/06/2024,30/12/2024,12/30/2024\n")).toEqual(["2024-04-03", "2024-06-05", true]);
    expect(await d("d,n\n03/04/2024,1\n")).toEqual(["2024-04-03", true]);
    expect(await d("d,n\n03-04-2024,1\n05-06-2024,1\n")).toEqual(["2024-04-03", "2024-06-05", true]);
    expect(await d("d,n\n2024/03/04,1\n2024/05/06,2\n").then((x) => x.slice(0, 2))).toEqual(["2024-03-04", "2024-05-06"]);
    expect(await d("d,n\n03/2024/04,1\n05/2024/06,2\n")).toEqual(["2024-04-03", "2024-06-05", true]);
    expect(await d("d,n\n2024-01-15,1\n2024-02-16,2\n03/04/2024,3\n")).toEqual(["2024-01-15", "2024-02-16", "2024-04-03", true]);
    for (const dates of ["MM/DD/YYYY", { d: "MM/DD/YYYY" }] as const) expect(await d("d,n\n03/04/2024,1\n05/06/2024,2\n", { dates })).toEqual(["2024-03-04", "2024-05-06", false]);
    expect(await refused(MESSY, { dates: { price: "YYYY-MM-DD" } })).toMatch(/"price", which holds no date/);
    expect(await refused(MESSY, { dates: "D/M" })).toMatch(/"dates" must be one of/);
    expect(await refused(MESSY, { dates: { when: "D/M" } })).toMatch(/"dates.when" must be one of/);
  });

  it("numbers and dates that can be read in two ways: the default, and what the report says", async () => {
    // Nothing in the file says it: a thousands separator, to check.
    const alone = await fixed('p,n\n"1,234",a\n"5,678",b\n');
    expect(alone.column("p")).toEqual([1234, 5678]);
    expect(alone.r.problemsFound).toEqual([expect.objectContaining({ error: "numbers", toCheck: true, text: expect.stringMatching(/1,234 can be read in two ways: the comma was read as a thousands separator.*numbers: \{ "p": \{ decimal: "," \} \}/) })]);
    expect((await fixed('p,n\n"1,234",a\n"5,678",b\n', { numbers: { p: { decimal: "," } } })).column("p")).toEqual([1.234, 5.678]);
    // Another column shows a decimal comma.
    expect((await fixed("p;q\n1.234;1,5\n5.678;2,25\n")).rows).toEqual([{ p: 1234, q: 1.5 }, { p: 5678, q: 2.25 }]);
    expect((await fixed("p;q\n1,234;1,5\n5,678;2,25\n")).column("p")).toEqual([1.234, 5.678]);
    // Numbers already read are not read again.
    const rows = await Dataset.fromRows([{ p: 1.234, q: "1,5" }, { p: 5.678, q: "2,25" }]);
    expect((await fixData(rows, null, { into: "new" })).dataset.rows()).toEqual([{ p: 1.234, q: 1.5 }, { p: 5.678, q: 2.25 }]);
    await expect(fixData(rows, null, { numbers: { p: { decimal: "," } } })).rejects.toThrow(/already read as Float. Give fixData the path of the file/);
  });

  it("a file and the dataset loaded from it give the same result; the options of Dataset.load are kept", async () => {
    const text = "name,name,w,d\nNA,b,3 kg,03/04/2024\nAna,c,10 kg,05/06/2024\n";
    const file = writeFile(dir, "same.csv", text);
    const [a, b] = [await fixData(file), await fixData(await Dataset.load(file))];
    expect(b.stepsApplied).toEqual(a.stepsApplied);
    expect(a.stepsApplied.map((s) => s.op)).toEqual(["renameHeaders", "unifyMissing", "normalizeNumbers", "unifyDates"]);
    expect(a.dataset.rows()).toEqual([{ name: null, name_2: "b", w: 3, d: "2024-04-03" }, { name: "Ana", name_2: "c", w: 10, d: "2024-06-05" }]);
    const loaded = await Dataset.load(file, { columnDateFormats: { d: "MM/DD/YYYY" } });
    expect((await fixData(loaded)).dataset.rows()[0]!.d).toBe("2024-03-04");
    // What a script of steps gives doesn't depend on which of the two it was made from.
    expect((await fixData(file, null, { steps: b.stepsApplied })).dataset.rows()).toEqual(a.dataset.rows());
    // A repaired dataset, or a part of one, is no longer the file.
    expect((await fixData(a.dataset)).stepsApplied).toEqual([]);
    const part = await rowSelection.dropDuplicates(await Dataset.load(writeFile(dir, "twice.csv", "a,b\n1,$2\n1,$2\n")));
    expect((await fixData(part as Dataset)).dataset.nRows).toBe(1);
  });

  it("booleans: the usual words, others for the whole table, or those of one column", async () => {
    const text = "s,v,t\nactive,Yes,a\nstopped,no,b\nactive,TRUE,c\n";
    expect((await fixed(text)).rows[0]).toEqual({ s: "active", v: true, t: "a" });
    const words = { trueTokens: ["Active"], falseTokens: ["Stopped"] };
    expect((await fixed(text, { booleans: words })).rows).toEqual([{ s: true, v: true, t: "a" }, { s: false, v: false, t: "b" }, { s: true, v: true, t: "c" }]);
    expect((await fixed(text, { booleans: { s: words } })).column("s")).toEqual([true, false, true]);
    expect((await fixed(text, { booleans: { v: { trueTokens: ["yes"], falseTokens: ["no"] } } })).column("v")).toEqual([true, false, null]);
    expect(await refused(text, { booleans: { t: words } })).toMatch(/"t", which holds no word of these lists/);
    expect(await refused(text, { booleans: { trueTokens: ["x"], falseTokens: ["X"] } })).toMatch(/in both lists/);
    expect(await refused(text, { booleans: true })).toMatch(/"booleans" is/);
  });

  it("unknown options, and options that can't go together", async () => {
    for (const [o, says] of [[{ names: true }, /ignore: \["names"\]/], [{ mising: ["x"] }, /did you mean "missing"/], [{ steps: [], rows: "pad" }, /cannot be combined/]] as const) {
      expect(await refused(MESSY, o), JSON.stringify(o)).toMatch(says);
    }
    await expect(fixData(await messy(), null, { into: "other" } as never)).rejects.toThrow(/"into" is/);
  });

  it("files with frequent defects: typed as they should be once fixed", async () => {
    const values = async (text: string) => {
      const fixed = await fixData(await Dataset.fromText(text, { name: "edge.csv", raggedPolicy: "reject" }), null, { into: "new" });
      const ds = (fixed.dataset as Dataset);
      const rows = ds.rows();
      return { types: ds.columns.map((c) => c.type), rows };
    };
    const amounts = await values("id;amount;when\n1;1 234,50 €;31/12/2024\n2;99,90 €;2024-01-05\n3;12,00 €;13/02/2023\n4;n/a;15/03/2024\n");
    expect(amounts.types).toEqual(["Integer", "Float", "Date"]);
    expect(amounts.rows.map((r) => r.amount)).toEqual([1234.5, 99.9, 12, null]);
    expect(amounts.rows.slice(0, 2).map((r) => r.when)).toEqual(["2024-12-31", "2024-01-05"]);
    expect((await values("a,b,c\n10,20,x\n40,50,y,z\n")).rows.map((r) => r.c)).toEqual(["x", "y,z"]);
    expect((await values("id,when\n10,31/12/2024\n11,2024-01-05\n12,13/02/2023\n")).rows.map((r) => r.when)).toEqual(["2024-12-31", "2024-01-05", "2023-02-13"]);
  });
});

describe("the 12 Fix steps, through `steps`, equal the core's own run", () => {
  const cases: Array<[string, string, FixStep[]]> = [
    ["ragged", "a,b\n1,2\n3,4,5\n", [{ op: "ragged", mode: "join" }]],
    ["renameHeaders", "a,,a\n1,2,3\n", [{ op: "renameHeaders" }]],
    ["dropTitle", "Sales\na,b\n1,2\n", [{ op: "dropTitle", lines: 1 }]],
    ["convertUnits", "w,n\n3 kg,1\n4 lb,2\n", [{ op: "convertUnits", column: "w", units: { kg: 1, lb: 0.5 }, decimal: ".", thousands: null }]],
    ["unifyMissing", "a,b\n1,NA\n2,?\n", [{ op: "unifyMissing", tokens: ["NA", "?"], column: null }]],
    ["normalizeNumbers", "p\n\"1 234,5\"\n\"2,5\"\n", [{ op: "normalizeNumbers", column: "p", decimal: ",", thousands: " " }]],
    ["toNumber", "p\n1.5\nabc\n3\n", [{ op: "toNumber", column: "p", decimal: ".", thousands: null }]],
    ["toDecimal", "p\n1\n2\n", [{ op: "toDecimal", column: "p" }]],
    ["toText", "p\n1\n2\n", [{ op: "toText", column: "p" }]],
    ["unifyDates", "d\n15/03/2024\n2024-04-01\n", [{ op: "unifyDates", column: "d", format: "DD/MM/YYYY" }]],
    ["unifyBooleans", "b\nyes\nNo\nTRUE\n", [{ op: "unifyBooleans", column: "b", trueTokens: ["yes", "true"], falseTokens: ["no", "false"] }]],
    ["editCell", "a,b\n1,2\n", [{ op: "editCell", row: 1, column: "b", value: "20" }]],
  ];
  for (const [op, text, steps] of cases) {
    it(op, async () => {
      const opts = op === "ragged" || op === "dropTitle" ? { raggedPolicy: "reject" as const } : {};
      const file = writeFile(dir, `${op}.csv`, text);
      const d = await Dataset.load(file, opts);
      const ref = await direct(d, steps);
      const r = await fixData(d, null, { steps, into: "new" });
      expect(stateOf(r.dataset).ds.columns).toEqual(ref.ds.columns);
      expect(stateOf(r.dataset).ds.rowIds).toEqual(ref.ds.rowIds);
      expect(r.notes.length).toBe(ref.result.notes.length);
    });
  }
});

describe("execution and output", () => {
  it("the same handle gets a new version (default); into: \"new\" leaves the input as it was; the profile follows", async () => {
    const d = await Dataset.fromText("a,b\n1,NA\n2,3\n", { name: "v.csv" });
    const before = d.profile;
    const fp = d.fingerprint;
    const r = await fixData(d);
    expect(r.dataset).toBe(d);
    expect([d.version, d.fingerprint !== fp, d.versions[1]!.madeBy]).toEqual([2, true, r.fixScript.name]);
    expect(r.fixScript.name).toBe("Fix — v.csv");
    expect(d.profile).not.toBe(before);
    expect(d.profile.missingByColumn.b).toBe(1);
    const e = await Dataset.fromText("a,b\n1,NA\n2,3\n", { name: "v.csv" });
    const n = await fixData(e, null, { into: "new" });
    expect([n.dataset === e, e.version, n.dataset.version, n.dataset.parent === e]).toEqual([false, 1, 2, true]);
  });

  it("a dataset that needs fixing becomes version 1, imported", async () => {
    const d = await Dataset.fromText("a,b\n1,2\n3,4,5\n", { name: "nf.csv", raggedPolicy: "reject" });
    expect(d.needsFixing).not.toBeNull();
    await fixData(d);
    expect([d.needsFixing, d.version, d.nRows]).toEqual([null, 1, 2]);
  });

  it("outputFile: the CSV the core imports again, written atomically; never the input; the input file is unchanged", async () => {
    const src = writeFile(dir, "in.csv", "a,b\n1,NA\n2,3\n");
    const sha = sha256Hex(fs.readFileSync(src));
    const r = await fixData(src, path.join(dir, "fixed"));
    expect(r.outputFile).toBe(path.join(dir, "fixed.csv"));
    const ref = await direct(await Dataset.load(src), r.stepsApplied);
    expect(fs.readFileSync(r.outputFile!, "utf8")).toBe(tableToCsv(ref.result.table));
    expect(sha256Hex(fs.readFileSync(src))).toBe(sha);
    await expect(fixData(src, src)).rejects.toBeInstanceOf(OutputCollisionError);
    expect(sha256Hex(fs.readFileSync(src))).toBe(sha);
  });

  it("the Fix script: saved, opened by the core's reader, and replayed exactly", async () => {
    const d = await messy();
    const r = await fixData(d, null, { into: "new" });
    const f = await r.saveFixScript(path.join(dir, "fix-script"));
    expect(f).toBe(path.join(dir, "fix-script.json"));
    const read = readArtifact(fs.readFileSync(f, "utf8"), ["fixScript"]);
    expect(read.items[0]!.format).toBe("spinoml-fix-script");
    const again = await fixData(d, null, { steps: f, into: "new" });
    expect(again.dataset.fingerprint).toBe(r.dataset.fingerprint);
    await expect(fixData(d, null, { steps: writeFile(dir, "not.json", '{"format":"spinoml-model"}') })).rejects.toBeInstanceOf(UnsupportedFormatError);
    await expect(fixData(d, null, { steps: [{ op: "wipe" }] as never })).rejects.toThrow(/is not a Fix step/);
  });

  it("FixFailedError: catchable, with the report; nothing is written; a server loop goes on", async () => {
    const files = [writeFile(dir, "bad.csv", ""), writeFile(dir, "good.csv", "a\n1\n")];
    const done: string[] = [];
    const failed: Array<Record<string, unknown>> = [];
    for (const f of files) {
      try {
        const r = await fixData(f, `${f}.out.csv`);
        done.push(path.basename(r.outputFile!));
      } catch (err) {
        expect(err).toBeInstanceOf(FixFailedError);
        failed.push((err as FixFailedError).report);
      }
    }
    expect(done).toEqual(["good.csv.out.csv"]);
    expect(failed[0]).toMatchObject({ reasons: [expect.stringMatching(/empty/)], stepsApplied: [] });
    expect(fs.existsSync(`${files[0]}.out.csv`)).toBe(false);
    const stepFails = await fixData(await Dataset.fromText("a\n1\n"), null, { steps: [{ op: "toText", column: "nope" }] }).catch((e: unknown) => e as FixFailedError);
    expect(stepFails).toBeInstanceOf(FixFailedError);
    expect((stepFails as FixFailedError).report.reasons).toEqual([expect.stringMatching(/“nope” is not in the table/)]);
  });
});
