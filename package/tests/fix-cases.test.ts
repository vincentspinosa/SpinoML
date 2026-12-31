/** fixData on badly written files: what it repairs, what it lists, and what it leaves because only the owner of the data can decide. */
import { afterAll, describe, expect, it } from "vitest";
import { proposeFixes, runFixSteps, type FixStep } from "../../src/preprocessing/fix/steps";
import { parseRawText } from "../../src/preprocessing/fix/raw-dataset";
import { reimportFixed } from "../../src/workflow/fix";
import { Dataset, fixData, type FixOptions } from "../src/data/index";
import { cellValue } from "../src/data/values";
import { SpinoML } from "../src/runtime/spinoml";

afterAll(() => SpinoML.close());

type Columns = Record<string, unknown[]>;
/** id, what it is, the file, the columns expected (null: see below), a note or an open problem is expected, options. */
const CASES: Array<[string, string, string, Columns | null, boolean?, FixOptions?]> = [
  ["num-us", "Numbers: 1,234.50 and $", 'p\n"$1,234.50"\n$12\n"1,000"\n7\n', { p: [1234.5, 12, 1000, 7] }],
  ["num-de", "Numbers: 1.234,56, the German and Italian way", 'p\n"1.234,56"\n"12,50"\n"3,20"\n"4,10"\n"5,00"\n', { p: [1234.56, 12.5, 3.2, 4.1, 5] }],
  ["num-de-int", "Numbers: 1.234.567", "p;q\n1.234.567;a\n2.000.000;b\n", { p: [1234567, 2000000] }],
  ["num-ch", "Numbers: 1'234.50, the Swiss way", "p,q\n1'234.50,a\n12.30,b\n2'000.00,c\n", { p: [1234.5, 12.3, 2000] }],
  ["num-fr", "Numbers: 1 234,56 €, with narrow spaces", "p;q\n1\u202f234,56 €;a\n12,50 €;b\n2\u00a0000,00 €;c\n", { p: [1234.56, 12.5, 2000] }],
  ["num-mixed", "Numbers: decimals written with a dot and with a comma", 'p\n1.5\n2.5\n"3,5"\n4.25\n', { p: [1.5, 2.5, 3.5, 4.25] }],
  ["num-currencies", "Numbers: two currencies in one column", "p,q\n€12,a\n$15,b\n€20,c\n", null, true],
  ["num-percent", "Numbers: 45% and 0.45 in one column", "p,q\n45%,a\n0.45,b\n12%,c\n", null, true],
  ["num-codes", "Numbers: 12 EUR, CHF 5", "p,q\n12 EUR,a\n15 EUR,b\n1 200 EUR,c\n", { p: [12, 15, 1200] }],
  ["num-units", "Numbers: 12 kg, 7.5 kg, 8", "p,q\n12 kg,a\n7.5 kg,b\n8,c\n", { p: [12, 7.5, 8] }],
  ["num-accounting", "Numbers: (1,200) means -1200", 'p,q\n"(1,200)",a\n300,b\n"1,500",c\n', { p: [-1200, 300, 1500] }],
  ["num-minus", "Numbers: a typographic minus sign", "p,q\n−5,a\n3,b\n7,c\n", { p: [-5, 3, 7] }],
  ["num-list", "Text: 1,2,3 is a list, not the number 123", 'tags,q\n"1,2,3",a\n"4,5",b\n"6,7,8",c\n', { tags: ["1,2,3", "4,5", "6,7,8"] }],
  ["phones", "Text: French phone numbers", "tel,q\n01 23 45 67 89,a\n06 11 22 33 44,b\n", { tel: ["01 23 45 67 89", "06 11 22 33 44"] }],
  ["zips", "Text: postcodes with zeros", "zip,q\n01000,NA\n75011,b\n", { zip: ["01000", "75011"] }],
  ["codes", "Text: product codes", "code,q\nA-12,NA\nB-7,b\n", { code: ["A-12", "B-7"] }],
  ["num-word", "Numbers: one word among them", "p,q\n1,a\n2,b\n3,c\n4,d\nabout 5,e\n", { p: [1, 2, 3, 4, null] }, true],
  ["dates-fr", "Dates: 31/12/2024", "d,n\n31/12/2024,1\n05/01/2024,2\n", { d: ["2024-12-31", "2024-01-05"] }],
  ["dates-us", "Dates: 12/31/2024", "d,n\n12/31/2024,1\n01/05/2024,2\n", { d: ["2024-12-31", "2024-01-05"] }],
  ["dates-ambiguous", "Dates: nothing says day or month first", "d,n\n03/04/2024,1\n05/06/2024,2\n", null, true],
  ["dates-two-ways", "Dates: 31/12/2024 and 12/31/2024 in one column", "d,n\n31/12/2024,1\n12/31/2024,2\n03/04/2024,3\n", null, true],
  ["dates-short", "Dates: 1/2/24", "d,n\n25/12/24,1\n1/2/24,2\n", { d: ["2024-12-25", "2024-02-01"] }],
  ["dates-dots", "Dates: 31.12.2024, the German way", "d,n\n31.12.2024,1\n05.01.2024,2\n", { d: ["2024-12-31", "2024-01-05"] }],
  ["dates-words", "Dates: 5 Jan 2024, January 5, 2024", 'd,n\n5 Jan 2024,1\n"January 6, 2024",2\n2024-01-07,3\n', { d: ["2024-01-05", "2024-01-06", "2024-01-07"] }],
  ["dates-time", "Dates with a time, mixed with dates", "d,n\n2024-01-31 10:30:00,1\n01/02/2024,2\n2024-02-02,3\n2024-02-03,4\n2024-02-04,5\n", null, true],
  ["dates-impossible", "Dates: 30/02/2024 doesn't exist", "d,n\n30/02/2024,1\n28/02/2024,2\n27/02/2024,3\n26/02/2024,4\n25/02/2024,5\n", { d: [null, "2024-02-28", "2024-02-27", "2024-02-26", "2024-02-25"] }, true],
  ["bool", "True and false: Yes, no, TRUE", "v,n\nYes,1\nno,2\nTRUE,3\n", { v: [true, false, true] }],
  ["bool-tf", "True and false: T, f, yes", "v,n\nT,1\nf,2\nyes,3\n", { v: [true, false, true] }],
  ["bool-10", "True and false: yes, no, 1, 0", "v,n\nyes,1\nno,2\n1,3\n0,4\n", { v: [true, false, true, false] }],
  ["bool-na", "True and false, with an empty cell and N/A", "v,n\nYes,1\n,2\nno,3\nN/A,4\nTRUE,5\n", { v: [true, null, false, null, true] }],
  ["missing", "Missing values: NA, null, n/a, -, ?, empty", "c,n\nParis,1\nNA,2\nnull,3\nn/a,4\n-,5\n?,6\n,7\nLyon,8\n", { c: ["Paris", null, null, null, null, null, null, "Lyon"] }],
  ["missing-few", "Missing values in a column where every value is different", "c,n\nParis,1\nNA,2\nLyon,3\n,4\nNice,5\n", { c: ["Paris", null, "Lyon", null, "Nice"] }],
  ["none-word", "Text: none is an answer here (alcohol: none, low, high)", "alcohol,q\nnone,NA\nlow,b\nhigh,c\nnone,d\n", { alcohol: ["none", "low", "high", "none"] }],
  ["names-price", "Two columns named price, both with $", "price,price\n$1,$5\n$2,$6\n", { price: [1, 2], price_2: [5, 6] }],
  ["names-empty", "A column without a name, with $", ",q\n$1,a\n$2,b\n", { column_1: [1, 2] }],
  ["names-spaces", "Names with spaces around them, one of them twice", " price ,q,q\n$1,a,b\n$2,c,d\n", { price: [1, 2] }],
  ["long", "A row with one field too many, joined", "a,b,c\n10,20,x\n40,50,y,z\n", { c: ["x", "y,z"] }, true],
  ["long-middle", "A comma that was not quoted, in the middle", "id,name,age\n1,Ana,30\n2,Smith, John,41\n", null, true],
  ["short", "A row that is too short", "a,b,c\n10,20,x\n40,50\n", { c: ["x", null] }],
  ["decision-after-drop", "A date whose format is given, after a dropped row", "d,n\n2024-01-01,1\n2024-01-02,2,extra\n03/04/2024,3\n2024-01-04,4\n2024-01-05,5\n2024-01-06,6\n", { d: ["2024-01-01", "2024-04-03", "2024-01-04", "2024-01-05", "2024-01-06"] }, true, { rows: "drop", dates: { d: "DD/MM/YYYY" } }],
  ["spaces", "Spaces around the values", "c,n\n Paris ,$1\nParis,$2\n", { c: ["Paris", "Paris"], n: [1, 2] }],
  ["quotes", "Commas, quotes and line breaks inside the values", 'c,n\n"a, ""b""\nc",$1\nx,$2\n', { c: ['a, "b"\nc', "x"], n: [1, 2] }],
  ["big", "Identifiers of 18 digits beside a price", "id,p\n123456789012345678,$1\n123456789012345679,$2\n", { p: [1, 2] }],
  ["title", "A title above the names", "Sales 2024\n\na,b\n1,2\n3,4\n", { a: [1, 3], b: [2, 4] }, true],
  ["title-lines", "Two lines of title above the names", "Sales 2024\nParis, all shops\na,b,c\n1,2,x\n3,4,y\n5,6,z\n", { a: [1, 3, 5], c: ["x", "y", "z"] }, true],
  ["dates-middle", "Dates: 03/2024/04, the year in the middle", "d,n\n03/2024/04,1\n25/2024/12,2\n", { d: ["2024-04-03", "2024-12-25"] }],
  ["dates-others", "Dates: another column says that the month is first", "d,sent,n\n03/04/2024,12/31/2024,1\n05/06/2024,01/15/2024,2\n", { d: ["2024-03-04", "2024-05-06"], sent: ["2024-12-31", "2024-01-15"] }],
];

/** The files that fixData can't finish alone: what stays, and what it says. */
const OPEN: Record<string, [Columns, RegExp]> = {
  "num-currencies": [{ p: ["€12", "$15", "€20"] }, /different units \(€, \$\)/],
  "num-percent": [{ p: ["45%", "0.45", "12%"] }, /different units \(%, none\)/],
  "dates-ambiguous": [{ d: ["2024-04-03", "2024-06-05"] }, /03\/04\/2024 can be read in two ways: they were read with the day first.*dates: \{ "d": "MM\/DD\/YYYY" \}/],
  "dates-two-ways": [{ d: ["2024-12-31", "2024-12-31", "2024-04-03"] }, /read with the day first/],
  "dates-time": [{ d: ["2024-01-31", "2024-02-01", "2024-02-02", "2024-02-03", "2024-02-04"] }, /10:30:00”: the time was left out/],
  "long-middle": [{ name: ["Ana", "Smith"], age: ["30", "John,41"] }, /joined in “age”/],
};

describe("fixData, one badly written file at a time", () => {
  for (const [id, title, text, wanted, says, options] of CASES) {
    it(`${id}: ${title}`, async () => {
      const read = await Dataset.fromText(text);
      const r = await fixData(read, null, { ...options, into: "new" });
      const rows = r.dataset.rows();
      const [columns, message] = wanted ? [wanted, null] : OPEN[id]!;
      for (const [name, values] of Object.entries(columns)) expect(rows.map((x) => x[name]), name).toEqual(values);
      const said = [...r.notes.map((n) => n.message), ...r.problemsFound.filter((p) => !p.fixed || p.toCheck).map((p) => p.text)].join(" ");
      if (says) expect(said).not.toBe("");
      if (message) expect(said).toMatch(message);
      // A repaired dataset has nothing left to repair, but what only the owner can decide.
      const again = await fixData(r.dataset, null, { into: "new" });
      expect(again.stepsApplied).toEqual([]);
      expect(again.dataset.rows()).toEqual(rows);
    });
  }

  it("the same repairs from the text of the file, when the reader understood nothing of it", async () => {
    for (const [id, , text, wanted, , options] of CASES) {
      if (options || !wanted || id === "num-codes" || id === "names-empty") continue;
      const raw = parseRawText(text, { separator: /^[^\n]*;/.test(text) ? ";" : ",", quoteChar: '"', headerPresent: true, skipRows: 0, skipFooterRows: 0, commentPrefix: null, trim: true });
      const steps = proposeFixes(raw).found.map((p) => p.step).filter((s): s is FixStep => !!s);
      const read = await reimportFixed(runFixSteps(raw, steps), "raw");
      if (!read.ok) throw new Error(`${id}: ${read.errors.join(" ")}`);
      for (const [name, values] of Object.entries(wanted)) {
        const c = read.commit.dataset.columns.find((x) => x.meta.name === name)!;
        expect(c.valid.map((_, i) => cellValue(c, i)), `${id}, ${name}`).toEqual(values);
      }
    }
  });
});

describe("fixData, the rest of the table", () => {
  it("keeps the types chosen when the file was read, and the rows left empty", async () => {
    const d = await Dataset.fromText("zip,p\n75011,$1\n69001,$2\n", { columns: [{ name: "zip", type: "Text" }] });
    expect((await fixData(d, null, { into: "new" })).dataset.rows()).toEqual([{ zip: "75011", p: 1 }, { zip: "69001", p: 2 }]);
    const empty = await Dataset.fromText("a,b\nx,$1\nNA,?\ny,$3\n");
    expect((await fixData(empty, null, { into: "new" })).dataset.rows()).toEqual([{ a: "x", b: 1 }, { a: null, b: null }, { a: "y", b: 3 }]);
  });

  it("an option decides what the file doesn't say", async () => {
    const d = await Dataset.fromText("d,p\n03/04/2024,€12\n05/06/2024,$15\n");
    const r = await fixData(d, null, { into: "new", dates: { d: "MM/DD/YYYY" }, units: { p: { "€": 1, $: 0.5 } } });
    expect(r.dataset.rows()).toEqual([{ d: "2024-03-04", p: 12 }, { d: "2024-05-06", p: 7.5 }]);
    expect(r.problemsFound.map((p) => [p.error, p.fixed, p.toCheck])).toEqual([["dates", true, false], ["units", true, false]]);
  });

  it("a number is never changed into another one", async () => {
    // Every cell keeps its value, or stays as it was written, or becomes missing with a note.
    for (const [cells, values] of [
      [["1.5", "3,5", "2.25"], [1.5, 3.5, 2.25]],
      [["1,234", "5,678", "9"], [1234, 5678, 9]],
      [["1.234,5", "12.345.678,9", "3"], [1234.5, 12345678.9, 3]],
      [["1 234", "56 789", "$3"], [1234, 56789, 3]],
    ] as Array<[string[], number[]]>) {
      const text = `p,q\n${cells.map((c, i) => `"${c}",$${i}`).join("\n")}\n`;
      expect((await fixData(await Dataset.fromText(text), null, { into: "new" })).dataset.rows().map((r) => r.p), text).toEqual(values);
    }
  });

  it("among dates, a date with a time keeps its date; the warnings of the fixed data are its own", async () => {
    const d = await Dataset.fromText("d,n\n2024-01-31 10:30:00,1\n25/12/2024,2\n2024-02-02,3\n2024-02-03,4\n2024-02-04,5\n");
    const r = await fixData(d, null, { into: "new" });
    expect(r.dataset.rows().map((x) => x.d)).toEqual(["2024-01-31", "2024-12-25", "2024-02-02", "2024-02-03", "2024-02-04"]);
    expect(r.notes.map((n) => n.message)).toEqual(["“2024-01-31 10:30:00”: the time was left out, because the column holds dates."]);
    expect(d.warnings.join(" ")).toMatch(/kept as text/);
    expect(r.dataset.warnings).toEqual([]);
  });
});
