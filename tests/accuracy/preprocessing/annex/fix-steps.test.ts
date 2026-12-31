/** The repairs of a badly written file (`fixData`), checked against pandas itself. */
import { describe, expect, it } from "vitest";
import { spawnSync } from "node:child_process";
import { plainNumber, proposeFixes, runFixSteps, tableToCsv, type FixStep, type RawTable } from "../../../../src/preprocessing/fix/steps";
import { rawOf, textDataset } from "../../../../src/preprocessing/fix/raw-dataset";

const T = (columns: string[], rows: string[][]): RawTable => ({ columns, rows });

/** pandas on the same cells (refenv). */
function pandas(code: string): unknown {
  const py = spawnSync("python3", ["-c", `import json, pandas as pd, numpy as np\n${code}`], { encoding: "utf8" });
  if (py.status !== 0) throw new Error(py.stderr);
  return JSON.parse(py.stdout);
}

describe("fix steps (pandas semantics)", () => {
  it("to number = clean the spelling, then pd.to_numeric(errors='coerce')", () => {
    const cells = ["1 234,50", "€ 99,90", "12%", "(3,5)", "abc", "", "1.234,5", "7"];
    const r = runFixSteps(T(["x"], cells.map((c) => [c])), [{ op: "toNumber", column: "x", decimal: ",", thousands: " " }]);
    const ours = r.table.rows.map((row) => (row[0] === "" ? null : Number(row[0])));
    // pandas reads the cleaned spellings exactly as we wrote them; what it cannot read becomes NaN.
    const cleaned = cells.map((c) => plainNumber(c, ",", " ") ?? c);
    const ref = pandas(`s = pd.to_numeric(pd.Series(${JSON.stringify(cleaned)}).replace("", np.nan), errors="coerce")\nprint(json.dumps([None if v != v else float(v) for v in s]))`) as Array<number | null>;
    expect(ours).toEqual(ref);
    expect(ours).toEqual([1234.5, 99.9, 12, -3.5, null, null, null, 7]);
    expect(r.types).toEqual({ x: "Float" });
    expect(r.notes.map((n) => [n.row, n.value])).toEqual([
      [5, "abc"],
      [7, "1.234,5"],
    ]);
  });

  it("unify dates = pd.to_datetime(format=…) per format, ISO dates; a cell that reads in two ways: the month is beside the year", () => {
    const cells = ["31/12/2024", "2024-01-05", "05/01/2024", "13/02/2023", "not a date"];
    const step: FixStep = { op: "unifyDates", column: "d", format: "DD/MM/YYYY" };
    const r = runFixSteps(T(["d"], cells.map((c) => [c])), [step]);
    const ref = pandas(
      `cells = ${JSON.stringify(cells)}\nout = []\nfor c in cells:\n    v = pd.to_datetime(c, format="%d/%m/%Y", errors="coerce")\n    if v is pd.NaT: v = pd.to_datetime(c, format="%Y-%m-%d", errors="coerce")\n    out.append(None if v is pd.NaT else v.strftime("%Y-%m-%d"))\nprint(json.dumps(out))`,
    ) as Array<string | null>;
    expect(r.table.rows.map((x) => x[0] || null)).toEqual(ref);
    // With MM/DD first, "05/01/2024" (May or January) is read by the main format; "31/12/2024" only one way.
    const amb = runFixSteps(T(["d"], [["05/01/2024"], ["2024/03/04"]]), [{ op: "unifyDates", column: "d", format: "YYYY-MM-DD" }]);
    // As pandas with dayfirst=True.
    expect(amb.table.rows.map((x) => x[0])).toEqual(pandas(`print(json.dumps([pd.to_datetime("05/01/2024", dayfirst=True).strftime("%Y-%m-%d"), pd.to_datetime("2024/03/04", format="%Y/%m/%d").strftime("%Y-%m-%d")]))`));
  });

  it("unify missing = replace(tokens, NaN)", () => {
    const rows = [["1", "NA", ""], ["", "", ""], ["?", "x", ""], ["4", "null", ""]];
    const r = runFixSteps(T(["a", "b", "c"], rows), [{ op: "unifyMissing", tokens: ["NA", "?", "null"], column: null }]);
    const ref = pandas(
      `df = pd.DataFrame(${JSON.stringify(rows)}, columns=["a","b","c"]).replace(["NA","?","null",""], np.nan)\nprint(json.dumps({"cols": list(df.columns), "rows": [[("" if v != v else v) for v in r] for r in df.values.tolist()]}))`,
    ) as { cols: string[]; rows: string[][] };
    expect(r.table.columns).toEqual(ref.cols);
    expect(r.table.rows).toEqual(ref.rows);
  });

  it("units = the number times what its unit is worth", () => {
    const cells = ["3 kg", "3kg", "11 lb", "-$2", "1,000.5 kg", "7", "box", ""];
    const r = runFixSteps(T(["w"], cells.map((c) => [c])), [{ op: "convertUnits", column: "w", units: { kg: 1, lb: 0.4536, $: 2 }, decimal: ".", thousands: "," }]);
    const ref = pandas(
      `s = pd.Series(${JSON.stringify(cells)})\nx = s.str.replace("[,$]", "", regex=True).str.extract(r"^(-?[0-9.]+) ?(kg|lb)?$")\nk = np.where(s.str.contains("$", regex=False), 2, x[1].map({"kg": 1, "lb": 0.4536}).fillna(1))\nv = pd.to_numeric(x[0]) * k\nprint(json.dumps([None if a != a else a for a in v]))`,
    ) as Array<number | null>;
    r.table.rows.forEach((row, i) => (ref[i] === null ? expect(row[0]).toBe("") : expect(Number(row[0])).toBeCloseTo(ref[i]!, 12)));
    expect(r.notes.map((n) => [n.row, n.value])).toEqual([[7, "box"]]);
  });

  it("ragged rows: pad, drop or join; headers renamed; booleans unified; one cell edited; decimals", () => {
    const t = T(["a", "b", "b", ""], [["1", "2"], ["1", "2", "3", "4", "5"], ["1", "2", "3", "4"]]);
    expect(runFixSteps(t, [{ op: "ragged", mode: "pad" }]).table.rows[0]).toEqual(["1", "2", "", ""]);
    expect(runFixSteps(t, [{ op: "ragged", mode: "drop" }]).table.rows).toEqual([["1", "2", "3", "4"]]);
    expect(runFixSteps(t, [{ op: "ragged", mode: "join" }]).table.rows[1]).toEqual(["1", "2", "3", "4,5"]);
    expect(runFixSteps(t, [{ op: "renameHeaders" }]).table.columns).toEqual(["a", "b", "b_2", "column_4"]);
    const b = runFixSteps(T(["v"], [["Yes"], ["n"], ["TRUE"], ["maybe"]]), [{ op: "unifyBooleans", column: "v", trueTokens: ["yes", "true"], falseTokens: ["n", "no"] }]);
    expect(b.table.rows.map((r) => r[0])).toEqual(["true", "false", "true", ""]);
    expect(runFixSteps(T(["v"], [["1"], ["2.5"]]), [{ op: "toDecimal", column: "v" }]).table.rows).toEqual([["1.0"], ["2.5"]]);
    expect(runFixSteps(T(["v"], [["1"], ["2"]]), [{ op: "editCell", row: 2, column: "v", value: "9" }]).table.rows).toEqual([["1"], ["9"]]);
    expect(() => runFixSteps(T(["v"], [["1"]]), [{ op: "editCell", row: 5, column: "v", value: "9" }])).toThrow("Step 1: Row 5");
  });

  it("proposals: one per problem, with the fix pre-filled", () => {
    const t = T(["id", "", "price", "when", "ok"], [
      ["1", "x", "1 234,5", "31/12/2024", "yes"],
      ["2", "y", "12,0", "2024-01-02", "N"],
      ["3", "z", "7,25", "01/02/2024", "true", "extra"],
      ["4", "NA", "8,5", "15/03/2024", "no"],
    ]);
    const p = proposeFixes(t).found;
    expect(p.map((x) => [x.error, x.column])).toEqual([["rows", null], ["names", null], ["missing", null], ["numbers", "price"], ["dates", "when"], ["booleans", "ok"]]);
    expect(p.find((x) => x.error === "numbers")!.step).toEqual({ op: "normalizeNumbers", column: "price", decimal: ",", thousands: " " });
    expect(p.find((x) => x.error === "dates")!.step).toMatchObject({ op: "unifyDates", format: "DD/MM/YYYY" });
    expect(proposeFixes(T(["a"], [["1"], ["2"]])).found).toEqual([]);
  });

  it("raw table ⇄ dataset; the table is written back as CSV", async () => {
    const ds = await textDataset(T(["a", "b"], [["1", "x"], ["", "y", "z"]]), "t");
    expect(ds.columns.map((c) => c.meta.storedType)).toEqual(["Text", "Text"]);
    expect(rawOf(ds).rows).toEqual([["1", "x"], ["", "y,z"]]);
    expect(tableToCsv(T(["a", "b"], [["1,5", 'say "hi"']]))).toBe('a,b\n"1,5","say ""hi"""\n');
  });
});
