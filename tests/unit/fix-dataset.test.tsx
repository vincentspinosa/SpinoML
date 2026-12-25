// @vitest-environment jsdom
/**
 * Plan MVP Improvement M4 part 2: Fix Dataset. The fix steps (pandas semantics checked against
 * pandas itself), "Needs fixing" from the scan, the Fix Dataset view, and csv-edge files that end
 * usable after Fix Dataset.
 */
import { beforeEach, describe, expect, it } from "vitest";
import "fake-indexeddb/auto";
import { spawnSync } from "node:child_process";
import { h } from "preact";
import { mount, until } from "../helpers/mount";
import { plainNumber, proposeFixes, runFixSteps, tableToCsv, type FixStep, type RawTable } from "../../src/preprocessing/fix/steps";
import { rawOf, textDataset } from "../../src/preprocessing/fix/raw-dataset";
import { commitAll, resetImport, scanning, selectFile, selectFiles, nameConflict } from "../../src/ui/pages/import/state";
import { forgetRemembered } from "../../src/ui/pages/import/memory";
import { adoptWorkspace, workspace } from "../../src/ui/store/workspace";
import { activeDataset, createWorkspace } from "../../src/workspace/workspace";
import { loadWorkspaceProject, saveWorkspaceProject } from "../../src/workspace/serialize";
import { addAllProposals, fixSteps, resetFix, runFixes, fixResult, fixDatasetId, loadFixScript } from "../../src/ui/pages/fix/state";
import { FixPage } from "../../src/ui/pages/fix/FixPage";
import { ImportPage } from "../../src/ui/pages/import/ImportPage";
import { sessionRecords, resetSessionForTests } from "../../src/registry/store";
import { needsFixingProblem, problemsFor } from "../../src/ui/components/DatasetProblems";

window.scrollTo = () => undefined;
Element.prototype.scrollTo = function () {} as never;
const q = (el: HTMLElement, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement | null;
const T = (columns: string[], rows: string[][]): RawTable => ({ columns, rows });

/** pandas on the same cells (refenv). */
function pandas(code: string): unknown {
  const py = spawnSync("python3", ["-c", `import json, pandas as pd, numpy as np\n${code}`], { encoding: "utf8" });
  if (py.status !== 0) throw new Error(py.stderr);
  return JSON.parse(py.stdout);
}

beforeEach(async () => {
  await commitAll();
  resetImport();
  resetFix();
  forgetRemembered();
  adoptWorkspace(createWorkspace());
  await resetSessionForTests();
});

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

  it("unify dates = pd.to_datetime(format=…) per format, ISO dates; ambiguous cells are listed and decided", () => {
    const cells = ["31/12/2024", "2024-01-05", "05/01/2024", "13/02/2023", "not a date"];
    const step: FixStep = { op: "unifyDates", column: "d", format: "DD/MM/YYYY", decisions: {} };
    const r = runFixSteps(T(["d"], cells.map((c) => [c])), [step]);
    const ref = pandas(
      `cells = ${JSON.stringify(cells)}\nout = []\nfor c in cells:\n    v = pd.to_datetime(c, format="%d/%m/%Y", errors="coerce")\n    if v is pd.NaT: v = pd.to_datetime(c, format="%Y-%m-%d", errors="coerce")\n    out.append(None if v is pd.NaT else v.strftime("%Y-%m-%d"))\nprint(json.dumps(out))`,
    ) as Array<string | null>;
    expect(r.table.rows.map((x) => x[0] || null)).toEqual(ref);
    // With MM/DD first, "05/01/2024" (May or January) is read by the main format; "31/12/2024" only one way.
    const amb = runFixSteps(T(["d"], [["05/01/2024"], ["2024/03/04"]]), [{ op: "unifyDates", column: "d", format: "YYYY-MM-DD", decisions: {} }]);
    expect(amb.notes[0]!.message).toContain("2024-01-05 or 2024-05-01");
    expect(amb.table.rows[1]![0]).toBe("2024-03-04");
    const decided = runFixSteps(T(["d"], [["05/01/2024"]]), [{ op: "unifyDates", column: "d", format: "YYYY-MM-DD", decisions: { "1": "2024-01-05" } }]);
    expect(decided.table.rows[0]![0]).toBe("2024-01-05");
  });

  it("unify missing = replace(tokens, NaN); drop empty = dropna(how='all') rows then columns", () => {
    const rows = [["1", "NA", ""], ["", "", ""], ["?", "x", ""], ["4", "null", ""]];
    const r = runFixSteps(T(["a", "b", "c"], rows), [{ op: "unifyMissing", tokens: ["NA", "?", "null"], column: null }, { op: "dropEmpty" }]);
    const ref = pandas(
      `df = pd.DataFrame(${JSON.stringify(rows)}, columns=["a","b","c"]).replace(["NA","?","null",""], np.nan)\ndf = df.dropna(how="all").dropna(axis=1, how="all")\nprint(json.dumps({"cols": list(df.columns), "rows": [[("" if v != v else v) for v in r] for r in df.values.tolist()]}))`,
    ) as { cols: string[]; rows: string[][] };
    expect(r.table.columns).toEqual(ref.cols);
    expect(r.table.rows).toEqual(ref.rows);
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
    expect(() => runFixSteps(T(["v"], [["1"]]), [{ op: "redecode", encoding: "windows-1252" }])).toThrow("no longer in memory");
  });

  it("proposals: one per problem, with the fix pre-filled", () => {
    const t = T(["id", "", "price", "when", "ok"], [
      ["1", "x", "1 234,5", "31/12/2024", "yes"],
      ["2", "y", "12,0", "2024-01-02", "N"],
      ["3", "z", "7,25", "01/02/2024", "true", "extra"],
      ["4", "NA", "8,5", "15/03/2024", "no"],
    ]);
    const p = proposeFixes(t);
    expect(p.map((x) => x.id)).toEqual(["ragged", "headers", "missing", "number-price", "dates-when", "bool-ok"]);
    expect(p.find((x) => x.id === "number-price")!.step).toEqual({ op: "normalizeNumbers", column: "price", decimal: ",", thousands: " " });
    expect(p.find((x) => x.id === "dates-when")!.step).toMatchObject({ op: "unifyDates", format: "DD/MM/YYYY" });
    expect(proposeFixes(T(["a"], [["1"], ["2"]]))).toEqual([]);
  });

  it("raw table ⇄ dataset; the table is written back as CSV", async () => {
    const ds = await textDataset(T(["a", "b"], [["1", "x"], ["", "y", "z"]]), "t");
    expect(ds.columns.map((c) => c.meta.storedType)).toEqual(["Text", "Text"]);
    expect(rawOf(ds).rows).toEqual([["1", "x"], ["", "y,z"]]);
    expect(tableToCsv(T(["a", "b"], [["1,5", 'say "hi"']]))).toBe('a,b\n"1,5","say ""hi"""\n');
  });
});

describe("Needs fixing and the Fix Dataset view", () => {
  const RAGGED = "id,price,city\n1,10,Paris\n2,20,Lyon,extra\n3,30,Nice\n";

  it("a file that cannot be typed is imported, marked Needs fixing, then fixed in memory (no new dataset)", async () => {
    const imp = mount(h(ImportPage, {}));
    await imp.act(async () => {
      await selectFile(new File([RAGGED], "shops.csv"));
    });
    await until(() => !scanning.value && workspace.value.order.length === 1);
    await imp.act(() => undefined);
    const id = workspace.value.order[0]!;
    const e = workspace.value.datasets.get(id)!;
    expect(e.needsFixing!.reasons.join(" ")).toMatch(/field/i);
    expect(e.needsFixing!.raw.rows[1]).toEqual(["2", "20", "Lyon", "extra"]);
    expect(q(imp.el, "scan-needs-fixing")!.textContent).toContain("Needs fixing");
    expect(q(imp.el, "scan-success")).toBeNull();
    imp.unmount();
    expect(problemsFor(e, () => [{ id: "other", text: "x", fix: null }]).map((p) => p.id)).toEqual(["needs-fixing"]);
    expect(needsFixingProblem({})).toBeNull();
    // It survives the session file.
    const round = (await loadWorkspaceProject(await saveWorkspaceProject(workspace.value, { name: "t" }))).workspace;
    expect(round.datasets.get(id)!.needsFixing!.raw.rows.length).toBe(3);

    const datasetsBefore = sessionRecords.value.filter((r) => r.type === "dataset").length;
    const m = mount(h(FixPage, {}));
    expect((q(m.el, "fix-dataset") as HTMLSelectElement).value).toBe(id);
    expect(q(m.el, "fix-proposal-ragged")).not.toBeNull();
    await m.act(() => q(m.el, "fix-add-ragged")!.click());
    expect(fixSteps.value).toEqual([{ op: "ragged", mode: "join" }]);
    await m.act(() => {
      (q(m.el, "fix-step-1-mode") as HTMLSelectElement).value = "drop";
      q(m.el, "fix-step-1-mode")!.dispatchEvent(new Event("change"));
    });
    await m.act(async () => {
      await runFixes();
    });
    const fixed = workspace.value.datasets.get(id)!;
    expect(fixed.needsFixing).toBeUndefined();
    expect(fixed.fixedBy).toBe("Fix — shops.csv 1");
    expect(activeDataset(workspace.value, id).columns.map((c) => c.meta.storedType)).toEqual(["Integer", "Integer", "Text"]);
    expect(activeDataset(workspace.value, id).rowIds.length).toBe(2);
    expect(q(m.el, "fix-ok")!.textContent).toContain("Fix — shops.csv 1");
    expect(q(m.el, "fix-notes")!.textContent).toContain("Row 2 dropped");
    await until(() => sessionRecords.value.some((r) => r.type === "fixScript"));
    expect(sessionRecords.value.filter((r) => r.type === "dataset").length).toBe(datasetsBefore);
    m.unmount();
  });

  it("a script that still leaves the file unreadable keeps Needs fixing and says why; a fix script reloads", async () => {
    await selectFile(new File([RAGGED], "shops.csv"));
    await until(() => !scanning.value && workspace.value.order.length === 1);
    const id = workspace.value.order[0]!;
    fixDatasetId.value = id;
    fixSteps.value = [{ op: "renameHeaders" }];
    expect(await runFixes()).toBe(false);
    expect(workspace.value.datasets.get(id)!.needsFixing).toBeDefined();
    expect(fixResult.value!.reasons.length).toBeGreaterThan(0);
    loadFixScript({ format: "spinoml-fix-script", formatVersion: "1.0.0", name: "Mine", datasetName: "shops.csv", steps: [{ op: "ragged", mode: "join" }] });
    expect(await runFixes()).toBe(true);
    expect(workspace.value.datasets.get(id)!.fixedBy).toBe("Mine");
  });

  it("a clean import of the same file (Replace) clears Needs fixing", async () => {
    await selectFile(new File([RAGGED], "shops.csv"));
    await until(() => !scanning.value && workspace.value.order.length === 1);
    const id = workspace.value.order[0]!;
    expect(workspace.value.datasets.get(id)!.needsFixing).toBeDefined();
    void until(() => nameConflict.value !== null).then(() => nameConflict.value!.answer("replace"));
    await selectFiles([new File(["id,price,city\n10,10,Paris\n11,20,Lyon\n"], "shops.csv")]);
    await until(() => !scanning.value && !workspace.value.datasets.get(id)!.needsFixing);
    expect(workspace.value.order).toEqual([id]);
    expect(activeDataset(workspace.value, id).columns[0]!.meta.storedType).toBe("Integer");
  });

  it("csv-edge files end usable after Fix Dataset with the proposed fixes", async () => {
    const edge: Array<[string, string]> = [
      ["comma-decimal.csv", "id;amount;when\n1;1 234,50 €;31/12/2024\n2;99,90 €;2024-01-05\n3;12,00 €;13/02/2023\n4;n/a;15/03/2024\n"],
      ["long-row.csv", "a,b,c\n10,20,x\n40,50,y,z\n"],
      ["mixed-dates.csv", "id,when\n10,31/12/2024\n11,2024-01-05\n12,13/02/2023\n"],
    ];
    for (const [name, text] of edge) {
      resetImport();
      resetFix();
      adoptWorkspace(createWorkspace());
      await selectFile(new File([text], name));
      await until(() => !scanning.value && workspace.value.order.length === 1);
      const id = workspace.value.order[0]!;
      fixDatasetId.value = id;
      addAllProposals();
      expect(fixSteps.value.length, name).toBeGreaterThan(0);
      expect(await runFixes(), `${name}: ${fixResult.value?.reasons.join(" ")} ${fixResult.value?.message}`).toBe(true);
      const ds = activeDataset(workspace.value, id);
      if (name === "comma-decimal.csv") {
        expect(ds.columns.map((c) => c.meta.storedType)).toEqual(["Integer", "Float", "Date"]);
        expect(ds.columns[1]!.values[0]).toBe(1234.5);
        expect(ds.columns[2]!.values.slice(0, 2)).toEqual(["2024-12-31", "2024-01-05"]);
      }
      if (name === "long-row.csv") expect(ds.columns[2]!.values).toEqual(["x", "y,z"]);
      if (name === "mixed-dates.csv") expect(ds.columns[1]!.values).toEqual(["2024-12-31", "2024-01-05", "2023-02-13"]);
    }
  });
});
