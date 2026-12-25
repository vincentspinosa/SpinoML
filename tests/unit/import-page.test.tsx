// @vitest-environment jsdom
/** UI plan U6 part 1: import logic and the rebuilt Import page. */
import { describe, expect, it, beforeEach } from "vitest";
import { h } from "preact";
import { mount, until } from "../helpers/mount";
import { defaultDraftSettings, engineSettings, naProposals, reconcileOverrides, runImport, uniqueDatasetId, applyColumnChoices, choiceProblems } from "../../src/ui/pages/import/run-import";
import { commitImport, importFile, outcome, resetImport, selectFile, selectFiles, setColumnChoice, setTypeOverride, typeOverrides, lastCommitted, scanning, setDraft, files, switchFile, applyToSameHeader, commitAll, nameConflict, setNumericRule, currentFile, reconfirm, numericChoices } from "../../src/ui/pages/import/state";
import { forgetRemembered, rememberedImports } from "../../src/ui/pages/import/memory";
import { headBytes, numericPolicyOf, DEFAULT_NUMERIC_CHOICES } from "../../src/ui/pages/import/run-import";
import { ImportPage } from "../../src/ui/pages/import/ImportPage";
import { workspace, defaultDatasetId, adoptWorkspace } from "../../src/ui/store/workspace";
import { activeDataset, createWorkspace } from "../../src/workspace/workspace";


window.scrollTo = () => undefined;
Element.prototype.scrollTo = function () {} as never;
const enc = (s: string) => new TextEncoder().encode(s);
const EU = "id;prix;poids;actif\n1;1 234,50;3,5 kg;oui\n2;99,90;12 kg;non\n3;2 000,00;0,8 kg;oui\n";
const q = (el: HTMLElement, id: string) => el.querySelector(`[data-testid="${id}"]`) as HTMLElement;

beforeEach(async () => {
  await commitAll();
  resetImport();
  forgetRemembered();
  adoptWorkspace(createWorkspace());
});

describe("import logic", () => {
  it("draft → engine settings: auto unless set by hand", () => {
    const d = defaultDraftSettings();
    expect(engineSettings(d)).toMatchObject({ encoding: "auto", separator: "auto", header: "auto", decimal: "auto", thousands: "auto", commentPrefix: null });
    const m = engineSettings({ ...d, separator: { mode: "manual", value: ";" }, header: { mode: "manual", value: false }, commentPrefix: "#" });
    expect(m).toMatchObject({ separator: ";", header: "absent", commentPrefix: "#" });
  });

  it("detects the European format and applies overrides on a second commit", async () => {
    const out = await runImport(enc(EU), defaultDraftSettings(), {}, "eu");
    expect(out.base.ok).toBe(true);
    expect(out.inferred.get("prix")).toBe("Float");
    expect(out.inferred.get("actif")).toBe("Boolean");
    const o = await runImport(enc(EU), defaultDraftSettings(), { id: { type: "Categorical", baseType: "Integer", convertFailuresToMissing: false } }, "eu");
    expect(o.final!.ok && o.final!.dataset.columns[0]!.meta.storedType).toBe("Categorical");
  });

  it("overrides survive a re-scan only for the same column and type family", () => {
    const r = reconcileOverrides(
      { a: { type: "Float", baseType: "Integer", convertFailuresToMissing: false }, b: { type: "Text", baseType: "Integer", convertFailuresToMissing: false }, gone: { type: "Text", baseType: "Text", convertFailuresToMissing: false } },
      new Map([["a", "Float"], ["b", "Categorical"]] as const),
    );
    expect(Object.keys(r.kept)).toEqual(["a"]);
    expect(r.dropped).toEqual([{ name: "b", reason: "family" }, { name: "gone", reason: "missing" }]);
  });

  it("NA proposals are counted, never applied", async () => {
    const out = await runImport(enc("a,b\n1,?\n-999,-999\n-999,?\n999,1\n"), defaultDraftSettings(), {}, "x");
    if (!out.base.ok) throw new Error("scan");
    // "?" is a factory NA token (MVP plan 4.2 case 16); "-999" twice in a (a code), once in b; "999" once (an ordinary value).
    expect(naProposals(out.base.scan, defaultDraftSettings().missingTokens)).toEqual([{ token: "-999", count: 2, columns: ["a"] }]);
  });

  it("renames, exclusions, ids", async () => {
    const out = await runImport(enc("a,b\n1,2\n"), defaultDraftSettings(), {}, "x");
    const ds = out.final!.ok ? out.final!.dataset : null!;
    expect(choiceProblems(["a", "b"], { a: { include: true, rename: "b" } })).toEqual(["Two columns would have the same name: b."]);
    const r = await applyColumnChoices(ds, { a: { include: false, rename: "a" }, b: { include: true, rename: "B" } });
    expect(r.columns.map((c) => c.meta.name)).toEqual(["B"]);
    expect(r.fingerprint).not.toBe(ds.fingerprint);
    expect(uniqueDatasetId(createWorkspace(), "My Data (v2).csv")).toBe("my-data-v2");
  });
});

describe("Import page", () => {
  it("scans on selection, shows findings and options, changes a type, commits", async () => {
    const m = mount(h(ImportPage, {}));
    await m.act(async () => {
      await selectFile(new File([EU], "eu.csv", { type: "text/csv" }));
    });
    expect(q(m.el, "import-findings").textContent).toContain("3 rows and 4 columns");
    expect(q(m.el, "imp-separator").textContent).toContain("Semicolon");
    expect((q(m.el, "imp-rename-1") as HTMLInputElement).value).toBe("prix");
    expect(q(m.el, "imp-col-1").textContent).toContain("Float");
    expect(q(m.el, "imp-col-3").textContent).toContain("Boolean");
    expect(q(m.el, "imp-likely-ids").textContent).toContain("Likely ID column (index 1): id");
    // Type override → re-scan with the override.
    await m.act(() => {
      setTypeOverride("id", "Categorical", "Integer");
    });
    await until(() => !scanning.value && !!outcome.value?.final?.ok && outcome.value.final.dataset.columns[0]!.meta.storedType === "Categorical");
    // Rename a column: the imported dataset follows (Plan MVP Improvement M4.2: every column is imported).
    await m.act(() => {
      setColumnChoice("actif", { rename: "active" });
    });
    await until(() => lastCommitted.value !== null && !scanning.value && workspace.value.datasets.get("eu") !== undefined && activeDataset(workspace.value, "eu").columns.some((c) => c.meta.name === "active"));
    await m.act(() => undefined);
    const id = defaultDatasetId(workspace.value)!;
    expect(id).toBe("eu");
    const e = workspace.value.datasets.get(id)!;
    expect(e.name).toBe("eu.csv");
    expect(e.importRecord!.source.byteLength).toBe(enc(EU).length);
    expect(e.importRecord!.settings.separator).toBe(";");
    expect(activeDataset(workspace.value, id).columns.map((c) => c.meta.name)).toEqual(["id", "prix", "poids", "active"]);
    // One dataset, however many scans (no copy per re-import).
    expect(workspace.value.order).toEqual(["eu"]);
    expect(q(m.el, "scan-success").textContent).toContain("updated in session memory");
    expect(q(m.el, "commit-ok").textContent).toContain("prix: Float");
    expect(q(m.el, "commit-ok").textContent).toContain("id: Categorical");
    m.unmount();
  });

  it("reports conversion failures and imports them as missing only when asked", async () => {
    const m = mount(h(ImportPage, {}));
    await m.act(async () => {
      await selectFile(new File(["n,s\n1,a\n2,b\n"], "f.csv"));
    });
    await m.act(() => setTypeOverride("s", "Float", "Text"));
    await until(() => !scanning.value && outcome.value?.final?.ok === false);
    await m.act(() => undefined);
    expect(q(m.el, "imp-fail-1").textContent).toContain("2 invalid numeric token(s)");
    expect(q(m.el, "imp-fail-1").textContent).not.toContain("P-05");
    expect(q(m.el, "scan-failed").textContent).toContain("Scan failed because of");
    await m.act(() => (q(m.el, "imp-lossy-1") as HTMLInputElement).click());
    await until(() => !scanning.value && outcome.value?.final?.ok === true);
    expect(typeOverrides.value.s!.convertFailuresToMissing).toBe(true);
    m.unmount();
  });

  it("a scan imports at once; manual options re-scan and update the same dataset", async () => {
    await selectFile(new File(["# note\nx|y\n1|2\n"], "two.csv"));
    setDraft({ commentPrefix: "#" });
    await until(() => !scanning.value && !!outcome.value?.base.ok && outcome.value.base.scan.columnNames.join() === "x,y");
    await commitImport();
    expect(workspace.value.order).toEqual(["two"]);
    expect(activeDataset(workspace.value, "two").columns.map((c) => c.meta.name)).toEqual(["x", "y"]);
    expect(importFile.value!.name).toBe("two.csv");
  });

  it("same file name: number it, replace the dataset, or cancel", async () => {
    await selectFile(new File(["a,b\n1,2\n"], "sales.csv"));
    await until(() => !scanning.value && workspace.value.order.length === 1);
    const ask = (answer: "number" | "replace" | "cancel") =>
      until(() => nameConflict.value !== null).then(() => nameConflict.value!.answer(answer));
    let p = selectFiles([new File(["a,b\n3,4\n"], "sales.csv")]);
    await ask("number");
    await p;
    await until(() => !scanning.value && workspace.value.order.length === 2);
    expect([...workspace.value.datasets.values()].map((e) => e.name)).toContain("sales 2.csv");
    p = selectFiles([new File(["a,b\n5,6\n"], "sales.csv")]);
    await ask("replace");
    await p;
    await until(() => !scanning.value && String(activeDataset(workspace.value, "sales").columns[0]!.values[0]) === "5");
    expect(workspace.value.order.length).toBe(2);
    p = selectFiles([new File(["a,b\n7,8\n"], "sales.csv")]);
    await ask("cancel");
    await p;
    expect(workspace.value.order.length).toBe(2);
    expect(String(activeDataset(workspace.value, "sales").columns[0]!.values[0])).toBe("5");
  });
});

describe("U6 part 2", () => {
  it("numeric policies: counted per column, decided per column or globally, never applied by default", async () => {
    const csv = "v,w\n1e-400,1\n0.12345678901234567890123,2\n3,3\n";
    const out = await runImport(enc(csv), defaultDraftSettings(), {}, "n");
    expect(out.base.ok).toBe(true);
    expect(out.numericIssues.v!.underflow).toEqual({ count: 1, examples: ["1e-400"] });
    expect(out.numericIssues.v!.excess.count).toBe(1);
    expect(out.final!.ok).toBe(false);
    const pol = numericPolicyOf({ global: { underflow: true, excess: false, invalid: false }, columns: { v: { excess: true } } }, ["v", "w"], []);
    expect(pol.acceptUnderflowColumns).toEqual(["v", "w"]);
    expect(pol.acceptExcessPrecisionColumns).toEqual(["v"]);
    const ok = await runImport(enc(csv), defaultDraftSettings(), {}, "n", { global: { underflow: true, excess: true, invalid: false }, columns: {} });
    expect(ok.final!.ok).toBe(true);
    // On the page
    const m = mount(h(ImportPage, {}));
    await m.act(async () => {
      await selectFile(new File([csv], "n.csv"));
    });
    expect(q(m.el, "imp-numeric").textContent).toContain("1 too small:");
    expect(workspace.value.order).toEqual([]);
    await m.act(() => setNumericRule(null, "underflow", true));
    await m.act(() => setNumericRule("v", "excess", true));
    await until(() => !scanning.value && outcome.value?.final?.ok === true);
    await m.act(() => undefined);
    await until(() => workspace.value.order.length === 1);
    m.unmount();
  });

  it("remembered settings: reapplied for the same header, lossy choices re-confirmed, skipped when columns changed", async () => {
    await selectFile(new File(["a;b\n1;x\n2;y\n"], "site.csv"));
    setDraft({ separator: { mode: "manual", value: ";" } });
    await until(() => !scanning.value && !!outcome.value?.base.ok);
    setTypeOverride("b", "Float", "Text", true);
    await until(() => !scanning.value && outcome.value?.final?.ok === true);
    await commitImport();
    const rec = rememberedImports.value["site.csv"]!;
    expect(rec.lossy).toEqual([{ column: "b", kind: "convert" }]);
    expect(rec.overrides.b!.convertFailuresToMissing).toBe(false);
    // Same name, same header → reapplied; the lossy conversion waits for confirmation.
    const replace = () => void until(() => nameConflict.value !== null).then(() => nameConflict.value!.answer("replace"));
    replace();
    await selectFile(new File(["a;b\n5;z\n"], "site.csv"));
    const f = currentFile.value!;
    expect(f.reapplied!.status).toBe("applied");
    expect(f.reapplied!.items.join(" ")).toContain("b → Float");
    expect(outcome.value!.final!.ok).toBe(false);
    reconfirm(f.reapplied!.reconfirm[0]!);
    await until(() => !scanning.value && outcome.value?.final?.ok === true);
    // Same name, other columns → not reapplied.
    replace();
    await selectFile(new File(["a;b;c\n1;2;3\n"], "site.csv"));
    expect(currentFile.value!.reapplied!.status).toBe("header-changed");
    expect(typeOverrides.value).toEqual({});
  });

  it("multi-file: cards, settings shared only with the same header, add all", async () => {
    const m = mount(h(ImportPage, {}));
    await m.act(async () => {
      await selectFiles([new File(["x,y\n1,2\n"], "2024.csv"), new File(["x,y\n3,4\n"], "2025.csv"), new File(["p,q,r\n1,2,3\n"], "other.csv")]);
    });
    expect(files.value.length).toBe(3);
    expect(q(m.el, "imp-file-cards").textContent).toContain("2025.csv");
    expect(q(m.el, "imp-card-2").textContent).toContain("other columns");
    await m.act(() => setColumnChoice("y", { rename: "target" }));
    let r: { applied: string[]; different: string[] } = { applied: [], different: [] };
    await m.act(async () => {
      r = await applyToSameHeader();
    });
    expect(r).toEqual({ applied: ["2025.csv"], different: ["other.csv"] });
    expect(files.value[1]!.choices.y!.rename).toBe("target");
    expect(files.value[2]!.choices).toEqual({});
    await m.act(async () => {
      await commitAll();
    });
    expect(workspace.value.order).toEqual(["2024", "2025", "other"]);
    expect(workspace.value.datasets.get("2025")!.versions[0]!.dataset.columns.map((c) => c.meta.name)).toEqual(["x", "target"]);
    switchFile(files.value[0]!.key);
    expect(importFile.value!.name).toBe("2024.csv");
    m.unmount();
  });

  it("large files: preview cut on a whole line, none for UTF-16", () => {
    const big = enc("a,b\n" + "1,2\n".repeat(200));
    const head = headBytes(big, 100)!;
    expect(head[head.length - 1]).toBe(0x0a);
    expect(head.length).toBeLessThanOrEqual(100);
    expect(headBytes(enc("a\n1\n"), 100)).toBeNull();
    expect(headBytes(new Uint8Array([0xff, 0xfe, ...big]), 100)).toBeNull();
    expect(numericChoices.value).toEqual(DEFAULT_NUMERIC_CHOICES);
  });
});
