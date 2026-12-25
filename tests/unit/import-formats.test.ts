/** Phase 4 import options (Audit 01 IMP-02 … IMP-13) with explainable detection. */
import { describe, expect, it } from "vitest";
import { scanDataset } from "../../src/preprocessing/import/scan";
import { commitScan, type CommitOptions } from "../../src/preprocessing/import/commit";
import {
  detectNumberFormat,
  detectNumericAffix,
  normalizeNumberToken,
} from "../../src/preprocessing/import/number-format";

async function load(text: string, scanOpts: Partial<Parameters<typeof scanDataset>[1]> = {}, commit: Partial<CommitOptions> = {}) {
  const scan = scanDataset(text, { separator: "", header: "present", ...scanOpts });
  const r = await commitScan(scan, {
    datasetId: "d",
    raggedPolicy: "reject",
    idColumnPolicy: "do_not_delete",
    ...commit,
  });
  if (!r.ok) throw new Error(r.errors.join("; "));
  const col = (name: string) => r.dataset.columns.find((c) => c.meta.name === name)!;
  return { scan, r, col };
}

describe("number formats", () => {
  it("normalizes locale numbers only when the grouping is well formed", () => {
    expect(normalizeNumberToken("1 234,50", { decimal: ",", thousands: " " })).toBe("1234.50");
    expect(normalizeNumberToken("1\u202f234,5", { decimal: ",", thousands: " " })).toBe("1234.5");
    expect(normalizeNumberToken("1.234.567", { decimal: ",", thousands: "." })).toBe("1234567");
    expect(normalizeNumberToken("12.34.5", { decimal: ",", thousands: "." })).toBeNull();
    expect(normalizeNumberToken("1,234.5", { decimal: ".", thousands: "," })).toBe("1234.5");
    expect(normalizeNumberToken("1,5", { decimal: ".", thousands: null })).toBeNull();
    expect(normalizeNumberToken("€1.200,00", { decimal: ",", thousands: "." }, { prefix: "€", suffix: "" })).toBe("1200.00");
  });

  it("detection explains itself; on ambiguous evidence it takes the best guess, marked (MVP D4)", () => {
    const eu = detectNumberFormat(["1 234,5", "3,25", "12"], ";");
    expect(eu.decimal).toMatchObject({ value: ",", confidence: 1 });
    expect(eu.thousands.value).toBe(" ");
    expect(eu.decimal.evidence).toContain("3,25");
    const amb = detectNumberFormat(["1,234", "5,678"], ";");
    expect(amb.decimal.confidence).toBeLessThan(1);
    // Best guess applied, shown as ambiguous with the other reading one click away (D4).
    expect(amb.thousands.value).toBe(",");
    expect(amb.thousands.confidence).toBeLessThan(1);
    expect(amb.thousands.evidence).toContain("1,234");
    // Free text and version strings are not evidence.
    expect(detectNumberFormat(["Room 3,5", "v1.2,4", "2.5"], ",").decimal.value).toBe(".");
  });

  it("affixes: currency, % and units are stripped; codes are not", () => {
    const fmt = { decimal: "." as const, thousands: null };
    expect(detectNumericAffix(["12%", "3.5%"], fmt)?.value).toEqual({ prefix: "", suffix: "%" });
    expect(detectNumericAffix(["3.5 kg", "12 kg"], fmt)?.value).toEqual({ prefix: "", suffix: " kg" });
    expect(detectNumericAffix(["$12", "$7.5"], fmt)?.value).toEqual({ prefix: "$", suffix: "" });
    expect(detectNumericAffix(["Q1", "Q2", "Q3"], fmt)).toBeNull();
    expect(detectNumericAffix(["3 kg", "500 g"], fmt)).toBeNull(); // mixed units
  });
});

describe("commit with formats", () => {
  it("European CSV: ';', decimal comma, space thousands, units, %, oui/non", async () => {
    const text = "id;prix;poids;taux;actif\n1;1 234,50;3,5 kg;12 %;oui\n2;99,90;12 kg;7,5 %;non\n3;2 000,00;0,8 kg;0 %;oui\n";
    const { scan, r, col } = await load(text);
    expect(scan.separator).toBe(";");
    expect(scan.detections.separator?.evidence).toMatch(/semicolon/);
    expect(r.resolvedFormat).toMatchObject({ decimal: ",", thousands: " " });
    expect(col("prix").meta.storedType).toBe("Float");
    expect(col("prix").values).toEqual([1234.5, 99.9, 2000]);
    expect(col("poids").values).toEqual([3.5, 12, 0.8]);
    expect(col("poids").meta.numericAffix).toEqual({ prefix: "", suffix: " kg" });
    expect(col("taux").values).toEqual([12, 7.5, 0]);
    expect(col("actif").meta.storedType).toBe("Boolean");
    expect(col("actif").values).toEqual([true, false, true]);
    expect(r.detections.booleanTokens.actif?.evidence).toContain("oui");
    expect(r.inferences.find((i) => i.columnName === "prix")?.numberFormatApplied).toBe(true);
  });

  it("ambiguous thousands: best guess (grouping) applied; the decimal reading is one choice away (MVP D4)", async () => {
    const text = 'a,b\n"1,234",x\n"5,678",y\n"9,012",z\n';
    const auto = await load(text, { separator: "," });
    expect(auto.col("a").values).toEqual([1234n, 5678n, 9012n]);
    const decimals = await load(text, { separator: "," }, { format: { thousands: null, decimal: "," } });
    expect(decimals.col("a").values).toEqual([1.234, 5.678, 9.012]);
    const explicit = await load(text, { separator: "," }, { format: { thousands: ",", decimal: "." } });
    expect(explicit.col("a").values).toEqual([1234n, 5678n, 9012n]);
  });

  it("codes like Q1/Q2 are not turned into numbers", async () => {
    const { col } = await load("q,v\nQ1,1\nQ2,2\nQ3,3\nQ4,4\n");
    expect(["Categorical", "Text"]).toContain(col("q").meta.storedType);
  });

  it("per-column missing tokens, explicit booleans and per-column date formats", async () => {
    const text = "age,ok,when\n34,da,03/04/2021\n-999,net,15/12/2020\n51,da,\n";
    const { col } = await load(text, { separator: "," }, {
      format: {
        columnMissingTokens: { age: ["-999"] },
        booleanTokens: { true: ["da"], false: ["net"] },
        columnDateFormats: { when: "DD/MM/YYYY" },
      },
    });
    expect(col("age").valid).toEqual([true, false, true]);
    expect(col("ok").values).toEqual([true, false, true]);
    expect(col("when").meta.storedType).toBe("Date");
    expect(col("when").values.slice(0, 2)).toEqual(["2021-04-03", "2020-12-15"]);
  });

  it("skip rows, comment lines and footer rows", async () => {
    const text = "Exported by tool X\nGenerated 2024\n# a comment\nx,y\n1,2\n# another\n3,4\nTotal,6\n";
    const { scan, col } = await load(text, { separator: ",", skipRows: 2, commentPrefix: "#", skipFooterRows: 1 });
    expect(scan.columnNames).toEqual(["x", "y"]);
    expect(col("x").values).toEqual([1n, 3n]);
  });

  it("legacy explicit decimalSeparator still works", async () => {
    const { col } = await load("v;w\n1,5;a\n2,25;b\n", { separator: ";" }, { decimalSeparator: "," });
    expect(col("v").values).toEqual([1.5, 2.25]);
  });
});

describe("encoding auto", () => {
  it("BOM, UTF-8 and single-byte files", async () => {
    const { detectEncoding } = await import("../../src/preprocessing/import/encoding");
    expect(detectEncoding(new Uint8Array([0xef, 0xbb, 0xbf, 0x61])).value).toBe("utf-8-bom");
    expect(detectEncoding(new TextEncoder().encode("é,ü\n1,2\n"))).toMatchObject({ value: "utf-8" });
    const latin = new Uint8Array([0x63, 0x61, 0x66, 0xe9, 0x0a]); // "café\n" in Windows-1252
    const d = detectEncoding(latin);
    expect(d.value).toBe("windows-1252");
    expect(d.confidence).toBeLessThan(1);
    expect(d.evidence).toMatch(/offset 3/);
  });
});

describe("importCsvBytes", () => {
  it("resolves every auto setting and re-imports identically from the resolved form", async () => {
    const { importCsvBytes, settingsFromResolved } = await import("../../src/preprocessing/import/import-file");
    const bytes = new TextEncoder().encode("Rapport\nprix;actif;q\n1 234,5 €;oui;Q1\n12,0 €;non;Q2\n");
    const opts = { datasetId: "x", raggedPolicy: "reject" as const, idColumnPolicy: "do_not_delete" as const };
    const a = await importCsvBytes(bytes, { encoding: "auto", skipRows: 1 }, opts);
    if (!a.ok) throw new Error(a.errors.join(";"));
    expect(a.resolved).toMatchObject({ encoding: "utf-8", separator: ";", header: "present", decimal: ",", thousands: " " });
    expect(a.resolved.numericAffixes.prix).toEqual({ prefix: "", suffix: " €" });
    expect(a.detections.separator?.confidence).toBe(1);
    const b = await importCsvBytes(bytes, settingsFromResolved(a.resolved), opts);
    if (!b.ok) throw new Error(b.errors.join(";"));
    expect(b.commit.dataset.fingerprint).toBe(a.commit.dataset.fingerprint);
  });
});

describe("preview = commit", () => {
  it("inferScanColumns predicts exactly the committed types", async () => {
    const { inferScanColumns } = await import("../../src/preprocessing/import/commit");
    const text = "id;prix;poids;taux;actif;q\n1;1 234,50;3,5 kg;12 %;oui;Q1\n2;99,90;12 kg;7,5 %;non;Q2\n3;2 000,00;0,8 kg;0 %;oui;Q3\n";
    const { scan, r } = await load(text);
    const preview = inferScanColumns(scan);
    expect(preview.map((p) => p.storedType)).toEqual(r.dataset.columns.map((c) => c.meta.storedType));
    expect(preview.find((p) => p.columnName === "prix")?.rule).toContain("number_format");
  });
});

// Step 0 (Tests Completeness Scan), N7: every file input that takes a dataset (it accepts .csv) also accepts
// .tsv and .txt, so a new upload element cannot forget a documented format.
describe("every dataset upload accepts CSV, TSV and TXT", () => {
  it("the accept lists of the pages", async () => {
    const fs = await import("node:fs");
    const path = await import("node:path");
    const root = path.resolve(path.dirname((await import("node:url")).fileURLToPath(import.meta.url)), "../../src/ui");
    const files: string[] = [];
    const walk = (d: string) => { for (const e of fs.readdirSync(d, { withFileTypes: true })) { const p = path.join(d, e.name); if (e.isDirectory()) walk(p); else if (/\.tsx$/.test(e.name)) files.push(p); } };
    walk(root);
    const bad: string[] = [];
    let seen = 0;
    for (const f of files) for (const m of fs.readFileSync(f, "utf8").matchAll(/accept="([^"]*)"/g)) {
      const list = m[1]!.split(",").map((s) => s.trim());
      if (!list.includes(".csv")) continue;
      seen++;
      for (const ext of [".tsv", ".txt"]) if (!list.includes(ext)) bad.push(`${path.relative(root, f)}: ${ext} missing in "${m[1]}"`);
    }
    expect(seen).toBeGreaterThanOrEqual(3);
    expect(bad).toEqual([]);
  });
});
