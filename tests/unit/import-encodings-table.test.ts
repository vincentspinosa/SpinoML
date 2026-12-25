/**
 * P-02 encodings, P-03 dates, P-05 numeric tokens, P-06 virtual window.
 */

import { describe, expect, it } from "vitest";
import {
  decodeCsvBytes,
  bomEncodingHint,
  IMPORT_ENCODINGS,
} from "../../src/preprocessing/import/encoding";
import {
  analyzeDateAmbiguity,
  parseDateWithFormat,
  FACTORY_DATE_FORMAT,
} from "../../src/preprocessing/import/dates";
import {
  classifyFloatToken,
  gateFloatIssues,
  collectFloatIssues,
  DEFAULT_NUMERIC_COMMIT_POLICY,
} from "../../src/preprocessing/import/numeric-tokens";
import { inferColumnType } from "../../src/preprocessing/import/infer";
import { scanDataset } from "../../src/preprocessing/import/scan";
import { commitScan } from "../../src/preprocessing/import/commit";
import { virtualWindow } from "../../src/ui/virtual-table";
import { DEFAULT_ID_COLUMN_POLICY } from "../../src/preprocessing/import/id-policy";

describe("P-02 encodings", () => {
  it("lists the locked encoding catalogue", () => {
    expect([...IMPORT_ENCODINGS]).toEqual([
      "utf-8",
      "utf-8-bom",
      "utf-16le",
      "utf-16be",
      "iso-8859-1",
      "windows-1252",
    ]);
  });

  it("decodes UTF-8 with BOM and hints without auto-switching", () => {
    const bytes = new Uint8Array([0xef, 0xbb, 0xbf, 0x61, 0x2c, 0x62, 0x0a, 0x31, 0x2c, 0x32]);
    expect(bomEncodingHint(bytes)).toBe("utf-8-bom");
    const asUtf8 = decodeCsvBytes(bytes, "utf-8");
    expect(asUtf8.ok).toBe(true);
    if (asUtf8.ok) expect(asUtf8.text.startsWith("a,b")).toBe(true);

    const asBom = decodeCsvBytes(bytes, "utf-8-bom");
    expect(asBom.ok).toBe(true);
  });

  it("decodes Windows-1252 and ISO-8859-1", () => {
    const euro = new Uint8Array([0x80, 0x0a]); // € in CP1252
    const cp = decodeCsvBytes(euro, "windows-1252");
    expect(cp.ok && cp.text.includes("€")).toBe(true);

    const latin = new Uint8Array([0xe9, 0x0a]); // é
    const iso = decodeCsvBytes(latin, "iso-8859-1");
    expect(iso.ok && iso.text.includes("é")).toBe(true);
  });

  it("decodes UTF-16 LE/BE with BOM", () => {
    // "a,b\n" as UTF-16 LE with BOM
    const le = new Uint8Array([
      0xff, 0xfe, 0x61, 0x00, 0x2c, 0x00, 0x62, 0x00, 0x0a, 0x00,
    ]);
    const r = decodeCsvBytes(le, "utf-16le");
    expect(r.ok && r.text.startsWith("a,b")).toBe(true);

    const be = new Uint8Array([
      0xfe, 0xff, 0x00, 0x61, 0x00, 0x2c, 0x00, 0x62, 0x00, 0x0a,
    ]);
    const r2 = decodeCsvBytes(be, "utf-16be");
    expect(r2.ok && r2.text.startsWith("a,b")).toBe(true);
  });

  it("fails UTF-8 on invalid bytes without guessing another encoding", () => {
    const bad = new Uint8Array([0x61, 0xff, 0x62]);
    const r = decodeCsvBytes(bad, "utf-8");
    expect(r.ok).toBe(false);
    if (!r.ok) {
      expect(r.reason).toMatch(/will not guess a second encoding/);
    }
  });
});

describe("P-03 date formats", () => {
  it("defaults to ISO only for Date inference", () => {
    expect(inferColumnType("d", ["2020-01-02", "2021-03-04"]).storedType).toBe(
      "Date",
    );
    expect(inferColumnType("d", ["02/01/2020", "03/04/2021"]).storedType).not.toBe(
      "Date",
    );
  });

  it("parses explicit DD/MM and MM/DD after pick", () => {
    expect(parseDateWithFormat("02/01/2020", "DD/MM/YYYY")).toBe("2020-01-02");
    expect(parseDateWithFormat("02/01/2020", "MM/DD/YYYY")).toBe("2020-02-01");
    expect(
      inferColumnType("d", ["02/01/2020", "03/04/2021"], ".", "DD/MM/YYYY")
        .storedType,
    ).toBe("Date");
  });

  it("flags day/month ambiguity", () => {
    const amb = analyzeDateAmbiguity(["02/01/2020", "03/04/2021"]);
    expect(amb.ambiguous).toBe(true);
    expect(amb.matchingFormats.length).toBeGreaterThan(1);
  });

  it("factory format constant is ISO", () => {
    expect(FACTORY_DATE_FORMAT).toBe("YYYY-MM-DD");
  });
});

describe("P-05 numeric tokens", () => {
  it("maps infinity spellings to Inf; other overflow is reported", () => {
    expect(classifyFloatToken("Inf").kind).toBe("infinity");
    expect(classifyFloatToken("1e309").kind).toBe("overflow");
  });

  it("reports underflow and excess precision", () => {
    expect(classifyFloatToken("1e-400").kind).toBe("underflow");
    expect(
      classifyFloatToken("1.234567890123456789012").kind,
    ).toBe("excess_precision");
  });

  it("blocks commit on overflow/underflow until accepted", async () => {
    const text = "x\n1e309\n";
    const scan = scanDataset(text, { separator: ",", header: "present" });
    const blocked = await commitScan(scan, {
      datasetId: "n1",
      raggedPolicy: "reject",
      idColumnPolicy: DEFAULT_ID_COLUMN_POLICY,
      overrides: [
        { columnName: "x", storedType: "Float", convertFailuresToMissing: false },
      ],
    });
    expect(blocked.ok).toBe(false);

    const under = scanDataset("x\n1e-400\n", {
      separator: ",",
      header: "present",
    });
    const blockedU = await commitScan(under, {
      datasetId: "n2",
      raggedPolicy: "reject",
      idColumnPolicy: DEFAULT_ID_COLUMN_POLICY,
      overrides: [
        { columnName: "x", storedType: "Float", convertFailuresToMissing: false },
      ],
    });
    expect(blockedU.ok).toBe(false);

    const accepted = await commitScan(under, {
      datasetId: "n3",
      raggedPolicy: "reject",
      idColumnPolicy: DEFAULT_ID_COLUMN_POLICY,
      overrides: [
        { columnName: "x", storedType: "Float", convertFailuresToMissing: false },
      ],
      numericPolicy: {
        ...DEFAULT_NUMERIC_COMMIT_POLICY,
        acceptUnderflowColumns: ["x"],
      },
    });
    expect(accepted.ok).toBe(true);
    if (accepted.ok) {
      expect(accepted.dataset.columns[0]!.values[0]).toBe(0);
    }
  });

  it("allows invalid→missing via policy", () => {
    const issues = collectFloatIssues("x", ["1.5", "abc"], [""]);
    const blocked = gateFloatIssues(issues, DEFAULT_NUMERIC_COMMIT_POLICY);
    expect(blocked.ok).toBe(false);
    const ok = gateFloatIssues(issues, {
      ...DEFAULT_NUMERIC_COMMIT_POLICY,
      invalidToMissingColumns: ["x"],
    });
    expect(ok.ok).toBe(true);
  });
});

describe("P-06 virtual window", () => {
  it("never spans the full row count for large tables", () => {
    const rowCount = 10_000;
    const { start, end } = virtualWindow(rowCount, 0, 320, 28, 8);
    expect(end - start).toBeLessThan(rowCount);
    expect(end - start).toBeLessThan(50);
    expect(start).toBe(0);
  });

  it("advances the window on scroll", () => {
    const a = virtualWindow(5000, 0, 280, 28, 4);
    const b = virtualWindow(5000, 2800, 280, 28, 4);
    expect(b.start).toBeGreaterThan(a.start);
    expect(b.end - b.start).toBeLessThan(5000);
  });
});

describe("locks preserved", () => {
  it("keeps ID do-not-delete and scan-only-after-button semantics", async () => {
    expect(DEFAULT_ID_COLUMN_POLICY).toBe("do_not_delete");
    const text = "id,v\n1,2\n";
    const scan = scanDataset(text, { separator: ",", header: "present" });
    const result = await commitScan(scan, {
      datasetId: "lock",
      raggedPolicy: "reject",
      idColumnPolicy: "do_not_delete",
    });
    expect(result.ok && result.dataset.columns.map((c) => c.meta.name)).toEqual([
      "id",
      "v",
    ]);
  });
});
