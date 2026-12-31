/**
 * The reference corpus is intact and reproducible: every file
 * matches its SHA-256, and generate.py --check (Python reference environment) makes the same
 * datasets again on this machine: every number within 1e-12, everything else exactly.
 */
import { describe, expect, it } from "vitest";
import { spawnSync } from "node:child_process";
import path from "node:path";
import { CORPUS_DIR, corpusManifest, loadCorpus, parseCsv } from "./corpus";

describe("reference corpus", () => {
  it("every file matches its hash and its declared shape", () => {
    const m = corpusManifest();
    expect(Object.keys(m.files).length).toBeGreaterThanOrEqual(27);
    for (const name of Object.keys(m.files)) {
      const t = loadCorpus(name); // throws on a hash mismatch
      expect(t.header, name).toEqual(m.files[name]!.columns);
      expect(t.cells.length, name).toBe(m.files[name]!.rows);
      for (const r of t.cells) expect(r.length, name).toBe(t.header.length);
    }
  });

  it("floats round-trip exactly and special values parse", () => {
    const mag = loadCorpus("edge_magnitudes");
    expect(mag.numeric("subnormal")[0]).toBe(5e-324);
    expect(mag.numeric("huge")[0]).toBe(1e300);
    const miss = loadCorpus("edge_missing");
    expect(miss.numeric("all_missing").every((v) => v === null)).toBe(true);
    const text = loadCorpus("edge_text");
    expect(text.text("text")).toContain("line\nbreak");
    expect(text.text("text")).toContain("a,b;c");
    expect(parseCsv('a,"b ""q"" c"\n1,2\n')).toEqual([["a", 'b "q" c'], ["1", "2"]]);
  });

  it("generate.py --check makes the same datasets again (reference environment)", () => {
    const r = spawnSync("python3", [path.join(CORPUS_DIR, "generate.py"), "--check"], { encoding: "utf8" });
    if (r.status !== 0 && /No module named|ModuleNotFoundError/.test(r.stderr)) throw new Error(`reference unavailable: ${r.stderr.trim().split("\n").pop()}`);
    expect(r.status, r.stdout + r.stderr).toBe(0);
    expect(JSON.parse(r.stdout).mismatch).toEqual({});
  });
});
