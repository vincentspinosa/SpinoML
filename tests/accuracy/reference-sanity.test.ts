/** Reference sanity (Proving scientific accuracy §5.2): every reference library reproduces published values before its comparisons are trusted. */
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { pySpawn } from "./py-ref";

describe("reference sanity", () => {
  it("NumPy, SciPy, scikit-learn, statsmodels, pandas, PyTorch and mpmath reproduce published values", () => {
    const r = pySpawn(fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), "reference/sanity.py"), "utf8"));
    const rows = JSON.parse(String(r.stdout || "[]")) as Array<[string, number, number, boolean]>;
    expect(rows.length, String(r.stderr)).toBeGreaterThan(15);
    const bad = rows.filter((x) => !x[3]).map((x) => `${x[0]}: ${x[1]} (published ${x[2]})`);
    expect(bad, bad.join("; ")).toEqual([]);
  });
});
