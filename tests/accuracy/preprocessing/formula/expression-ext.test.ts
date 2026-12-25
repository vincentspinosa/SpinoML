/** Expression language extensions (Phase 5 part 2) vs numpy / pandas, and filter_rows. */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { createDataset } from "../../../../src/dataset/canonical";
import type { CanonicalDataset } from "../../../../src/dataset/types";
import { makeStep, newScript, runPipeline } from "../../../../src/pipeline";
import { pyRef, py } from "../../py-ref";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

const X = [-7.5, -3, -0.5, 0, 0.5, 2.345, 3, 7.25, 10.005, -2.675, 5, -1];
const Yv = [2, -4, 3, 1.5, 0, -2, 2, 0, 3, 1, -5, 4];
const YOK = Yv.map((_, i) => i !== 3);
const ZOK = X.map((_, i) => i !== 7 && i !== 8);
const Z = X.map((x) => x * 0.3 + 1);
const CAT = ["FR", "DE", "FR", "", "US", "FR", "DE", "US", "FR", "DE", "US", "FR"];
const CATOK = CAT.map((c) => c !== "");

let ds: CanonicalDataset;

async function formula(ex: EngineExports, f: string): Promise<(number | null)[]> {
  const s = newScript("t");
  s.steps.push(makeStep("expression", [], { formula: f, name: "out" }));
  const res = await runPipeline(ex, ds, {}, s);
  const c = res.output.columns.find((x) => x.meta.name === "out")!;
  return (c.values as number[]).map((v, i) => (c.valid[i] ? v : null));
}

function ref(expr: string): (number | null)[] {
  return pyRef(
    py("preprocessing/expression-ext/01.py", { expr }),
    { x: X, y: Yv.map((v, i) => (YOK[i] ? v : null)), z: Z.map((v, i) => (ZOK[i] ? v : null)), cat: CAT.map((c, i) => (CATOK[i] ? c : null)) },
  );
}

function close(got: (number | null)[], exp: (number | null)[], tol = 1e-12): void {
  expect(got.length).toBe(exp.length);
  got.forEach((v, i) => {
    if (exp[i] === null) expect(v, `row ${i}`).toBeNull();
    else expect(Math.abs(v! - exp[i]!), `row ${i}: ${v} vs ${exp[i]}`).toBeLessThanOrEqual(tol * Math.max(1, Math.abs(exp[i]!)));
  });
}

describe("expression extensions", () => {
  let ex: EngineExports;
  beforeAll(async () => {
    const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
    if (!s.ok) throw new Error(s.causes.join("; "));
    ex = s.exports;
    ds = await createDataset({
      id: "e",
      rowCount: X.length,
      columns: [
        { meta: { id: "x", name: "x", storedType: "Float", identifierLike: false }, values: X, valid: X.map(() => true) },
        { meta: { id: "y", name: "y", storedType: "Float", identifierLike: false }, values: Yv, valid: YOK },
        { meta: { id: "z", name: "z", storedType: "Float", identifierLike: false }, values: Z, valid: ZOK },
        { meta: { id: "cat", name: "cat", storedType: "Categorical", identifierLike: false, categories: ["FR", "DE", "US"] }, values: CAT, valid: CATOK },
      ],
    });
  });

  it("floor / ceil / trunc / sign / mod / atan2 / hypot = numpy (mod by 0 → missing)", async () => {
    close(await formula(ex, "floor([x]) + 10 * ceil([x])"), ref("np.floor(x) + 10 * np.ceil(x)"));
    close(await formula(ex, "trunc([x]) * sign([y])"), ref("np.trunc(x) * np.sign(y)"));
    close(await formula(ex, "mod([x], [y])"), ref("pd.Series(np.where(y == 0, np.nan, np.mod(x, y.replace(0, 1))))"));
    close(await formula(ex, "[x] % 3"), ref("np.mod(x, 3)"));
    close(await formula(ex, "atan2([y], [x]) + hypot([x], [y])"), ref("np.arctan2(y, x) + np.hypot(x, y)"));
  });

  it("round(x, d) rounds halves away from zero at d decimals", async () => {
    const got = await formula(ex, "round([x], 2)");
    expect(got[5]).toBe(2.35);
    expect(got[9]).toBe(-2.68);
    expect(await formula(ex, "round([x], 0)")).toEqual(X.map((v) => Math.sign(v) * Math.floor(Math.abs(v) + 0.5) + 0));
    expect((await formula(ex, "round([x], 1.5)")).every((v) => v === null)).toBe(true);
  });

  it("if() and ?: select per row; a missing condition gives missing", async () => {
    close(await formula(ex, "if([y] > 0, [x], -[x])"), ref("pd.Series(np.where(y.isna(), np.nan, np.where(y > 0, x, -x)))"));
    close(await formula(ex, "[y] > 0 ? 1 : [z]"), ref("pd.Series(np.where(y.isna(), np.nan, np.where(y > 0, 1.0, z)))"));
  });

  it("row-wise aggregates skip missing values like pandas", async () => {
    close(await formula(ex, "rowmean([x], [y], [z])"), ref("pd.concat([x, y, z], axis=1).mean(axis=1)"));
    close(await formula(ex, "rowsum([y], [z])"), ref("pd.concat([y, z], axis=1).sum(axis=1, min_count=1)"));
    close(await formula(ex, "rowstd([x], [y], [z])"), ref("pd.concat([x, y, z], axis=1).std(axis=1)"));
    close(await formula(ex, "rowmin([x], [y]) + rowmax([x], [z]) + rowcount([y], [z])"), ref("pd.concat([x, y], axis=1).min(axis=1) + pd.concat([x, z], axis=1).max(axis=1) + pd.concat([y, z], axis=1).count(axis=1)"));
  });

  it("text comparisons and ismissing() on non-numeric columns", async () => {
    close(await formula(ex, '([cat] == "FR") + 2 * ("US" != [cat])'), ref('(cat == "FR").astype(float).where(cat.notna()) + 2 * (cat != "US").astype(float).where(cat.notna())'));
    close(await formula(ex, "ismissing([cat]) + ismissing([y])"), ref("cat.isna().astype(float) + y.isna().astype(float)"));
    await expect(formula(ex, "[cat] + 1")).rejects.toThrow(/use it only in/);
  });

  it("filter_rows keeps true rows; missing conditions dropped or kept", async () => {
    const run = async (f: string, missing: string) => {
      const s = newScript("t");
      s.steps.push(makeStep("filter_rows", [], { formula: f, missing }));
      return runPipeline(ex, ds, { y: "target" }, s);
    };
    let res = await run('[cat] == "FR" and [y] > 0', "drop");
    expect(res.output.rowIds).toEqual([0, 2, 8, 11].map((i) => ds.rowIds[i]!));
    expect(res.record.steps[0]!.warnings.join(" ")).toMatch(/uses the target/);
    res = await run("[y] > 0", "keep");
    expect(res.output.rowIds.length).toBe(Yv.filter((v, i) => !YOK[i] || v > 0).length);
  });
});
