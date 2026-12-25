/** The pandas / scikit-learn code exported for a preprocessing run reproduces SpinoML's output when executed on the original CSV (Proving scientific accuracy §3.1). */
import fs from "node:fs";
import path from "node:path";
import { generatePandasScript, makeStep, newScript, runPipeline } from "../../../../src/pipeline";
import { importCsvBytes } from "../../../../src/preprocessing/import/import-file";
import type { RoleMap } from "../../../../src/workspace/roles";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { CORPUS_DIR } from "../../corpus";

type Step = [string, string[], Record<string, unknown>?];
function ecase(name: string, corpus: string, steps: Step[], target?: string): AnnexCase {
  let inp: Record<string, unknown> = {};
  return {
    name: `${name} (${corpus})`, corpus, tol: 1e-12,
    get input() { return inp; },
    spino: async (ex) => {
      const csv = fs.readFileSync(path.join(CORPUS_DIR, `${corpus}.csv`), "utf8");
      const r = await importCsvBytes(new TextEncoder().encode(csv), {}, { datasetId: corpus, raggedPolicy: "reject", idColumnPolicy: "do_not_delete" });
      if (!r.ok) throw new Error(r.errors.join("; "));
      const ds = r.commit.dataset;
      const roles: RoleMap = Object.fromEntries(ds.columns.map((c) => [c.meta.id, c.meta.name === target ? "target" : "feature"]));
      const p = newScript(name);
      p.steps.push(makeStep("split_train_test", [], { test: 0.25, seed: 4 }));
      const idOf = (n: string) => { const c = ds.columns.find((k) => k.meta.name === n); if (!c) throw new Error(`no column ${n}`); return c.meta.id; };
      for (const [op, cols, params] of steps) p.steps.push(makeStep(op, cols.map(idOf), params ?? {}));
      const res = await runPipeline(ex, ds, roles, p);
      const code = generatePandasScript(res.record, "data.csv");
      const trainSet = new Set(res.partitions!.rowIds.train!);
      const train = ds.rowIds.map((id, i) => (trainSet.has(id) ? i : -1)).filter((i) => i >= 0);
      const out = res.output.columns.filter((c) => c.meta.storedType === "Float" || c.meta.storedType === "Integer");
      inp = { code, csv, train, columns: out.map((c) => c.meta.name) };
      return out.flatMap((c) => (c.values as Array<number | bigint>).map((v, i) => (c.valid[i] ? (Number.isFinite(Number(v)) ? Number(v) : Number(v) > 0 ? "inf" : "-inf") : null)));
    },
  } as AnnexCase;
}
const D = ["age", "bmi", "bp", "s1"];
const W = ["alcohol", "malic_acid", "magnesium", "proline"];

annexSuite({
  url: import.meta.url,
  component: "pandas-export",
  script: "annex/pandas_export.py",
  items: {
    equivalence: {
      cases: () => [
        ecase("standard scaling", "diabetes", [["scale_standard", D]], "target"),
        ecase("min–max scaling", "wine", [["scale_minmax", W]], "target"),
        ecase("max-abs scaling", "diabetes", [["scale_maxabs", D]], "target"),
        ecase("robust scaling", "wine", [["scale_robust", W]], "target"),
        ecase("median imputation then scaling", "edge_missing", [["impute_simple", ["a", "b", "c"], { strategy: "median" }], ["scale_standard", ["a", "b", "c"]]]),
        ecase("mean imputation", "edge_missing", [["impute_simple", ["a", "b"], { strategy: "mean" }]]),
        ecase("log1p", "wine", [["log", ["proline", "magnesium"], { base: "log1p" }]], "target"),
        ecase("power 0.5 after min–max", "wine", [["scale_minmax", W], ["power", W, { exponent: 0.5 }]], "target"),
        ecase("clip", "diabetes", [["clip", D, { lower: -0.05, upper: 0.05 }]], "target"),
        ecase("binarize", "diabetes", [["binarize", D, { threshold: 0 }]], "target"),
        ecase("one-hot of a category", "edge_categories", [["one_hot", ["cat"], { handleUnknown: "ignore" }]]),
        ecase("frequency encoding", "edge_categories", [["frequency_encode", ["cat"]]]),
      ],
      fuzz: {
        seed: 81, count: 16,
        make: (r, i) => {
          const corpus = i % 2 ? "wine" : "diabetes";
          const cols = (corpus === "wine" ? W : D).filter(() => r() < 0.7);
          const use = cols.length ? cols : [(corpus === "wine" ? W : D)[0]!];
          const OPS: Array<() => Step> = [
            () => ["scale_standard", use], () => ["scale_minmax", use], () => ["scale_maxabs", use], () => ["scale_robust", use],
            () => ["clip", use, { lower: -1 - Math.round(r() * 100) / 100, upper: 1 + Math.round(r() * 100) / 100 }],
            () => ["binarize", use, { threshold: Math.round((r() - 0.5) * 100) / 100 }],
          ];
          const steps = Array.from({ length: 1 + Math.floor(r() * 3) }, () => OPS[Math.floor(r() * OPS.length)]!());
          return ecase(`fuzz ${i}: ${steps.map((s) => s[0]).join(" → ")}`, corpus, steps, "target");
        },
      },
      edge: () => [ecase("standard scaling of a constant column", "edge_constant", [["scale_standard", ["const", "near_const"]]])],
    },
  },
});
