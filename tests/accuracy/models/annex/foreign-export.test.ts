/**
 * F-25 foreign research export — OLS / Ridge / Lasso / ElasticNet reload parity.
 * Proves onnx / skops / joblib against Wasm reference predictions.
 * Never imports pickle.
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { scanDataset } from "../../../../src/preprocessing/import/scan";
import { commitScan } from "../../../../src/preprocessing/import/commit";
import {
  runLeakSafeSession,
  sessionToSpinoml,
  parseModelFile,
  predictFromBundle,
} from "../../../../src/training/session";
import { DEFAULT_ID_COLUMN_POLICY } from "../../../../src/preprocessing/import/id-policy";
import {
  buildLinearForeignPayload,
  listForeignOffers,
  isForeignExportOffered,
  ForeignExportError,
} from "../../../../src/export/foreign";
import { py } from "../../py-ref";
import { materializeLinearForeign } from "./foreign/materialize";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

async function dsFromCsv(text: string) {
  const scan = scanDataset(text, { separator: ",", header: "present" });
  const result = await commitScan(scan, {
    datasetId: "foreign-export",
    raggedPolicy: "reject",
    idColumnPolicy: DEFAULT_ID_COLUMN_POLICY,
  });
  if (!result.ok) throw new Error(result.errors.join("; "));
  return result.dataset;
}

function pythonAvailable(): boolean {
  const proc = spawnSync(
    process.env.SPINOM_PYTHON ?? "python3",
    [
      "-c",
      py("models/foreign-export/01.py"),
    ],
    { encoding: "utf8" },
  );
  return proc.status === 0;
}

describe("F-25 foreign research export", () => {
  let ex: EngineExports;
  const hasPy = pythonAvailable();

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("offers onnx/skops/joblib for OLS / Ridge / Lasso / ElasticNet", () => {
    for (const algo of [
      "linear_regression",
      "ridge",
      "lasso",
      "elastic_net",
    ] as const) {
      const offers = listForeignOffers(algo);
      expect(offers.filter((o) => o.offered).map((o) => o.format).sort()).toEqual(
        ["joblib", "onnx", "skops"].sort(),
      );
      expect(isForeignExportOffered(algo, "onnx")).toBe(true);
      expect(isForeignExportOffered(algo, "pytorch_state_dict")).toBe(false);
    }
    const mlp = listForeignOffers("mlp");
    expect(mlp.every((o) => !o.offered)).toBe(true);
    expect(mlp.some((o) => o.deferReason?.includes("deferred") || o.deferReason)).toBe(
      true,
    );
  });

  it("does not offer foreign export for logistic / trees", () => {
    expect(
      listForeignOffers("logistic_regression").filter((o) => o.offered),
    ).toEqual([]);
    expect(
      listForeignOffers("decision_tree_regressor").filter((o) => o.offered),
    ).toEqual([]);
  });

  it("refuses foreign formats on SpinoML load (export-only)", async () => {
    await expect(parseModelFile("{}", "model.joblib")).rejects.toThrow(/Pickle|refused/);
    await expect(parseModelFile("{}", "model.skops")).rejects.toThrow(/Pickle|refused/);
    await expect(parseModelFile("{}", "model.onnx")).rejects.toThrow(/Foreign|refused/);
    await expect(parseModelFile("{}", "model.pt")).rejects.toThrow(/Foreign|refused/);
  });

  it("repo sources never import pickle", () => {
    const roots = [
      path.join(repoRoot, "src"),
      path.join(repoRoot, "scripts"),
      path.join(repoRoot, "tests"),
    ];
    const offenders: string[] = [];
    const walk = (dir: string) => {
      for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
        if (ent.name === "node_modules" || ent.name === "build") continue;
        const p = path.join(dir, ent.name);
        if (ent.isDirectory()) {
          walk(p);
          continue;
        }
        if (!/\.(ts|js|mjs|py)$/.test(ent.name)) continue;
        const text = fs.readFileSync(p, "utf8");
        const codeLines = text
          .split("\n")
          .filter((line) => {
            const trimmed = line.trim();
            return (
              !trimmed.startsWith("#") &&
              !trimmed.startsWith("//") &&
              !trimmed.startsWith("*")
            );
          })
          .join("\n");
        if (
          /^\s*import\s+pickle\b/m.test(codeLines) ||
          /^\s*from\s+pickle\s+import\b/m.test(codeLines) ||
          /\brequire\(\s*['"]pickle['"]\s*\)/.test(codeLines)
        ) {
          offenders.push(path.relative(repoRoot, p));
        }
      }
    };
    for (const r of roots) walk(r);
    expect(offenders).toEqual([]);
  });

  it.runIf(hasPy)(
    "Linear Regression: onnx/skops/joblib reload parity vs Wasm",
    async () => {
      const lines = ["x0,x1,y"];
      for (let i = 0; i < 40; i++) {
        const x0 = i / 39;
        const x1 = (i % 7) / 6;
        lines.push(`${x0},${x1},${2 * x0 - 0.5 * x1 + 0.25}`);
      }
      const ds = await dsFromCsv(lines.join("\n") + "\n");
      const result = await runLeakSafeSession(ex, ds, {
        algorithmId: "linear_regression",
        featureRefs: ["x0", "x1"],
        targetRef: "y",
      });
      const file = await sessionToSpinoml(result);
      const parityX = [
        0, 0, 0.25, 0.5, 0.5, 0.25, 0.75, 0.1, 1, 1,
      ];
      const referencePredictions = predictFromBundle(ex, file, parityX);
      const payload = buildLinearForeignPayload(file, {
        parityX,
        referencePredictions,
      });
      expect(payload.algorithmId).toBe("linear_regression");
      expect(payload.coef).toHaveLength(2);

      const report = materializeLinearForeign(payload, {
        formats: ["onnx", "skops", "joblib"],
        keep: true,
      });
      expect(report.ok).toBe(true);
      expect(Object.keys(report.formats).sort()).toEqual(
        ["joblib", "onnx", "skops"].sort(),
      );
      for (const fmt of ["onnx", "skops", "joblib"] as const) {
        expect(report.formats[fmt]?.parity).toBe("pass");
        expect(fs.existsSync(report.formats[fmt]!.path)).toBe(true);
        expect(report.files.find((f) => f.format === fmt)?.bytes.byteLength).toBeGreaterThan(
          0,
        );
      }
      fs.rmSync(report.outDir, { recursive: true, force: true });
    },
  );

  it.runIf(hasPy)(
    "Ridge: onnx/skops/joblib reload parity vs Wasm",
    async () => {
      const lines = ["x,y"];
      for (let i = 0; i < 40; i++) {
        const x = i / 39;
        lines.push(`${x},${3 * x + 1}`);
      }
      const ds = await dsFromCsv(lines.join("\n") + "\n");
      const result = await runLeakSafeSession(ex, ds, {
        algorithmId: "ridge",
        featureRefs: ["x"],
        targetRef: "y",
        alpha: 0.5,
      });
      const file = await sessionToSpinoml(result);
      const parityX = [0, 0.25, 0.5, 0.75, 1];
      const referencePredictions = predictFromBundle(ex, file, parityX);
      const payload = buildLinearForeignPayload(file, {
        parityX,
        referencePredictions,
      });
      expect(payload.alpha).toBe(0.5);

      const report = materializeLinearForeign(payload, {
        formats: ["onnx", "skops", "joblib"],
        keep: true,
      });
      expect(report.ok).toBe(true);
      for (const fmt of ["onnx", "skops", "joblib"] as const) {
        expect(report.formats[fmt]?.parity).toBe("pass");
      }
      fs.rmSync(report.outDir, { recursive: true, force: true });
    },
  );

  it.runIf(hasPy)(
    "Lasso: onnx/skops/joblib reload parity vs Wasm",
    async () => {
      const lines = ["x0,x1,y"];
      for (let i = 0; i < 40; i++) {
        const x0 = i / 39;
        const x1 = (i % 5) / 4;
        lines.push(`${x0},${x1},${1.5 * x0 + 0.1}`);
      }
      const ds = await dsFromCsv(lines.join("\n") + "\n");
      const result = await runLeakSafeSession(ex, ds, {
        algorithmId: "lasso",
        featureRefs: ["x0", "x1"],
        targetRef: "y",
        alpha: 0.01,
      });
      const file = await sessionToSpinoml(result);
      const parityX = [0, 0, 0.25, 0.5, 0.5, 0.25, 0.75, 0.1, 1, 1];
      const referencePredictions = predictFromBundle(ex, file, parityX);
      const payload = buildLinearForeignPayload(file, {
        parityX,
        referencePredictions,
      });
      expect(payload.algorithmId).toBe("lasso");
      expect(payload.alpha).toBe(0.01);

      const report = materializeLinearForeign(payload, {
        formats: ["onnx", "skops", "joblib"],
        keep: true,
      });
      expect(report.ok).toBe(true);
      for (const fmt of ["onnx", "skops", "joblib"] as const) {
        expect(report.formats[fmt]?.parity).toBe("pass");
      }
      fs.rmSync(report.outDir, { recursive: true, force: true });
    },
  );

  it.runIf(hasPy)(
    "ElasticNet: onnx/skops/joblib reload parity vs Wasm",
    async () => {
      const lines = ["x0,x1,y"];
      for (let i = 0; i < 40; i++) {
        const x0 = i / 39;
        const x1 = (i % 5) / 4;
        lines.push(`${x0},${x1},${2 * x0 - x1 + 0.5}`);
      }
      const ds = await dsFromCsv(lines.join("\n") + "\n");
      const result = await runLeakSafeSession(ex, ds, {
        algorithmId: "elastic_net",
        featureRefs: ["x0", "x1"],
        targetRef: "y",
        alpha: 0.05,
        l1Ratio: 0.7,
      });
      const file = await sessionToSpinoml(result);
      const parityX = [0, 0, 0.25, 0.5, 0.5, 0.25, 0.75, 0.1, 1, 1];
      const referencePredictions = predictFromBundle(ex, file, parityX);
      const payload = buildLinearForeignPayload(file, {
        parityX,
        referencePredictions,
      });
      expect(payload.algorithmId).toBe("elastic_net");
      expect(payload.l1Ratio).toBe(0.7);

      const report = materializeLinearForeign(payload, {
        formats: ["onnx", "skops", "joblib"],
        keep: true,
      });
      expect(report.ok).toBe(true);
      for (const fmt of ["onnx", "skops", "joblib"] as const) {
        expect(report.formats[fmt]?.parity).toBe("pass");
      }
      fs.rmSync(report.outDir, { recursive: true, force: true });
    },
  );

  it("throws for unoffered algorithm×format", async () => {
    const lines = ["x,y"];
    for (let i = 0; i < 20; i++) lines.push(`${i},${i}`);
    const ds = await dsFromCsv(lines.join("\n") + "\n");
    const result = await runLeakSafeSession(ex, ds, {
      algorithmId: "linear_regression",
      featureRefs: ["x"],
      targetRef: "y",
    });
    const file = await sessionToSpinoml(result);
    const payload = buildLinearForeignPayload(file);
    expect(() =>
      materializeLinearForeign(payload, { formats: ["pytorch_state_dict"] }),
    ).toThrow(ForeignExportError);
  });
});
