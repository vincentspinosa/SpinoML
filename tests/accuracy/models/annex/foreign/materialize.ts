/**
 * Node-side materializer for F-25 foreign exports (OLS / Ridge / Lasso / EN).
 * Spawns the parity-tested Python helper (tests/accuracy/reference/models/foreign-export/). Test-only: the
 * browser downloads the foreign payload JSON; this test helper produces the binaries and checks them.
 */

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { ForeignExportResult, ForeignFormat, LinearForeignPayload } from "../../../../../src/export/foreign/types";
import { ForeignExportError } from "../../../../../src/export/foreign/payload";
import { isForeignExportOffered } from "../../../../../src/export/foreign/catalog";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../../..",
);

function pythonBin(): string {
  return process.env.SPINOM_PYTHON ?? "python3";
}

export interface MaterializeOptions {
  formats?: ForeignFormat[];
  workDir?: string;
  /** Keep work dir (default false). */
  keep?: boolean;
}

export interface MaterializeReport {
  formats: Record<
    string,
    { path: string; parity: string; n: number; note?: string }
  >;
  ok: boolean;
  outDir: string;
  files: ForeignExportResult[];
}

/**
 * Write onnx / skops / joblib for a linear payload and run reload parity.
 */
export function materializeLinearForeign(
  payload: LinearForeignPayload,
  options: MaterializeOptions = {},
): MaterializeReport {
  for (const fmt of options.formats ?? ["onnx", "skops", "joblib"]) {
    if (!isForeignExportOffered(payload.algorithmId, fmt)) {
      throw new ForeignExportError(
        `Format ${fmt} is not offered for ${payload.algorithmId}`,
      );
    }
  }
  const outDir =
    options.workDir ??
    fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-foreign-"));
  fs.mkdirSync(outDir, { recursive: true });
  const payloadPath = path.join(outDir, "payload.json");
  fs.writeFileSync(payloadPath, JSON.stringify(payload, null, 2) + "\n", "utf8");

  const formats = (options.formats ?? ["onnx", "skops", "joblib"]).join(",");
  const script = path.join(repoRoot, "tests/accuracy/reference/models/foreign-export/materialize_and_parity.py");
  const proc = spawnSync(
    pythonBin(),
    [script, "--payload", payloadPath, "--outdir", outDir, "--formats", formats],
    { encoding: "utf8" },
  );
  if (proc.status !== 0) {
    throw new ForeignExportError(
      `Foreign materialize/parity failed:\n${proc.stderr || proc.stdout || proc.error}`,
    );
  }
  const reportPath = path.join(outDir, "parity-report.json");
  const report = JSON.parse(fs.readFileSync(reportPath, "utf8")) as {
    formats: MaterializeReport["formats"];
    ok: boolean;
  };

  const files: ForeignExportResult[] = [];
  const mime: Record<string, string> = {
    onnx: "application/octet-stream",
    skops: "application/octet-stream",
    joblib: "application/octet-stream",
  };
  for (const [fmt, info] of Object.entries(report.formats)) {
    const bytes = new Uint8Array(fs.readFileSync(info.path));
    files.push({
      format: fmt as ForeignFormat,
      algorithmId: payload.algorithmId,
      filename: path.basename(info.path),
      bytes,
      mimeType: mime[fmt] ?? "application/octet-stream",
    });
  }

  if (!options.keep && options.workDir == null) {
    // Caller owns cleanup of the temp outDir when they are done with `files`.
  }

  return { ...report, outDir, files };
}
