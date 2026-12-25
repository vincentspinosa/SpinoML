/**
 * Builds validation/summary.json and the traceability matrix validation/matrix.{json,md}
 * (engines plan 9.1; Proving scientific accuracy §1, §4, §7) from the raw outputs of a run of
 * scripts/accuracy.mjs: vitest JSON reports, parity records, the registries, the annex items and
 * the divergence table. Runs only with SPINOML_BUILD_SUMMARY=1.
 *
 * Status of an item (stricter since the accuracy plan, §4):
 * - verified: ≥ 10 distinct passing comparison cases naming it, ≥ 1 edge case, and ≥ 1 fuzzing
 *   batch where §3.1 applies (metrics, operations, closed-form annex items);
 * - compared: ≥ 1 passing comparison case attributed to it, not yet the full definition;
 * - named: a suite mentions it, but no comparison case is attributed to it;
 * - reference_unavailable: its only tests could not run (reference package missing);
 * - failing: a failed test or comparison;
 * - untested: nothing.
 * Attribution: records written by tests/accuracy/record.ts name their item; legacy records
 * (tests/accuracy/validation-record.ts) count for an item only when the case name is its id or
 * starts with it ("ridge", "ridge svd" — not merely because the suite mentions the item).
 */
import { describe, expect, it } from "vitest";
import { spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import "../../src/models/specs";
import "../../src/pipeline/ops";
import "../../src/metrics/specs";
import "../../src/charts/specs";
import { listAlgorithms } from "../../src/models/registry";
import { listOperations } from "../../src/pipeline/registry";
import { listMetrics } from "../../src/metrics/registry";
import { listCharts } from "../../src/charts/registry";
import { divergencesFor, type ValidationArea } from "../../src/validation/divergences";
import { APP_VERSION } from "../../src/engine/types";
import { annexItems } from "../../src/validation/annex";
import { CATEGORIES } from "../../src/ui/pages/prepare/categories";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const RAW = process.env.SPINOML_VALIDATION_DIR ?? path.join(root, "validation/raw");

interface Assertion { fullName: string; status: string; failureMessages?: string[] }
interface FileResult { name: string; assertionResults: Assertion[] }
interface Rec { suite: string; case: string; n: number; maxError: number | null; tolerance: number; area?: string; id?: string; kind?: "parity" | "edge" | "fuzz"; corpus?: string | null; pass?: boolean }

const MISSING_REFERENCE = /No module named|ModuleNotFoundError|python3?: not found|reference .*unavailable/i;

describe.skipIf(!process.env.SPINOML_BUILD_SUMMARY)("validation summary", () => {
  it("writes validation/summary.json", () => {
    const reports = fs.existsSync(RAW) ? fs.readdirSync(RAW).filter((f) => /^vitest.*\.json$/.test(f)) : [];
    expect(reports.length, `no vitest JSON report in ${RAW}`).toBeGreaterThan(0);
    const files = new Map<string, FileResult>();
    for (const f of reports) for (const r of (JSON.parse(fs.readFileSync(path.join(RAW, f), "utf8")) as { testResults: FileResult[] }).testResults) files.set(path.relative(root, r.name), r);
    const records: Rec[] = fs.readdirSync(RAW).filter((f) => f.endsWith(".jsonl")).flatMap((f) => fs.readFileSync(path.join(RAW, f), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l) as Rec));

    const areas = {
      algorithm: listAlgorithms({ includeBaselines: true }).map((a) => ({ id: a.id, label: a.label, reference: a.doc.reference ?? null })),
      operation: listOperations().map((o) => ({ id: o.id, label: o.label, reference: o.doc.reference ?? null })),
      metric: listMetrics().map((m) => ({ id: m.id, label: m.label, reference: m.doc.reference })),
      chart: listCharts().map((c) => ({ id: c.kind, label: c.label, reference: null as string | null })),
      annex: annexItems().map((a) => ({ id: a.id, label: a.label, reference: a.reference as string | null })),
    };
    const annexOf = new Map(annexItems().map((a) => [a.id, a]));
    const categoryOf = new Map(CATEGORIES.flatMap((c) => c.ops.map((o) => [o, c.id] as const)));
    const placeOf = (area: keyof typeof areas, id: string): { engine: string; component: string } =>
      area === "algorithm" ? { engine: "models", component: id } : area === "operation" ? { engine: "preprocessing", component: categoryOf.get(id) ?? "other" } : area === "metric" ? { engine: "predictions", component: "metrics" } : area === "chart" ? { engine: "visualization", component: id } : { engine: annexOf.get(id)!.engine, component: annexOf.get(id)!.component };
    const needsFuzz = (area: keyof typeof areas, id: string) => area === "metric" || area === "operation" || (area === "annex" && annexOf.get(id)!.proof === "closed-form");
    const startsWithId = (c: string, id: string) => c === id || (c.startsWith(id) && /[^a-z0-9_]/i.test(c[id.length] ?? ""));
    const quoted = (src: string, id: string) => new RegExp(`["'\`]${id.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}["'\`]`).test(src);
    const chartUse = (src: string, id: string) => new RegExp(`computeChart(?:Async)?\\(\\s*["'\`]${id}["'\`]|\\b${id}: \\{|\\["${id}",`).test(src);

    const suites = [...files.entries()].map(([file, r]) => {
      const own = fs.existsSync(path.join(root, file)) ? fs.readFileSync(path.join(root, file), "utf8") : "";
      // A suite's reference scripts (py("<engine>/<suite>/NN.py"), tests/accuracy/py-ref.ts) are part of its source.
      const scripts = [...own.matchAll(/\bpy\(\s*"([^"]+\.py)"/g)].map((m) => path.join(root, "tests/accuracy/reference", m[1]!)).filter((f) => fs.existsSync(f));
      const src = [own, ...scripts.map((f) => fs.readFileSync(f, "utf8"))].join("\n");
      const count = (s: string) => r.assertionResults.filter((a) => a.status === s).length;
      const failures = r.assertionResults.filter((a) => a.status === "failed");
      const unavailable = failures.filter((a) => (a.failureMessages ?? []).some((m) => MISSING_REFERENCE.test(m)));
      const base = path.basename(file);
      const cases = new Map<string, { case: string; n: number; maxError: number; tolerance: number }>();
      for (const c of records.filter((x) => x.suite === base)) {
        const k = `${c.case}|${c.tolerance}`;
        const prev = cases.get(k);
        if (!prev) cases.set(k, { case: c.case, n: c.n, maxError: c.maxError ?? Infinity, tolerance: c.tolerance });
        else {
          prev.n += c.n;
          prev.maxError = Math.max(prev.maxError, c.maxError ?? Infinity);
        }
      }
      return {
        file,
        tests: r.assertionResults.length,
        passed: count("passed"),
        failed: failures.length - unavailable.length,
        referenceUnavailable: unavailable.length,
        skipped: count("skipped") + count("pending") + count("todo"),
        failures: failures.filter((a) => !unavailable.includes(a)).map((a) => a.fullName),
        cases: [...cases.values()].map((c) => ({ ...c, ratio: c.tolerance > 0 ? c.maxError / c.tolerance : c.maxError === 0 ? 0 : Infinity })),
        covers: {
          algorithm: areas.algorithm.filter((a) => quoted(src, a.id) || records.some((c) => c.suite === base && c.case.startsWith(a.id))).map((a) => a.id),
          operation: areas.operation.filter((a) => quoted(src, a.id) || records.some((c) => c.suite === base && c.case === a.id)).map((a) => a.id),
          metric: areas.metric.filter((a) => quoted(src, a.id) || records.some((c) => c.suite === base && c.case === a.id)).map((a) => a.id),
          chart: areas.chart.filter((a) => chartUse(src, a.id)).map((a) => a.id),
          annex: [] as string[],
        },
      };
    });

    const entry = (area: keyof typeof areas) =>
      areas[area].map((x) => {
        const explicit = records.filter((c) => c.area === area && c.id === x.id);
        const mine = suites.filter((s) => s.covers[area].includes(x.id) || explicit.some((c) => c.suite === path.basename(s.file)));
        const legacy = records.filter((c) => !c.id && mine.some((s) => path.basename(s.file) === c.suite) && startsWithId(c.case, x.id));
        const all = [...explicit, ...legacy];
        const ratio = (c: Rec) => (c.maxError === null ? Infinity : c.tolerance > 0 ? c.maxError / c.tolerance : c.maxError === 0 ? 0 : Infinity);
        const distinct = new Set(all.map((c) => `${c.suite}|${c.case}`));
        const kinds = { edge: new Set(explicit.filter((c) => c.kind === "edge").map((c) => c.case)).size, fuzz: new Set(explicit.filter((c) => c.kind === "fuzz").map((c) => c.case)).size };
        const worst = all.reduce<Rec | null>((w, c) => (!w || ratio(c) > ratio(w) ? c : w), null);
        const sum = (k: "passed" | "failed" | "referenceUnavailable" | "skipped") => mine.reduce((t, s) => t + s[k], 0);
        const failed = sum("failed") + all.filter((c) => ratio(c) > 1).length;
        const status = failed
          ? "failing"
          : distinct.size
            ? distinct.size >= 10 && kinds.edge >= 1 && (!needsFuzz(area, x.id) || kinds.fuzz >= 1)
              ? "verified"
              : "compared"
            : mine.length
              ? sum("passed")
                ? "named"
                : "reference_unavailable"
              : "untested";
        return {
          id: x.id,
          label: x.label,
          reference: x.reference,
          ...placeOf(area, x.id),
          status,
          suites: mine.map((s) => s.file),
          tests: { passed: sum("passed"), failed: sum("failed"), referenceUnavailable: sum("referenceUnavailable"), skipped: sum("skipped") },
          parity: { cases: distinct.size, explicit: new Set(explicit.map((c) => c.case)).size, legacy: new Set(legacy.map((c) => `${c.suite}|${c.case}`)).size, edge: kinds.edge, fuzz: kinds.fuzz, needsFuzz: needsFuzz(area, x.id), corpora: [...new Set(explicit.map((c) => c.corpus).filter(Boolean))], worst: worst ? { case: worst.case, maxError: worst.maxError, tolerance: worst.tolerance } : null },
          divergences: divergencesFor(area as ValidationArea, x.id),
        };
      });

    const summary = {
      format: "spinoml-validation-summary",
      version: 2,
      generatedAt: new Date().toISOString(),
      appVersion: APP_VERSION,
      environment: environment(root),
      note: "Status (Proving scientific accuracy §4): verified = ≥ 10 passing comparison cases with ≥ 1 edge case (and ≥ 1 fuzzing batch where required); compared = ≥ 1 passing comparison case; named = only mentioned by a suite; untested = nothing. A comparison case is a tolerance comparison |a − b| ≤ tol · max(1, |reference|) attributed to the item (records naming it, or legacy records whose case name starts with its id). worst = largest error / tolerance. referenceUnavailable: tests that could not run because a reference package is missing on the machine that ran them.",
      totals: {
        suites: suites.length,
        tests: suites.reduce((t, s) => t + s.tests, 0),
        passed: suites.reduce((t, s) => t + s.passed, 0),
        failed: suites.reduce((t, s) => t + s.failed, 0),
        referenceUnavailable: suites.reduce((t, s) => t + s.referenceUnavailable, 0),
        skipped: suites.reduce((t, s) => t + s.skipped, 0),
        parityCases: suites.reduce((t, s) => t + s.cases.length, 0),
      },
      algorithms: entry("algorithm"),
      operations: entry("operation"),
      metrics: entry("metric"),
      charts: entry("chart"),
      annex: entry("annex"),
      suites,
    };
    fs.mkdirSync(path.join(root, "validation"), { recursive: true });
    fs.writeFileSync(path.join(root, "validation/summary.json"), JSON.stringify(summary, null, 2) + "\n");
    writeMatrix(summary);
    expect(summary.totals.tests).toBeGreaterThan(0);
  });
});

type Entry = { id: string; label: string; reference: string | null; engine: string; component: string; status: string; suites: string[]; parity: { cases: number; edge: number; fuzz: number; needsFuzz: boolean; worst: { maxError: number | null; tolerance: number } | null } };

/** The traceability matrix (Proving scientific accuracy §1): one row per item, JSON and Markdown. */
function writeMatrix(s: { generatedAt: string; appVersion: string; algorithms: Entry[]; operations: Entry[]; metrics: Entry[]; charts: Entry[]; annex: Entry[] }): void {
  const rows = (["algorithms", "operations", "metrics", "charts", "annex"] as const).flatMap((area) => s[area].map((e) => ({ area: area === "annex" ? "annex" : area.slice(0, -1), ...e })));
  const counts: Record<string, number> = {};
  for (const r of rows) counts[r.status] = (counts[r.status] ?? 0) + 1;
  const json = {
    format: "spinoml-accuracy-matrix",
    version: 1,
    generatedAt: s.generatedAt,
    appVersion: s.appVersion,
    counts,
    items: rows.map((r) => ({ area: r.area, id: r.id, label: r.label, engine: r.engine, component: r.component, reference: r.reference, status: r.status, cases: r.parity.cases, edge: r.parity.edge, fuzz: r.parity.fuzz, needsFuzz: r.parity.needsFuzz, worstRatio: r.parity.worst && r.parity.worst.maxError !== null && r.parity.worst.tolerance > 0 ? r.parity.worst.maxError / r.parity.worst.tolerance : null, suites: r.suites })),
  };
  fs.writeFileSync(path.join(root, "validation/matrix.json"), JSON.stringify(json, null, 1) + "\n");
  const esc = (x: string | null) => (x ?? "—").replace(/\|/g, "\\|");
  const lines = [
    "# Traceability matrix",
    "",
    `Generated ${s.generatedAt} (SpinoML ${s.appVersion}) by \`npm run accuracy\`. Do not edit: see \"Proving scientific accuracy\" in README.md.`,
    "",
    `Status counts: ${Object.entries(counts).map(([k, v]) => `${k} ${v}`).join(" · ")}.`,
    "",
  ];
  for (const engine of ["preprocessing", "models", "predictions", "visualization"]) {
    const mine = json.items.filter((r) => r.engine === engine);
    lines.push(`## ${engine} (${mine.length})`, "", "| Component | Item | Reference | Status | Cases | Edge | Fuzz | Worst error / tolerance |", "|---|---|---|---|---|---|---|---|");
    for (const r of [...mine].sort((a, b) => (a.component + a.id).localeCompare(b.component + b.id))) lines.push(`| ${r.component} | ${esc(r.label)} (\`${r.id}\`) | ${esc(r.reference)} | ${r.status} | ${r.cases} | ${r.edge} | ${r.needsFuzz ? r.fuzz : "n/a"} | ${r.worstRatio === null ? "—" : r.worstRatio.toExponential(1)} |`);
    lines.push("");
  }
  fs.writeFileSync(path.join(root, "validation/matrix.md"), lines.join("\n"));
}


/** Context of the run (Proving scientific accuracy §6.3): code, engine, machine, reference libraries, corpus. */
function environment(root: string): Record<string, unknown> {
  const git = spawnSync("git", ["rev-parse", "HEAD"], { cwd: root, encoding: "utf8" });
  const dirty = spawnSync("git", ["status", "--porcelain"], { cwd: root, encoding: "utf8" });
  const wasm = path.join(root, "build/spinoml-engine.wasm");
  const py = spawnSync("python3", ["-c", "import json, platform, importlib.metadata as m\nlibs = {}\nfor p in ['numpy', 'scipy', 'scikit-learn', 'statsmodels', 'pandas', 'matplotlib', 'torch', 'mpmath']:\n    try: libs[p] = m.version(p)\n    except Exception: libs[p] = None\nprint(json.dumps({'python': platform.python_version(), 'libraries': libs}))"], { encoding: "utf8" });
  const manifest = path.join(root, "tests/accuracy/corpus/manifest.json");
  return {
    gitCommit: git.status === 0 ? git.stdout.trim() : null,
    gitDirty: dirty.status === 0 ? dirty.stdout.trim().length > 0 : null,
    engineSha256: fs.existsSync(wasm) ? crypto.createHash("sha256").update(fs.readFileSync(wasm)).digest("hex") : null,
    os: `${os.type()} ${os.release()}`,
    platform: process.platform,
    arch: process.arch,
    cpu: os.cpus()[0]?.model ?? null,
    node: process.version,
    reference: py.status === 0 ? JSON.parse(py.stdout) : null,
    corpus: fs.existsSync(manifest) ? Object.fromEntries(Object.entries((JSON.parse(fs.readFileSync(manifest, "utf8")) as { files: Record<string, { sha256: string }> }).files).map(([k, v]) => [k, v.sha256])) : null,
  };
}
