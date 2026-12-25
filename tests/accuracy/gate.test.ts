/**
 * The accuracy gate (Proving scientific accuracy §1): the traceability matrix
 * (validation/matrix.json, rebuilt by every full `npm run accuracy`) must list exactly the items
 * the code has today — every registry item and every annex item — and every item must have at
 * least one passing comparison with a reference, except the known gaps of
 * validation/known-gaps.json. That list only shrinks: an item that gains a comparison must leave it
 * (the gate says so). A new model, operation, metric, chart or annex option cannot ship without its
 * proof.
 */
import { describe, expect, it } from "vitest";
import fs from "node:fs";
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
import { annexItems } from "../../src/validation/annex";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const read = <T,>(p: string): T | null => (fs.existsSync(path.join(root, p)) ? (JSON.parse(fs.readFileSync(path.join(root, p), "utf8")) as T) : null);

interface MatrixItem { area: string; id: string; status: string; cases: number }
const matrix = read<{ items: MatrixItem[] }>("validation/matrix.json");
const gaps = new Set(read<{ items: string[] }>("validation/known-gaps.json")?.items ?? []);
const key = (area: string, id: string) => `${area}:${id}`;
const PROVEN = new Set(["verified", "compared"]);

describe("accuracy gate", () => {
  it("the matrix exists (run `npm run accuracy`)", () => {
    expect(matrix, "validation/matrix.json is missing: run `npm run accuracy`").not.toBeNull();
  });

  it("the matrix lists exactly the items of the code", () => {
    const now = new Set([
      ...listAlgorithms({ includeBaselines: true }).map((a) => key("algorithm", a.id)),
      ...listOperations().map((o) => key("operation", o.id)),
      ...listMetrics().map((m) => key("metric", m.id)),
      ...listCharts().map((c) => key("chart", c.kind)),
      ...annexItems().map((a) => key("annex", a.id)),
    ]);
    const listed = new Set((matrix?.items ?? []).map((i) => key(i.area, i.id)));
    const missing = [...now].filter((k) => !listed.has(k));
    const stale = [...listed].filter((k) => !now.has(k));
    expect(missing, `items of the code missing from the matrix (run \`npm run accuracy\`): ${missing.join(", ")}`).toEqual([]);
    expect(stale, `items in the matrix that no longer exist (run \`npm run accuracy\`): ${stale.join(", ")}`).toEqual([]);
  });

  it("no item fails", () => {
    const failing = (matrix?.items ?? []).filter((i) => i.status === "failing").map((i) => key(i.area, i.id));
    expect(failing, `failing items: ${failing.join(", ")}`).toEqual([]);
  });

  it("every item has a passing comparison, except the known gaps — and the known gaps only shrink", () => {
    const items = matrix?.items ?? [];
    const unproven = items.filter((i) => !PROVEN.has(i.status) && i.status !== "reference_unavailable" && !gaps.has(key(i.area, i.id))).map((i) => `${key(i.area, i.id)} (${i.status})`);
    expect(unproven, `items without a comparison with a reference (add one; see "Proving scientific accuracy" in README.md): ${unproven.join(", ")}`).toEqual([]);
    const closed = items.filter((i) => PROVEN.has(i.status) && gaps.has(key(i.area, i.id))).map((i) => key(i.area, i.id));
    expect(closed, `now compared: remove from validation/known-gaps.json: ${closed.join(", ")}`).toEqual([]);
    const unknown = [...gaps].filter((g) => !items.some((i) => key(i.area, i.id) === g));
    expect(unknown, `known gaps that are not items: ${unknown.join(", ")}`).toEqual([]);
  });
});
