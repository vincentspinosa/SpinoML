/** The divergence table names only registered ids (engines plan 9.1). */
import { describe, expect, it } from "vitest";
import "../../src/models/specs";
import "../../src/pipeline/ops";
import "../../src/metrics/specs";
import "../../src/charts/specs";
import { listCharts } from "../../src/charts/registry";
import { listAlgorithms } from "../../src/models/registry";
import { listOperations } from "../../src/pipeline/registry";
import { listMetrics } from "../../src/metrics/registry";
import { DIVERGENCES } from "../../src/validation/divergences";
import { annexItems } from "../../src/validation/annex";

describe("validation divergences", () => {
  it("every entry belongs to a registered algorithm, operation or metric and is complete", () => {
    const known = {
      algorithm: new Set(listAlgorithms({ includeBaselines: true }).map((a) => a.id)),
      operation: new Set(listOperations().map((o) => o.id)),
      metric: new Set(listMetrics().map((m) => m.id)),
      chart: new Set(listCharts().map((c) => c.kind)),
      annex: new Set(annexItems().map((a) => a.id)),
    };
    for (const area of ["algorithm", "operation", "metric", "chart", "annex"] as const) {
      for (const [id, list] of Object.entries(DIVERGENCES[area])) {
        expect(known[area].has(id), `${area} ${id}`).toBe(true);
        for (const d of list) {
          expect(["divergence", "not_supported"]).toContain(d.kind);
          expect(d.topic.length > 2 && d.detail.length > 10, `${area} ${id} ${d.topic}`).toBe(true);
        }
      }
    }
  });
});
