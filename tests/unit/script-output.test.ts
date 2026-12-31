/** Where the split of a script's output goes among its steps. */
import { describe, expect, it } from "vitest";
import { makeStep, newScript } from "../../src/pipeline/serialize";
import "../../src/pipeline/ops";
import { DEFAULT_OUTPUT, placeSplit, withMode } from "../../src/workflow/script-output";

describe("script output", () => {
  it("places the split after whole-dataset steps and before the first learning step; reports row-mixing steps after it", () => {
    const steps = [makeStep("drop_duplicates", ["g"]), makeStep("scale_standard", ["x"]), makeStep("group_by", ["x"], { keys: ["g"] })];
    const p = placeSplit({ ...newScript("s"), steps }, withMode(DEFAULT_OUTPUT, "train_test"), "y");
    expect(p.splitAt).toBe(1);
    expect(p.pipeline.steps.map((s) => s.opId)).toEqual(["drop_duplicates", "split_train_test", "scale_standard", "group_by"]);
    expect(p.conflicts).toEqual([expect.objectContaining({ stepIndex: 2 })]);
    expect(placeSplit({ ...newScript("s"), steps }, DEFAULT_OUTPUT, null).pipeline.steps.length).toBe(3);
  });
});
