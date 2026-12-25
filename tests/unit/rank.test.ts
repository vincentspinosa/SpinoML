/** Standings of models on one metric (Predict): direction, ideal value, ties, missing values. */
import { describe, expect, it } from "vitest";
import { canRank, ordinal, ranks, standingOrder } from "../../src/predictions/rank";

describe("model standings", () => {
  it("higher is better, lower is better, ties share a rank, missing values come last", () => {
    const hi = { id: "accuracy", direction: "higher" as const };
    expect(ranks(hi, [0.8, 0.9, 0.8, null])).toEqual([2, 1, 2, null]);
    expect(standingOrder(hi, [0.8, 0.9, 0.8, null])).toEqual([1, 0, 2, 3]);
    const lo = { id: "rmse", direction: "lower" as const };
    expect(ranks(lo, [3, 1, Number.NaN, 2])).toEqual([3, 1, null, 2]);
  });
  it("interval coverage: closest to its nominal level; the outlier share cannot rank", () => {
    const cov = { id: "interval_coverage", direction: "none" as const };
    expect(canRank(cov)).toBe(true);
    expect(ranks(cov, [0.99, 0.94, 0.9])).toEqual([2, 1, 3]);
    expect(canRank({ id: "outlier_share", direction: "none" })).toBe(false);
  });
  it("ordinals", () => {
    expect([1, 2, 3, 4, 11, 12, 13, 21, 22, 101].map(ordinal)).toEqual(["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "101st"]);
  });
});
