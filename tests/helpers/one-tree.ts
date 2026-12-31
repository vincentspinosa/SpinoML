/** One decision tree: a random forest of a single tree without bootstrap, in the shape the tree tests read. */
import type { EngineExports } from "../../src/engine/types";
import { fitRandomForest, predictRandomForest, type ForestFitResult } from "../../src/engine/cart-api";

export type { TreeCriterion } from "../../src/engine/cart-api";
type ForestOptions = Parameters<typeof fitRandomForest>[4];
export type TreeFitResult = ForestFitResult & { root: number; impurities: number[] };

export function fitDecisionTree(ex: EngineExports, X: number[], y: number[], nFeatures: number, options: Omit<ForestOptions, "nEstimators" | "bootstrap" | "oobScore">): TreeFitResult {
  const fit = fitRandomForest(ex, X, y, nFeatures, { maxFeatures: null, ...options, nEstimators: 1, bootstrap: false });
  return { ...fit, root: fit.treeRoots[0]!, impurities: fit.impurities! };
}

export const predictDecisionTree = (ex: EngineExports, X: number[], fit: TreeFitResult): number[] => predictRandomForest(ex, X, fit).predictions;

export interface TreeNodeView {
  feature: number;
  left: number;
  right: number;
  nSamples: number;
  threshold: number;
  value: number;
}

/** Decode the packed node array (4 i32 + 2 f64 per node). */
export function decodeNodes(fit: { nodes: number[]; nodeCount: number }): TreeNodeView[] {
  const f = Float64Array.from(fit.nodes, (v) => (typeof v === "number" ? v : NaN));
  const i32 = new Int32Array(f.buffer);
  // Leaf pairs (−1, −1) whose NaN payload JavaScript canonicalized (see writeTreeNodes).
  for (let i = 0; i < fit.nodeCount; i++) {
    if (Number.isNaN(f[i * 4]!)) {
      i32[i * 8] = -1;
      i32[i * 8 + 1] = -1;
    }
  }
  const out: TreeNodeView[] = [];
  for (let i = 0; i < fit.nodeCount; i++) {
    out.push({ feature: i32[i * 8]!, left: i32[i * 8 + 1]!, right: i32[i * 8 + 2]!, nSamples: i32[i * 8 + 3]!, threshold: f[i * 4 + 2]!, value: f[i * 4 + 3]! });
  }
  return out;
}
