/** Decision-tree tools: cost-complexity pruning path (Wasm) and rule export (formatting only). */
import type { EngineExports } from "./types";
import { alloc, readF64, writeF64, writeTreeNodes } from "./memory";
import type { TreeFitResult } from "./cart-api";

/**
 * sklearn DecisionTree*.cost_complexity_pruning_path on the fitted tree:
 * effective α values (ascending, first 0) and the total leaf impurity at each.
 * Refit with ccpAlpha = one of the α to get that subtree.
 */
export function pruningPath(ex: EngineExports, fit: TreeFitResult): { ccpAlphas: number[]; impurities: number[] } {
  const n = fit.nodeCount;
  const nodes = alloc(ex, Math.max(1, n) * 32);
  writeTreeNodes(ex, nodes, fit.nodes, 4);
  const imp = alloc(ex, Math.max(1, n) * 8);
  writeF64(ex, imp, fit.impurities);
  let w = 0;
  if (fit.nodeWeights && fit.nodeWeights.length >= n) {
    w = alloc(ex, n * 8);
    writeF64(ex, w, fit.nodeWeights);
  }
  const outA = alloc(ex, (n + 2) * 8);
  const outI = alloc(ex, (n + 2) * 8);
  const len = ex.cartPruningPath(nodes, imp, w, n, fit.root, alloc(ex, n * 48 + 64), outA, outI);
  if (len < 0) throw new Error(`Wasm cartPruningPath failed with code ${len}`);
  return { ccpAlphas: Array.from(readF64(ex, outA, len)), impurities: Array.from(readF64(ex, outI, len)) };
}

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

export interface TreeRule {
  conditions: string[];
  /** Regression value, or the class with the highest leaf frequency. */
  prediction: number | string;
  /** Class frequencies of the leaf (classification). */
  classProportions?: number[];
  samples: number;
}

/**
 * IF … THEN rules, one per leaf (depth-first, left = "≤"), and an indented
 * text like sklearn.tree.export_text. Numbers are formatted, not computed.
 */
export function exportTreeRules(
  fit: TreeFitResult,
  featureNames: string[],
  options: { decimals?: number; classLabels?: string[] } = {},
): { rules: TreeRule[]; text: string } {
  const nodes = decodeNodes(fit);
  const dp = options.decimals ?? 4;
  const fmt = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(dp));
  const rules: TreeRule[] = [];
  const lines: string[] = [];
  const k = fit.nClasses;
  const leafOut = (i: number): Pick<TreeRule, "prediction" | "classProportions"> => {
    if (k >= 2 && fit.classProbs.length >= (i + 1) * k) {
      const pr = fit.classProbs.slice(i * k, (i + 1) * k);
      let best = 0;
      for (let c = 1; c < k; c++) if (pr[c]! > pr[best]!) best = c;
      return { prediction: options.classLabels?.[best] ?? best, classProportions: pr };
    }
    return { prediction: nodes[i]!.value };
  };
  const walk = (i: number, depth: number, conds: string[]) => {
    const nd = nodes[i]!;
    const pad = "|   ".repeat(depth);
    if (nd.feature < 0) {
      const o = leafOut(i);
      rules.push({ conditions: conds, ...o, samples: nd.nSamples });
      lines.push(`${pad}|--- ${k >= 2 ? `class: ${o.prediction}` : `value: [${fmt(o.prediction as number)}]`}  (samples: ${nd.nSamples})`);
      return;
    }
    const name = featureNames[nd.feature] ?? `feature_${nd.feature}`;
    const le = `${name} <= ${fmt(nd.threshold)}`;
    const gt = `${name} >  ${fmt(nd.threshold)}`;
    lines.push(`${pad}|--- ${le}`);
    walk(nd.left, depth + 1, [...conds, le]);
    lines.push(`${pad}|--- ${gt}`);
    walk(nd.right, depth + 1, [...conds, gt.replace(">  ", "> ")]);
  };
  walk(fit.root, 0, []);
  return { rules, text: lines.join("\n") };
}
