/**
 * ccpAlpha cuts every tree of a forest, whatever the number of trees and their size. Each tree is compared with the
 * definition of the pruning: the smallest part of the full tree with the lowest total of error + alpha × leaves
 * (Breiman et al., 1984). Here it is calculated from the leaves to the root, and not as the engine does it.
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { fitRandomForest } from "../../src/engine/cart-api";
import { decodeNodes } from "../helpers/one-tree";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
let ex: EngineExports;
beforeAll(async () => {
  const s = await instantiateEngine(fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")));
  if (!s.ok) throw new Error(s.causes.join("; "));
  ex = s.exports;
});

type Options = Parameters<typeof fitRandomForest>[4];
const FEATURES = 3;

/** Rows of three numbers between 0 and 1, and a target with noise (a class from 0 to 2, for a classifier). */
function rows(n: number, task: Options["task"]): { X: number[]; y: number[] } {
  let s = 12345;
  const random = () => (s = (s * 48271) % 2147483647) / 2147483647;
  const X = Array.from({ length: n * FEATURES }, random);
  const y = Array.from({ length: n }, (_, i) => X[i * FEATURES]! * 4 + X[i * FEATURES + 1]! + random() * 2);
  return { X, y: task === "regressor" ? y : y.map((v) => (v < 2.5 ? 0 : v < 4.5 ? 1 : 2)) };
}

/** The trees of the pruned forest: how many are not the ones of the definition, and how many lost no branch. */
function check(n: number, options: Options, ccpAlpha: number): { trees: number; nodes: number; wrong: number; uncut: number } {
  const { X, y } = rows(n, options.task);
  const full = fitRandomForest(ex, X, y, FEATURES, options);
  const pruned = fitRandomForest(ex, X, y, FEATURES, { ...options, ccpAlpha });
  const [a, b] = [decodeNodes(full), decodeNodes(pruned)];
  let [wrong, uncut] = [0, 0];
  full.treeRoots.forEach((root, t) => {
    const stays = new Set<number>();
    /** The lowest total from this node down: as a leaf, or with its branches. */
    const lowest = (i: number): number => {
      const leaf = (a[i]!.nSamples / a[root]!.nSamples) * full.impurities![i]! + ccpAlpha;
      if (a[i]!.feature < 0) return leaf;
      const branches = lowest(a[i]!.left) + lowest(a[i]!.right);
      if (branches >= leaf) return leaf;
      stays.add(i);
      return branches;
    };
    lowest(root);
    let cuts = 0;
    const same = (i: number, j: number): boolean => {
      const [p, q] = [a[i]!, b[j]!];
      if (stays.has(i)) return q.feature === p.feature && q.threshold === p.threshold && same(p.left, q.left) && same(p.right, q.right);
      if (p.feature >= 0) cuts++;
      return q.feature < 0 && q.nSamples === p.nSamples && q.value === p.value;
    };
    if (!same(root, pruned.treeRoots[t]!)) wrong++;
    if (!cuts) uncut++;
  });
  return { trees: full.treeRoots.length, nodes: full.nodeCount, wrong, uncut };
}

describe("ccpAlpha", () => {
  it("cuts each tree of a forest of 200 trees", () => {
    for (const [options, alpha] of [
      [{ task: "regressor", nEstimators: 200, seed: 1n }, 0.01],
      [{ task: "classifier", nClasses: 3, nEstimators: 200, seed: 2n }, 0.0123],
      [{ task: "classifier", nClasses: 3, criterion: "entropy", nEstimators: 200, maxSamples: 0.5, seed: 3n }, 0.0234],
    ] as Array<[Options, number]>) {
      const r = check(options.task === "regressor" ? 150 : 400, options, alpha);
      expect(r, JSON.stringify(options, (_k, v) => (typeof v === "bigint" ? String(v) : v))).toMatchObject({ trees: 200, wrong: 0, uncut: 0 });
    }
  });

  it("cuts a tree of more than 20,000 nodes", () => {
    const r = check(12_000, { task: "regressor", nEstimators: 1, bootstrap: false, seed: 1n }, 0.0005);
    expect(r).toMatchObject({ trees: 1, wrong: 0, uncut: 0 });
    expect(r.nodes).toBeGreaterThan(20_000);
  });

  it("gives the same forest when the trees are grown a few at a time, as for a progress bar", () => {
    const { X, y } = rows(150, "regressor");
    const options: Options = { task: "regressor", nEstimators: 200, ccpAlpha: 0.01, seed: 1n };
    const [whole, parts] = [fitRandomForest(ex, X, y, FEATURES, options), fitRandomForest(ex, X, y, FEATURES, { ...options, progress: {} })];
    expect(decodeNodes(parts)).toEqual(decodeNodes(whole));
    expect(parts.treeRoots).toEqual(whole.treeRoots);
  });
});
