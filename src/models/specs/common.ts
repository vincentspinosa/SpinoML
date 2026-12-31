/** Shared parameter pieces and helpers for algorithm specs. */
import type { ParamSpec, ParamValues } from "../../core/params";
import { seedOf } from "../../core/params";

export const SEED: ParamSpec = { name: "seed", type: "seed", default: "0", doc: "Random seed (results are reproducible for a given seed)." };

export const MAX_FEATURES = (def: "all" | "sqrt" | "log2"): ParamSpec[] => [
  { name: "maxFeatures", type: "enum", default: def, choices: ["all", "sqrt", "log2", "number"], doc: "Features considered at each split." },
  { name: "maxFeaturesValue", type: "number", default: 1, exclusiveMin: true, min: 0, dependsOn: { name: "maxFeatures", values: ["number"] }, doc: "The columns looked at for each split: a share below 1, a number from 1." },
];

export function maxFeaturesOf(p: ParamValues): null | "sqrt" | "log2" | number {
  if (p.maxFeatures === "sqrt" || p.maxFeatures === "log2") return p.maxFeatures;
  if (p.maxFeatures === "number") return p.maxFeaturesValue as number;
  return null;
}

export const seed = (p: ParamValues): bigint => seedOf(p.seed);

/** Binary proba p1 (length n) → n × 2. */
export function twoColumn(p1: number[]): number[] {
  const out: number[] = new Array(p1.length * 2);
  for (let i = 0; i < p1.length; i++) {
    out[2 * i] = 1 - p1[i]!;
    out[2 * i + 1] = p1[i]!;
  }
  return out;
}

/** Class weights for kernels that take them. */
export const classWeightOf = (p: ParamValues): "balanced" | undefined => (p.classWeight === "balanced" ? "balanced" : undefined);

export const CLASS_WEIGHT: ParamSpec = { name: "classWeight", type: "enum", default: "none", choices: ["none", "balanced"], doc: "balanced: weights inversely proportional to class frequencies." };
