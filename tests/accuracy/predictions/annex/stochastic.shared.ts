/** Shared helpers for the stochastic annex suites. */
import { seeded } from "../../datasets";
import { normals } from "../metrics/supervised.shared";
export const STATS: Record<string, (a: number[]) => number> = {
  mean: (a) => a.reduce((s, v) => s + v, 0) / a.length,
  median: (a) => { const s = [...a].sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2; },
  std: (a) => { const m = a.reduce((s, v) => s + v, 0) / a.length; return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1)); },
};
export const normalSample = (seed: number, n: number, mu = 0) => normals(seeded(seed), n).map((v) => v + mu);
