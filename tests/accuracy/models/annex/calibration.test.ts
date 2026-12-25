/** The calibration maps of CalibratedClassifier: isotonic (vs sklearn IsotonicRegression) and Platt's sigmoid (vs its exact optimum) (Proving scientific accuracy §3.2). */
import { isotonicFit, isotonicPredict, sigmoidFit } from "../../../../src/engine/calibration-api";
import { annexSuite, grid, type AnnexCase } from "../../annex.shared";
import { classIds, classifierInput } from "../../predictions/metrics/supervised.shared";
import { seeded } from "../../datasets";

/** Scores of a classifier on a corpus (logit of its positive-class probability) and the 0/1 truth. */
function scores(corpus: string, seed: number, q: number, round?: number) {
  const y = classIds(corpus).y.map((v) => (v === 0 ? 0 : 1));
  const inp = classifierInput(y, 2, seeded(seed), q, round);
  const p = y.map((_, i) => inp.proba![2 * i + 1]!);
  const c = (v: number) => Math.min(1 - 1e-9, Math.max(1e-9, v));
  return { y, f: p.map((v) => Math.log(c(v) / (1 - c(v)))), p };
}
const iso = (name: string, x: number[], y: number[], w: number[] | null, corpus?: string): AnnexCase => {
  const q = [...grid(Math.min(...x) - 1, Math.max(...x) + 1, 50), ...x.slice(0, 30)];
  return { name, ...(corpus ? { corpus } : {}), input: { x, y, w, q }, spino: (ex) => isotonicPredict(ex, isotonicFit(ex, x, y, w ?? undefined), q) };
};
const sig = (name: string, f: number[], y: number[], corpus?: string): AnnexCase => {
  const q = grid(Math.min(...f), Math.max(...f), 40);
  return { name, ...(corpus ? { corpus } : {}), input: { x: f, y, q }, spino: (ex) => { const s = sigmoidFit(ex, f, y); return [s.a, s.b, ...q.map((v) => 1 / (1 + Math.exp(s.a * v + s.b)))]; } };
};
const BIN = ["bin_small", "bin_medium", "breast_cancer", "edge_imbalance", "edge_ties"];

annexSuite({
  url: import.meta.url,
  component: "calibration",
  script: "annex/calibration.py",
  items: {
    isotonic: {
      cases: () => BIN.flatMap((c, i) => { const s = scores(c, 800 + i, 1.5, i % 2 ? 0.05 : undefined); const w = i % 2 ? s.y.map((_, k) => 0.5 + ((k * 7) % 5) / 4) : null; return [iso(`${c}: probabilities${i % 2 ? " (rounded, ties), weighted" : ""}`, s.p, s.y, w, c), iso(`${c}: scores`, s.f, s.y, null, c)]; }),
      edge: () => [iso("one row", [0.3], [1], null), iso("decreasing data (one pooled block)", [1, 2, 3, 4], [1, 1, 0, 0], null), iso("all x equal", [0.5, 0.5, 0.5], [0, 1, 1], [1, 2, 1])],
      fuzz: { seed: 9810, count: 40, make: (r) => { const n = 2 + Math.floor(r() * 40); const x = Array.from({ length: n }, () => Math.round(r() * 20) / 20); return iso("", x, x.map((v) => (r() < v ? 1 : 0)), r() < 0.5 ? x.map(() => 0.5 + r()) : null); } },
    },
    sigmoid: {
      tol: 1e-9,
      cases: () => BIN.flatMap((c, i) => { const a = scores(c, 820 + i, 1.5); const b = scores(c, 830 + i, 0.6, 0.05); return [sig(`${c}: confident scores`, a.f, a.y, c), sig(`${c}: weak scores (ties)`, b.f, b.y, c)]; }),
      edge: () => [sig("perfectly separated scores", [-3, -2, -1, 1, 2, 3], [0, 0, 0, 1, 1, 1]), sig("one class", [-1, 0, 1], [1, 1, 1])],
      fuzz: { seed: 9811, count: 30, make: (r) => { const n = 4 + Math.floor(r() * 60); const f = Array.from({ length: n }, () => (r() - 0.5) * 8); return sig("", f, f.map((v) => (r() < 1 / (1 + Math.exp(-v)) ? 1 : 0))); } },
    },
  },
});
