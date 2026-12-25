/** Calibration of the statistical tests: p-values under the null hypothesis, uniform (continuous tests: KS) and with the type I error at α = 0.05 within its 99 % binomial margin (discrete tests: at most α + margin) (Proving scientific accuracy §3.6.1). */
import { delong, mcnemar, pairedT, wilcoxon } from "../../../../src/engine/compare-api";
import type { EngineExports } from "../../../../src/engine/types";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { seeded } from "../../datasets";
import { normals } from "../metrics/supervised.shared";

type Gen = (ex: EngineExports, r: () => number) => number;
function calib(name: string, reps: number, seed: number, discrete: boolean, gen: Gen): AnnexCase {
  let p: number[] = [];
  return {
    name: `${name}, ${reps} null replicates`, tol: 0,
    get input() { return { p, discrete }; },
    spino: (ex) => { const r = seeded(seed); p = Array.from({ length: reps }, () => gen(ex, r)); return [1, 1]; },
  } as AnnexCase;
}
const tP = (n: number, ties = 0): Gen => (ex, r) => pairedT(ex, normals(r, n).map((v) => (ties ? Math.round(v / ties) * ties : v))).pValue;
const wP = (n: number, ties = 0): Gen => (ex, r) => { const d = normals(r, n).map((v) => (ties ? Math.round(v / ties) * ties : v)).filter((v) => v !== 0); return d.length < 2 ? 1 : wilcoxon(ex, d).pValue; };
const mP = (m: number, exact: boolean): Gen => (ex, r) => { let b = 0, c = 0; for (let i = 0; i < m; i++) if (r() < 0.3) (r() < 0.5 ? b++ : c++); return b + c === 0 && !exact ? 1 : mcnemar(ex, b, c, exact).pValue; };
const dP = (n: number): Gen => (ex, r) => {
  const y = Array.from({ length: n }, (_, i) => (i % 2));
  const e1 = normals(r, n), e2 = normals(r, n);
  return delong(ex, y, y.map((v, i) => v + 1.2 * e1[i]!), y.map((v, i) => v + 1.2 * e2[i]!)).pValue;
};

annexSuite({
  url: import.meta.url,
  component: "tests",
  script: "annex/stochastic.py",
  timeout: 900_000,
  items: {
    calibration: {
      cases: () => [
        calib("paired t, n 5", 2000, 1, false, tP(5)),
        calib("paired t, n 30", 2000, 2, false, tP(30)),
        calib("paired t, n 200", 2000, 3, false, tP(200)),
        calib("Wilcoxon exact, n 8", 2000, 4, true, wP(8)),
        calib("Wilcoxon exact, n 25", 2000, 5, true, wP(25)),
        calib("Wilcoxon normal approximation, n 80", 2000, 6, false, wP(80)),
        calib("Wilcoxon with ties (tie correction), n 60", 2000, 7, true, wP(60, 0.5)),
        calib("McNemar exact, 40 pairs", 2000, 8, true, mP(40, true)),
        calib("McNemar χ², 200 pairs", 2000, 9, true, mP(200, false)),
        calib("DeLong, n 100", 1000, 10, false, dP(100)),
        calib("DeLong, n 400", 1000, 11, false, dP(400)),
      ],
      edge: () => [calib("McNemar exact, 6 pairs (very discrete)", 2000, 12, true, mP(6, true))],
    },
  },
});
