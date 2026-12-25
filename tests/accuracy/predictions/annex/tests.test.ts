/** The comparison tests (McNemar, DeLong, paired t, corrected t, Wilcoxon) against statsmodels / SciPy / NumPy (Proving scientific accuracy §3.6). */
import { delong, mcnemar, pairedT, wilcoxon } from "../../../../src/engine/compare-api";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { MetricUndefinedError } from "../../../../src/engine/metrics-api";

/** An undefined test (SpinoML raises MetricUndefinedError) is compared as missing values. */
const orNull = (n: number, f: () => number[]): number[] | Array<null> => { try { return f(); } catch (e) { if (e instanceof MetricUndefinedError) return Array(n).fill(null); throw e; } };
import { classIds, classifierInput, normals } from "../../predictions/metrics/supervised.shared";
import { seeded } from "../../datasets";

const mc = (name: string, b: number, c: number, exact: boolean): AnnexCase => ({ name: `${name}: b ${b}, c ${c}, ${exact ? "exact" : "χ²"}`, input: { b, c, exact }, spino: (ex) => orNull(2, () => { const r = mcnemar(ex, b, c, exact); return [r.statistic, r.pValue]; }) });
const pt = (name: string, d: number[]): AnnexCase => ({ name, input: { d }, spino: (ex) => orNull(4, () => { const r = pairedT(ex, d); return [r.statistic, r.pValue, r.df, r.meanDifference]; }) });
const ct = (name: string, d: number[], ratio: number): AnnexCase => ({ name: `${name}, test/train ${ratio}`, input: { d, ratio }, spino: (ex) => orNull(4, () => { const r = pairedT(ex, d, ratio); return [r.statistic, r.pValue, r.df, r.meanDifference]; }) });
const wx = (name: string, d: number[]): AnnexCase => ({ name, input: { d }, spino: (ex) => orNull(2, () => { const r = wilcoxon(ex, d); return [r.statistic, r.pValue]; }) });
const dl = (name: string, y: number[], s1: number[], s2: number[], corpus?: string): AnnexCase => ({ name, ...(corpus ? { corpus } : {}), input: { y, s1, s2 }, spino: (ex) => { const r = delong(ex, y, s1, s2); return [r.aucA, r.aucB, r.z, r.pValue, r.se]; } });

/** Differences of two scores (cross-validation folds, per-row errors…): normal, heavy-tailed, with ties. */
const diffs = (seed: number, n: number, shift: number, tie = 0) => { const r = seeded(seed); return normals(r, n).map((v) => { const x = shift + v * (r() < 0.1 ? 4 : 1); return tie ? Math.round(x / tie) * tie : x; }); };
const delongCase = (corpus: string, seed: number): AnnexCase => {
  const { y, k } = classIds(corpus);
  const yb = y.map((v) => (v === 0 ? 0 : 1));
  const r = seeded(seed);
  const a = classifierInput(yb, 2, r, 2.0);
  const b = classifierInput(yb, 2, r, 1.2, seed % 2 ? 0.05 : undefined);
  void k;
  return dl(`two classifiers on ${corpus}`, yb, yb.map((_, i) => a.proba![2 * i + 1]!), yb.map((_, i) => b.proba![2 * i + 1]!), corpus);
};

annexSuite({
  url: import.meta.url,
  component: "tests",
  script: "annex/stat_tests.py",
  items: {
    mcnemar: {
      cases: () => [[3, 9, true], [12, 4, true], [0, 7, true], [25, 25, true], [40, 18, true], [3, 9, false], [12, 4, false], [40, 18, false], [130, 95, false], [7, 0, false]].map(([b, c, e], i) => mc(`table ${i + 1}`, b as number, c as number, e as boolean)),
      edge: () => [mc("no discordant pairs", 0, 0, true), mc("no discordant pairs", 0, 0, false), mc("large counts (exact)", 600, 640, true)],
      fuzz: { seed: 9700, count: 100, make: (r) => mc("", Math.floor(r() * 60), Math.floor(r() * 60), r() < 0.5) },
    },
    paired_t: {
      cases: () => Array.from({ length: 10 }, (_, i) => pt(`differences ${i + 1}: n ${[5, 10, 20, 50, 200][i % 5]}`, diffs(700 + i, [5, 10, 20, 50, 200][i % 5]!, [0, 0.3, -0.5, 1, 0.05][i % 5]!))),
      edge: () => [pt("two differences", [0.1, 0.3]), pt("constant differences (variance 0)", [0.2, 0.2, 0.2]), pt("all zero", [0, 0, 0, 0])],
      fuzz: { seed: 9701, count: 100, make: (r) => pt("", diffs(Math.floor(r() * 1e6), 2 + Math.floor(r() * 40), r() - 0.5)) },
    },
    corrected_t: {
      cases: () => Array.from({ length: 10 }, (_, i) => ct(`folds ${i + 1}: k ${[5, 10, 10, 30, 100][i % 5]}`, diffs(710 + i, [5, 10, 10, 30, 100][i % 5]!, [0.02, 0.01, -0.03, 0.005, 0][i % 5]!), [0.25, 1 / 9, 0.2, 0.5, 1][i % 5]!)),
      edge: () => [ct("constant differences", [0.1, 0.1, 0.1, 0.1], 0.25)],
      fuzz: { seed: 9702, count: 100, make: (r) => ct("", diffs(Math.floor(r() * 1e6), 3 + Math.floor(r() * 30), 0.1 * (r() - 0.5)), r()) },
    },
    wilcoxon: {
      cases: () => Array.from({ length: 12 }, (_, i) => wx(`differences ${i + 1}: n ${[6, 12, 25, 50, 51, 120][i % 6]}${i >= 6 ? ", ties" : ""}`, diffs(720 + i, [6, 12, 25, 50, 51, 120][i % 6]!, [0.2, -0.4, 0.1, 0.3, 0, 0.05][i % 6]!, i >= 6 ? 0.5 : 0))),
      edge: () => [wx("zeros among the differences", [0, 0, 0.5, -1, 2, 0.3, -0.2, 0, 1.5, 3]), wx("every difference equal", [1, 1, 1, 1, 1, 1]), wx("n = 1", [0.7])],
      fuzz: { seed: 9703, count: 100, make: (r) => wx("", diffs(Math.floor(r() * 1e6), 1 + Math.floor(r() * 70), r() - 0.5, r() < 0.3 ? 0.5 : 0)) },
    },
    delong: {
      cases: () => ["bin_small", "bin_medium", "breast_cancer", "edge_ties", "edge_duplicates", "edge_imbalance", "iris", "wine", "digits", "multi_medium"].map((c, i) => delongCase(c, 730 + i)),
      edge: () => [dl("identical scores (z undefined)", [0, 1, 0, 1, 1, 0], [0.1, 0.8, 0.3, 0.6, 0.9, 0.2], [0.1, 0.8, 0.3, 0.6, 0.9, 0.2]), dl("perfect vs tied scores", [0, 0, 1, 1, 0, 1], [0.1, 0.2, 0.8, 0.9, 0.3, 0.7], [0.5, 0.5, 0.5, 0.5, 0.5, 0.5])],
      fuzz: { seed: 9704, count: 40, make: (r) => { const n = 6 + Math.floor(r() * 60); const y = Array.from({ length: n }, (_, i) => (i < 2 ? i : r() < 0.4 ? 1 : 0)); const s = () => y.map((v) => Math.round((v * (0.5 + r()) + r()) * 20) / 20); return dl("", y, s(), s()); } },
    },
  },
});
