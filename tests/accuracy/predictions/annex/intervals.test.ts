/** The Wilson score interval against statsmodels proportion_confint(method="wilson") (Proving scientific accuracy §3.6). */
import { wilsonInterval } from "../../../../src/engine/stats-api";
import { annexSuite, type AnnexCase } from "../../annex.shared";

const w = (name: string, k: number, n: number, level: number): AnnexCase => ({ name: `${name}: ${k} / ${n}, level ${level}`, input: { k, n, level }, spino: (ex) => wilsonInterval(ex, k, n, level) });
annexSuite({
  url: import.meta.url,
  component: "intervals",
  script: "annex/stat_tests.py",
  items: {
    wilson: {
      cases: () => [[45, 100, 0.95], [1, 30, 0.95], [29, 30, 0.95], [500, 2000, 0.99], [7, 11, 0.9], [1234, 1500, 0.95], [3, 600, 0.95], [50, 50, 0.8], [0, 40, 0.95], [18, 19, 0.999], [987, 1000, 0.95]].map(([k, n, l], i) => w(`proportion ${i + 1}`, k!, n!, l!)),
      edge: () => [w("k = 0", 0, 1, 0.95), w("k = n", 1, 1, 0.95), w("huge n", 4e8, 1e9, 0.95)],
      fuzz: { seed: 9710, count: 200, make: (r) => { const n = 1 + Math.floor(r() * 10 ** (1 + 4 * r())); return w("", Math.floor(r() * (n + 1)), n, [0.8, 0.9, 0.95, 0.99][Math.floor(r() * 4)]!); } },
    },
  },
});
