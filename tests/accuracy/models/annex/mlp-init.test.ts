/** The 7 MLP initialisations, statistically: variance and mean within the sampling margin, a KS test against the theoretical distribution, the biases (Proving scientific accuracy §3.4.4). */
import { MLP_INIT } from "../../../../src/engine/mlp-api";
import { seedPrng } from "../../../../src/engine/api";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { alloc, i32, readF64 } from "./mlp.shared";

type Init = Exclude<keyof typeof MLP_INIT, "default">;
const SHAPES: Array<[number, number]> = [[400, 300], [50, 2000], [1000, 100], [300, 300], [20, 5000], [2000, 50], [128, 784], [784, 128], [64, 1500], [1500, 64]];

function icase(kind: Init, fanIn: number, fanOut: number, seed: bigint): AnnexCase {
  const n = fanIn * fanOut;
  let w: number[] = [];
  let b: number[] = [];
  const unif = !kind.endsWith("normal");
  // Margins: 5 standard errors of the sample variance (√(2/n)·σ² normal, √(0.8/n)·σ² uniform) and of the mean.
  const tolVar = 5 * Math.sqrt((unif ? 0.8 : 2) / n);
  return {
    name: `${fanIn} → ${fanOut}, seed ${seed}`,
    tol: tolVar,
    get input() { return { w, b, fanIn, fanOut }; },
    spino: (ex) => {
      seedPrng(ex, seed);
      const nP = n + fanOut;
      const P = alloc(ex, nP * 8);
      try {
        if (ex.mlpSetTrainingOptions(MLP_INIT[kind], 0, 0, 0, 0, 2, 0.5, 0.004) !== 0) throw new Error("options refused");
        if (ex.mlpInitWeights(i32(ex, [fanIn, fanOut]), 1, P) !== 0) throw new Error("init failed");
      } finally {
        ex.mlpResetOptions();
      }
      const all = Array.from(readF64(ex, P, nP));
      w = all.slice(0, n);
      b = all.slice(n);
      const mean = w.reduce((s, v) => s + v, 0) / n;
      const v = w.reduce((s, x) => s + (x - mean) ** 2, 0) / (n - 1);
      const bv = kind === "torch_default" ? b.reduce((s, x) => s + x * x, 0) / b.length : Math.max(...b.map(Math.abs));
      // Relative: variance / theoretical is compared to 1 by the harness rule (values ≪ 1: scaled below).
      return [v, mean, 1, bv];
    },
  } as AnnexCase;
}

// Variances are ≪ 1, so the harness's |a − b| ≤ tol·max(1, |b|) rule would be absolute: compare them scaled
// to 1 instead (SpinoML's variance / theoretical, against 1).
function scaled(kind: Init, fanIn: number, fanOut: number, seed: bigint): AnnexCase {
  const c = icase(kind, fanIn, fanOut, seed);
  const theory: Record<Init, number> = { he_normal: 2 / fanIn, he_uniform: 2 / fanIn, glorot_normal: 2 / (fanIn + fanOut), glorot_uniform: 2 / (fanIn + fanOut), lecun_normal: 1 / fanIn, lecun_uniform: 1 / fanIn, torch_default: 1 / (3 * fanIn) };
  const t = theory[kind];
  const sd = Math.sqrt(t);
  const n = fanIn * fanOut;
  return {
    ...c,
    get input() { return { ...(c.input as object), scale: [t, sd / Math.sqrt(n)] }; },
    spino: async (ex) => {
      const [v, mean, ok, bv] = (await c.spino(ex)) as number[];
      // The fanOut biases have their own, wider margin (5·√(0.8 / fanOut)): rescaled to the case's tolerance.
      const biasRel = kind === "torch_default" ? 1 + (bv! / (1 / (3 * fanIn)) - 1) * (c.tol! / (5 * Math.sqrt(0.8 / fanOut))) : bv!;
      return [v! / t, (mean! / (sd / Math.sqrt(n))) * c.tol! / 5, ok!, biasRel];
    },
  } as AnnexCase;
}

const items = Object.fromEntries(
  (Object.keys(MLP_INIT).filter((k) => k !== "default") as Init[]).map((kind) => [
    kind,
    {
      cases: () => SHAPES.map(([fi, fo], i) => scaled(kind, fi, fo, BigInt(1000 + i))),
      edge: () => [scaled(kind, 1, 20000, 7n), scaled(kind, 20000, 2, 8n)],
    },
  ]),
);

annexSuite({ url: import.meta.url, component: "mlp-init", script: "annex/init.py", items });
