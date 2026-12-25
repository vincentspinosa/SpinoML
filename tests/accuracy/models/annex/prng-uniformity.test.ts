/** Uniformity of the xoshiro256** stream (Proving scientific accuracy §3.3): χ² on 1 000 bins, KS, lag-1 and lag-2 serial correlation, runs up and down, and the frequency of each of the 64 bits — each at p ≥ 1e-4 (66 tests: family-wise false alarm rate under 1 %). */
import { annexSuite, type AnnexCase } from "../../annex.shared";

const N = 100_000;
function uni(seed: bigint, jumps = 0): AnnexCase {
  let u: number[] = [];
  let bits: number[] = [];
  return {
    name: `seed ${seed}${jumps ? `, after ${jumps} jump(s)` : ""}: ${N} doubles, ${N} 64-bit words`, tol: 0,
    get input() { return { u, bits, nBits: N }; },
    spino: (ex) => {
      ex.prngSeed(BigInt.asIntN(64, seed));
      for (let j = 0; j < jumps; j++) ex.prngJump();
      u = Array.from({ length: N }, () => ex.prngNextF64());
      bits = new Array<number>(64).fill(0);
      for (let i = 0; i < N; i++) { const w = BigInt.asUintN(64, BigInt(ex.prngNextU64())); for (let b = 0; b < 64; b++) if ((w >> BigInt(b)) & 1n) bits[b]!++; }
      return [1, 1, 1, 1, 1, 1];
    },
  } as AnnexCase;
}

annexSuite({
  url: import.meta.url,
  component: "prng",
  script: "annex/stochastic.py",
  timeout: 900_000,
  items: {
    uniformity: {
      cases: () => [0n, 1n, 42n, 2026n, 123456789n, 0x9e3779b97f4a7c15n, 2n ** 63n, 7n, 99n, 31337n].map((s) => uni(s)),
      edge: () => [uni(0n, 3)],
    },
  },
});
