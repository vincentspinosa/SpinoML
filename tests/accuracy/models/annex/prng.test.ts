/** The generator: SplitMix64 seeding, the xoshiro256** stream (integers, doubles, bounded draws) and the 2^128 jump, against a transcription of Blackman & Vigna's reference C code (Proving scientific accuracy §3.3.3). Integers compare exactly. */
import { annexSuite, type AnnexCase } from "../../annex.shared";

const M = (1n << 64n) - 1n;
const big = (v: number | bigint) => BigInt.asUintN(64, BigInt(v));
const str = (v: number | bigint) => big(v).toString();
const state = (ex: Parameters<AnnexCase["spino"]>[0]) => [ex.prngState0(), ex.prngState1(), ex.prngState2(), ex.prngState3()].map(str);
const setState = (ex: Parameters<AnnexCase["spino"]>[0], s: bigint[]) => ex.prngSetState(BigInt.asIntN(64, s[0]!), BigInt.asIntN(64, s[1]!), BigInt.asIntN(64, s[2]!), BigInt.asIntN(64, s[3]!));

const SEEDS = [0n, 1n, 42n, 1234567n, 0x9e3779b97f4a7c15n, M, 2n ** 63n, 123456789123456789n, 7n, 2026n];
const seedCase = (seed: bigint): AnnexCase => ({
  name: `seed ${seed}`,
  // The state SplitMix64 expands the seed into (SpinoML exposes SplitMix64 only through it).
  input: { seed: seed.toString(), n: 0 },
  spino: (ex) => { ex.prngSeed(BigInt.asIntN(64, seed)); return state(ex); },
});
const streamCase = (name: string, s: bigint[], n: number, bounds: number[]): AnnexCase => ({
  name,
  input: { state: s.map(String), n, bounds: bounds.map(String) },
  spino: (ex) => {
    setState(ex, s);
    const u = Array.from({ length: n }, () => str(ex.prngNextU64()));
    const f = Array.from({ length: n }, () => String(ex.prngNextF64()));
    const b = bounds.map((k) => str(ex.prngNextBounded(BigInt(k))));
    return [...u, ...f.map((x) => (x.includes(".") || x.includes("e") ? x : `${x}.0`)), ...b];
  },
});
const jumpCase = (name: string, s: bigint[], jumps: number): AnnexCase => ({
  name,
  input: { state: s.map(String), jumps },
  spino: (ex) => { setState(ex, s); const out: string[] = []; for (let j = 0; j < jumps; j++) { ex.prngJump(); out.push(...state(ex)); } return [...out, ...Array.from({ length: 4 }, () => str(ex.prngNextU64()))]; },
});
const st = (k: number) => [BigInt(k) * 0x123456789abcdefn & M, (BigInt(k) + 7n) * 0xfedcba987654321n & M, 0xdeadbeefcafebaben ^ BigInt(k), (1n << BigInt(k % 64)) | 1n];
const BOUNDS = [1, 2, 3, 7, 10, 1000, 2 ** 31 - 1, 2 ** 40 + 3, 6, 97];

annexSuite({
  url: import.meta.url,
  component: "prng",
  script: "annex/prng.py",
  tol: 0,
  items: {
    splitmix64: {
      cases: () => SEEDS.map(seedCase),
      edge: () => [seedCase(M - 1n)],
      fuzz: { seed: 9800, count: 50, make: (r) => seedCase(BigInt(Math.floor(r() * 2 ** 32)) * BigInt(Math.floor(r() * 2 ** 32)) & M) },
    },
    xoshiro256: {
      cases: () => Array.from({ length: 10 }, (_, k) => streamCase(`state ${k + 1}: 200 draws`, st(k + 1), 200, BOUNDS)),
      edge: () => [streamCase("the all-ones state", [M, M, M, M], 50, BOUNDS), streamCase("a single bit set", [0n, 1n, 0n, 0n], 50, BOUNDS)],
      fuzz: { seed: 9801, count: 30, make: (r) => streamCase("", [0, 1, 2, 3].map(() => BigInt(Math.floor(r() * 2 ** 32)) * BigInt(Math.floor(r() * 2 ** 32)) & M), 20, [1 + Math.floor(r() * 1e6)]) },
    },
    jump: {
      cases: () => Array.from({ length: 10 }, (_, k) => jumpCase(`state ${k + 1}: ${1 + (k % 3)} jumps`, st(k + 11), 1 + (k % 3))),
      edge: () => [jumpCase("a single bit set", [1n, 0n, 0n, 0n], 2)],
      fuzz: { seed: 9802, count: 10, make: (r) => jumpCase("", [0, 1, 2, 3].map(() => BigInt(Math.floor(r() * 2 ** 32)) * BigInt(Math.floor(r() * 2 ** 32)) & M), 1) },
    },
  },
});
