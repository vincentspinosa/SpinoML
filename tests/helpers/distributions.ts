/** The distribution functions of the engine: the p-values and the intervals of SpinoML come from them. */
import type { EngineExports } from "../../src/engine/types";

export const tCdf = (ex: EngineExports, t: number, df: number) => ex.statTCdf(t, df);
export const tSf = (ex: EngineExports, t: number, df: number) => ex.statTSf(t, df);
export const tPpf = (ex: EngineExports, p: number, df: number) => ex.statTPpf(p, df);
export const fSf = (ex: EngineExports, f: number, d1: number, d2: number) => ex.statFSf(f, d1, d2);
export const chi2Cdf = (ex: EngineExports, x: number, k: number) => ex.statChi2Cdf(x, k);
export const chi2Sf = (ex: EngineExports, x: number, k: number) => ex.statChi2Sf(x, k);
export const betaInc = (ex: EngineExports, a: number, b: number, x: number) => ex.statBetaInc(a, b, x);
export const gammaP = (ex: EngineExports, a: number, x: number) => ex.statGammaP(a, x);
export const gammaQ = (ex: EngineExports, a: number, x: number) => ex.statGammaQ(a, x);
export const normCdf = (ex: EngineExports, z: number) => ex.statNormCdf(z);
export const normSf = (ex: EngineExports, z: number) => ex.statNormSf(z);
