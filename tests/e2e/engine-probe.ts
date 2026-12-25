/**
 * A fixed workload run on the SpinoML engine (Proving scientific accuracy §3.8.3): special functions,
 * distributions, the generator, densities, correlations, sorting, k-means and k-distances on generated inputs.
 * Self-contained (no imports, no closures): Playwright sends its source into the page as is. It returns every
 * result as the hex of its float64 bits, so two runs can be compared bit for bit (NaN payloads excepted).
 */
export async function engineProbe(base64: string): Promise<string[]> {
  const bin = atob(base64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const { instance } = await WebAssembly.instantiate(bytes, { env: { abort: () => { throw new Error("abort"); } } });
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const ex = instance.exports as any;
  const dv = new DataView(new ArrayBuffer(8));
  const out: string[] = [];
  const hex = (v: number) => { if (Number.isNaN(v)) return "NaN"; dv.setFloat64(0, v); return dv.getBigUint64(0).toString(16).padStart(16, "0"); };
  const put = (v: number[]) => { const p = ex.allocBytes(Math.max(1, v.length) * 8) >>> 0; new Float64Array(ex.memory.buffer, p, v.length).set(v); return p; };
  const read = (p: number, n: number) => Array.from(new Float64Array(ex.memory.buffer, p, n));
  const readI = (p: number, n: number) => Array.from(new Int32Array(ex.memory.buffer, p, n));
  let s = 12345;
  const r = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return (s + 0.5) / 4294967296; };
  // Inputs from +, −, × only: JavaScript's Math.log / Math.cos may differ by an ulp between JS engines.
  const gauss = () => r() + r() + r() + r() - 2;

  for (const x of [-30, -5.5, -1e-8, 0, 0.3, 1, 2.5, 7, 40, 1e-300]) out.push(hex(ex.specialErf(x)), hex(ex.statNormCdf(x)));
  for (const x of [0.001, 0.5, 1, 1.5, 7.25, 30, 171.5, 1e5]) out.push(hex(ex.specialLogGamma(x)), hex(ex.statGammaP(2.5, x)));
  for (const p of [1e-300, 1e-10, 0.025, 0.3, 0.5, 0.975, 1 - 1e-12]) out.push(hex(ex.specialInvNorm(p)));
  for (const [t, df] of [[0.5, 1], [2.1, 3], [-4, 10], [1.96, 1e6], [30, 2.5]]) out.push(hex(ex.statTCdf(t, df)), hex(ex.statTSf(t, df)));
  for (const [a, b, x] of [[0.5, 0.5, 0.3], [20, 0.5, 0.99], [2, 3, 0.4], [100, 200, 0.33]]) out.push(hex(ex.statBetaInc(a, b, x)));
  for (const [x, k] of [[0.1, 1], [3.84, 1], [20, 7], [250, 200]]) out.push(hex(ex.statChi2Cdf(x, k)));
  const act = ex.allocBytes(16) >>> 0;
  for (let kind = 0; kind <= 13; kind++) for (const x of [-3, -0.2, 0, 0.7, 5]) { ex.mlpActivation(kind, x, 0.01, 1, act, act + 8); out.push(...read(act, 2).map(hex)); }
  ex.prngSeed(BigInt("0x9e3779b97f4a7c15"));
  ex.prngSelectStream(0);
  for (let i = 0; i < 50; i++) out.push(hex(ex.prngNextF64()));

  const n = 300;
  const xs = Array.from({ length: n }, () => gauss() * 3 + 1);
  const ys = xs.map((x) => 0.7 * x + gauss());
  const px = put(xs);
  const py = put(ys);
  const o = ex.allocBytes(64) >>> 0;
  ex.statPearsonTest(px, py, n, o);
  out.push(...read(o, 2).map(hex));
  const scratch = ex.allocBytes(1 << 20) >>> 0;
  ex.densityBandwidth(px, n, 0, scratch, o);
  ex.densityBandwidth(px, n, 1, scratch, o + 8);
  const h = read(o, 2);
  out.push(...h.map(hex));
  const grid = Array.from({ length: 64 }, (_, i) => -10 + i * 0.25);
  const kd = ex.allocBytes(64 * 8) >>> 0;
  ex.densityGaussianKde(px, n, put(grid), 64, h[0], kd);
  out.push(...read(kd, 64).map(hex));
  const idx = ex.allocBytes(n * 4) >>> 0;
  ex.argsort(px, n, idx);
  out.push(...readI(idx, n).map((v) => v.toString(16)));
  const X = xs.flatMap((x, i) => [x, ys[i]!]);
  const pX = put(X);
  const kdist = ex.allocBytes(n * 8) >>> 0;
  ex.chartKDistance(pX, n, 2, 4, scratch, kdist);
  out.push(...read(kdist, n).map(hex));
  ex.prngSeed(BigInt(7));
  const k = 4;
  const centers = ex.allocBytes(k * 2 * 8) >>> 0, labels = ex.allocBytes(n * 4) >>> 0, inertia = ex.allocBytes(8) >>> 0, iters = ex.allocBytes(8) >>> 0;
  const rc = ex.kmeansFit(pX, n, 2, k, 0, 3, 300, 1e-6, 0, scratch, centers, labels, inertia, iters);
  out.push(String(rc), ...read(centers, k * 2).map(hex), ...readI(labels, n).map(String), hex(read(inertia, 1)[0]!));
  return out;
}
