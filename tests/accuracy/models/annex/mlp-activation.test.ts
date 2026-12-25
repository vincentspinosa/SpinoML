/** The 14 MLP activations, value and derivative, against torch.nn.functional + autograd (Proving scientific accuracy §3.4). */
import { MLP_ACT } from "../../../../src/engine/mlp-api";
import { annexSuite, grid, type AnnexCase } from "../../annex.shared";
import { alloc, readF64 } from "./mlp.shared";

const acase = (name: string, kind: number, x: number[], slope = 0.01, alpha = 1): AnnexCase => ({
  name,
  input: { what: "activation", kind, x, slope, alpha },
  spino: (ex) => {
    const v = alloc(ex, 8);
    const g = alloc(ex, 8);
    return x.flatMap((t) => {
      ex.mlpActivation(kind, t, slope, alpha, v, g);
      return [readF64(ex, v, 1)[0]!, readF64(ex, g, 1)[0]!];
    });
  },
});

const REGIONS: Array<[string, number[]]> = [
  ["[−6, −1]", grid(-6, -1, 41)], ["[−1, −0.01]", grid(-1, -0.01, 41)], ["[0.01, 1]", grid(0.01, 1, 41)], ["[1, 6]", grid(1, 6, 41)],
  ["[6, 19]", grid(6, 19, 27)], ["[21, 40]", grid(21, 40, 20)], ["[−40, −21]", grid(-40, -21, 20)], ["tiny |x|", [1e-300, -1e-300, 1e-12, -1e-12, 1e-6, -1e-6]],
  ["[−3.5, −2.5] and [2.5, 3.5] (hardswish knees)", [...grid(-3.5, -2.5, 21), ...grid(2.5, 3.5, 21)]], ["[−1.2, −0.8] and [0.8, 1.2] (hardtanh knees)", [...grid(-1.2, -0.8, 21), ...grid(0.8, 1.2, 21)]],
];
const PARAMS: Record<string, Array<[number, number]>> = { leaky_relu: [[0.01, 1], [0.2, 1], [0.3, 1]], elu: [[0.01, 1], [0.01, 0.5], [0.01, 2]] };

const items = Object.fromEntries(
  Object.entries(MLP_ACT).map(([name, kind]) => {
    const ps = PARAMS[name] ?? [[0.01, 1]];
    return [
      name,
      {
        cases: () => REGIONS.map(([r, x], i) => { const [s, a] = ps[i % ps.length]!; return acase(`${r}${name === "leaky_relu" ? `, slope ${s}` : name === "elu" ? `, α ${a}` : ""}`, kind, x, s, a); }),
        edge: () => [acase("0 and the knees exactly (±1, ±3, 20)", kind, [0, -0, 1, -1, 3, -3, 20, -20, 1e300, -1e300], ps[0]![0], ps[0]![1])],
        fuzz: { seed: 9300 + kind, count: 200, make: (r: () => number) => acase("", kind, [(r() - 0.5) * 30 * r()], ps[0]![0], ps[0]![1]) },
      },
    ];
  }),
);

annexSuite({ url: import.meta.url, component: "mlp-activation", script: "annex/mlp_torch.py", items });
