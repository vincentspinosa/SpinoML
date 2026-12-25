/** The 7 learning-rate schedules against torch.optim.lr_scheduler (Proving scientific accuracy §3.4). */
import { MLP_SCHED } from "../../../../src/engine/mlp-api";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { alloc, f64, readF64 } from "./mlp.shared";

type Sch = "step" | "exponential" | "cosine" | "cosine_restarts" | "linear";
const closed = (name: string, kind: Sch, lr: number, step: number, gamma: number, n: number, tmult = 1): AnnexCase => ({
  name: `${name}: lr ${lr}, step ${step}, γ ${gamma}${kind === "cosine_restarts" ? `, T_mult ${tmult}` : ""}`,
  input: { what: "schedule", kind, lr, step, gamma, n, tmult },
  spino: (ex) => {
    try {
      ex.mlpSetScheduleOptions(0, 1 / 3, tmult, 0.3, 25, 1e4, 1, 0.85, 0.95);
      return Array.from({ length: n }, (_, e) => ex.mlpScheduleLrExt(lr, MLP_SCHED[kind], e, step, gamma));
    } finally {
      ex.mlpResetOptions();
    }
  },
});
const oc = (name: string, lr: number, n: number, pct: number, div: number, fdiv: number, bm: number, mm: number): AnnexCase => ({
  name,
  input: { what: "schedule", kind: "one_cycle", lr, n, pct, div, fdiv, bm, mm },
  spino: (ex) => {
    try {
      ex.mlpSetScheduleOptions(0, 1 / 3, 1, pct, div, fdiv, 1, bm, mm);
      const ol = alloc(ex, 8);
      const om = alloc(ex, 8);
      return Array.from({ length: n }, (_, s) => { ex.mlpOneCycle(s, n, lr, ol, om); return [readF64(ex, ol, 1)[0]!, readF64(ex, om, 1)[0]!]; }).flat();
    } finally {
      ex.mlpResetOptions();
    }
  },
});
const pl = (name: string, monitors: number[], lr: number, factor: number, patience: number): AnnexCase => ({
  name,
  input: { what: "schedule", kind: "plateau", lr, n: monitors.length, monitors, factor, patience },
  spino: (ex) => { const out = alloc(ex, monitors.length * 8); ex.mlpPlateauSequence(f64(ex, monitors), monitors.length, lr, factor, patience, out); return Array.from(readF64(ex, out, monitors.length)); },
});
const sweep = (kind: Sch, tm = 1) => [[0.1, 3, 0.5], [0.01, 5, 0.9], [1, 1, 0.1], [0.05, 10, 0.95], [0.3, 7, 0.3], [0.001, 2, 0.75], [0.2, 4, 0.01], [0.5, 6, 0.2], [0.02, 8, 0.6], [0.7, 12, 0.05]].map(([lr, st, g], i) => closed(`sweep ${i + 1}`, kind, lr!, st!, kind === "cosine" || kind === "cosine_restarts" ? g! * lr! * 0.1 : g!, 40, tm + (i % 3)));
const decay = (seed: number, n: number) => { let v = 1; let s = seed; return Array.from({ length: n }, (_, i) => { s = (s * 1103515245 + 12345) % 2 ** 31; v = i % 7 < 3 ? v * (0.9 + 0.05 * (s / 2 ** 31)) : v * (1 + 1e-5 * (s / 2 ** 31)); return v; }); };

annexSuite({
  url: import.meta.url,
  component: "mlp-schedule",
  script: "annex/mlp_torch.py",
  tol: 1e-13,
  items: {
    step: { cases: () => sweep("step"), edge: () => [closed("step 1 (every epoch)", "step", 0.1, 1, 0.5, 30)], fuzz: { seed: 9501, count: 30, make: (r) => closed("", "step", r(), 1 + Math.floor(r() * 9), r(), 25) } },
    exponential: { cases: () => sweep("exponential"), edge: () => [closed("γ 1 (constant)", "exponential", 0.1, 1, 1, 20)], fuzz: { seed: 9502, count: 30, make: (r) => closed("", "exponential", r(), 1, 0.5 + 0.5 * r(), 25) } },
    cosine: { cases: () => sweep("cosine"), edge: () => [closed("after T_max (held at eta_min)", "cosine", 0.1, 5, 0.001, 30), closed("eta_min 0", "cosine", 0.1, 8, 0, 12)], fuzz: { seed: 9503, count: 30, make: (r) => closed("", "cosine", r(), 2 + Math.floor(r() * 20), 0.001 * r(), 25) } },
    cosine_restarts: { cases: () => sweep("cosine_restarts"), edge: () => [closed("T_0 1, T_mult 1", "cosine_restarts", 0.1, 1, 0, 10, 1)], fuzz: { seed: 9504, count: 30, make: (r) => closed("", "cosine_restarts", r(), 1 + Math.floor(r() * 5), 0.001 * r(), 40, 1 + Math.floor(r() * 3)) } },
    linear: { cases: () => sweep("linear"), edge: () => [closed("end factor 1 (constant)", "linear", 0.1, 5, 1, 10)], fuzz: { seed: 9505, count: 30, make: (r) => closed("", "linear", r(), 1 + Math.floor(r() * 20), r(), 25) } },
    one_cycle: {
      cases: () => [[0.1, 37, 0.25, 20, 1e3, 0.8, 0.95], [0.05, 100, 0.3, 25, 1e4, 0.85, 0.95], [1, 50, 0.5, 10, 100, 0.5, 0.9], [0.01, 20, 0.1, 5, 10, 0.9, 0.99], [0.3, 77, 0.4, 25, 1e4, 0.85, 0.95], [0.2, 13, 0.2, 4, 50, 0.7, 0.9], [0.003, 200, 0.3, 25, 1e4, 0.85, 0.95], [0.5, 9, 0.35, 2, 20, 0.6, 0.95], [0.08, 64, 0.15, 30, 1e5, 0.8, 0.9], [0.4, 41, 0.45, 12, 300, 0.75, 0.97]].map(([lr, n, p, d, f, b, m], i) => oc(`cycle ${i + 1}: ${n} steps, pct ${p}`, lr!, n!, p!, d!, f!, b!, m!)),
      edge: () => [oc("3 steps", 0.1, 3, 0.3, 25, 1e4, 0.85, 0.95)],
      fuzz: { seed: 9506, count: 20, make: (r) => oc("", r(), 5 + Math.floor(r() * 60), 0.1 + 0.4 * r(), 2 + 30 * r(), 10 + 1e4 * r(), 0.5 + 0.3 * r(), 0.85 + 0.14 * r()) },
    },
    plateau: {
      cases: () => Array.from({ length: 10 }, (_, i) => pl(`decaying then stalling losses ${i + 1}, patience ${i % 4}`, decay(17 + i, 60), [0.1, 0.01, 1][i % 3]!, [0.1, 0.5, 0.2][i % 3]!, i % 4)),
      edge: () => [
        pl("improvements below the 1e-4 relative threshold", [1, 0.99995, 0.9999, 0.99989, 0.99988, 0.99987, 0.99986], 0.1, 0.5, 1),
        pl("rate already below 1e-8 change (eps)", [1, 1, 1, 1, 1, 1, 1, 1], 1e-8, 0.5, 0),
        pl("NaN losses count as no improvement", [1, NaN, NaN, NaN, 0.5], 0.1, 0.1, 1),
      ],
      fuzz: { seed: 9507, count: 20, make: (r) => pl("", Array.from({ length: 40 }, () => r() < 0.3 ? 1 : r()), r(), 0.1 + 0.8 * r(), Math.floor(r() * 4)) },
    },
  },
});
