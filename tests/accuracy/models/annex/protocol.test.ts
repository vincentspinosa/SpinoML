/** The 12 evaluation protocols: the splits SpinoML's experiments make, against scikit-learn's splitters (deterministic ones) or by their properties (drawn ones) (Proving scientific accuracy §3.5.3). */
import { planExperimentSplits, type EvaluationProtocol, type ProtocolKind } from "../../../../src/evaluation/protocol";
import type { RoleMap } from "../../../../src/workspace/roles";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { corpusData, datasetOf, type Data } from "../../preprocessing/ops.shared";
import { classIds } from "../../predictions/metrics/supervised.shared";

const enc = (splits: Array<{ train: number[]; test: number[] }>) => splits.flatMap((s) => [...[...s.test].sort((a, b) => a - b), -1, ...[...s.train].sort((a, b) => a - b), -2]);
const TARGET = (c: string) => (c === "clusters" ? "cluster" : ["iris", "wine", "breast_cancer", "diabetes"].includes(c) ? "target" : "y");

function pcase(name: string, kind: ProtocolKind, corpus: string, protocol: Omit<EvaluationProtocol, "kind">, opts: { groups?: number; algorithm?: string; drawn?: boolean } = {}): AnnexCase {
  const base = corpusData(corpus);
  const n = base[TARGET(corpus)]!.length;
  const groups = opts.groups ? Array.from({ length: n }, (_, i) => `g${(Math.imul(i + 1, 2654435761) >>> 0) % opts.groups!}`) : undefined;
  const when = Array.from({ length: n }, (_, i) => i);
  const data: Data = { ...base, ...(groups ? { grp: groups } : {}), when };
  const y = classIds(corpus).y;
  let input: Record<string, unknown> = {};
  return {
    name, corpus,
    get input() { return input; },
    spino: async (ex) => {
      const ds = await datasetOf(corpus, data);
      const roles = { ...Object.fromEntries(Object.keys(data).map((k) => [k, "feature"])), [TARGET(corpus)]: "target", ...(groups ? { grp: "group" } : {}), when: "time" } as RoleMap;
      const full: EvaluationProtocol = { kind, ...protocol };
      if (kind === "predefined") full.splits = protocol.splits!.map((s) => ({ train: s.train.map((i) => ds.rowIds[+i]!), test: s.test.map((i) => ds.rowIds[+i]!) }));
      const sp = planExperimentSplits(ex, { dataset: ds, roles }, { algorithmId: opts.algorithm ?? "linear_regression", protocol: full, ...(opts.algorithm === "logistic_regression" ? { task: "classification" as const } : {}) });
      input = { n, protocol, y, groups, splits: protocol.splits, got: sp.map((s) => ({ train: s.train, test: s.test })), evalRows: [sp[0]?.test ?? []] };
      if (opts.drawn) {
        const k = protocol.nFolds ?? 5;
        const reps = kind === "repeated_kfold" ? protocol.nRepeats ?? 3 : protocol.nRepeats ?? 1;
        if (kind === "holdout" || kind === "train_val_test") {
          // planExperimentSplits returns validation and test rows together: training size, evaluated size, coverage.
          const rows = [...sp[0]!.train, ...sp[0]!.test].sort((a, b) => a - b);
          return [sp.length, sp[0]!.train.length, sp[0]!.test.length, rows.length === n && rows.every((v, i) => v === i) ? 1 : 0];
        }
        const out: number[] = [sp.length];
        for (let r = 0; r < reps; r++) {
          const ft = sp.slice(r * k, (r + 1) * k).map((s) => s.test);
          const flat = ft.flat().sort((a, b) => a - b);
          out.push(flat.length === n && flat.every((v, i) => v === i) ? 1 : 0);
          if (kind === "kfold" || kind === "repeated_kfold") out.push(...ft.map((t) => t.length).sort((a, b) => a - b));
        }
        out.push(sp.every((s) => { const t = new Set(s.test); const comp = Array.from({ length: n }, (_, i) => i).filter((i) => !t.has(i)); return JSON.stringify(comp) === JSON.stringify([...s.train].sort((a, b) => a - b)); }) ? 1 : 0);
        return out;
      }
      if (kind === "none") return [...[...sp[0]!.train].sort((a, b) => a - b), -2];
      return enc(sp);
    },
  };
}
const REG = ["reg_small", "reg_medium", "diabetes", "edge_collinear", "edge_categories"];
const CLF = ["bin_small", "bin_medium", "iris", "wine", "breast_cancer", "multi_small", "multi_medium"];
const ten = <T,>(xs: T[]) => Array.from({ length: 10 }, (_, i) => xs[i % xs.length]!);

annexSuite({
  url: import.meta.url,
  component: "protocol",
  script: "annex/protocols.py",
  tol: 0,
  items: {
    kfold: { cases: () => ten(REG).map((c, i) => (i < 5 ? pcase(`${c}: ${3 + i} folds, unshuffled`, "kfold", c, { nFolds: 3 + i, shuffle: false }) : pcase(`${c}: ${3 + i} folds, shuffled`, "kfold", c, { nFolds: 3 + i, shuffle: true, seed: i }, { drawn: true }))), edge: () => [pcase("as many folds as rows", "kfold", "reg_small", { nFolds: 30, shuffle: false })] },
    repeated_kfold: { cases: () => ten(REG).map((c, i) => pcase(`${c}: ${3 + (i % 4)} folds × ${2 + (i % 3)}`, "repeated_kfold", c, { nFolds: 3 + (i % 4), nRepeats: 2 + (i % 3), seed: i }, { drawn: true })), edge: () => [pcase("2 folds × 1", "repeated_kfold", "reg_small", { nFolds: 2, nRepeats: 1, seed: 0 }, { drawn: true })] },
    stratified_kfold: { cases: () => ten(CLF).map((c, i) => (i < 7 ? pcase(`${c}: ${3 + (i % 4)} folds, unshuffled`, "stratified_kfold", c, { nFolds: 3 + (i % 4), shuffle: false }, { algorithm: "logistic_regression" }) : pcase(`${c}: 5 folds, shuffled`, "stratified_kfold", c, { nFolds: 5, shuffle: true, seed: i }, { algorithm: "logistic_regression", drawn: true }))), edge: () => [pcase("2 folds", "stratified_kfold", "bin_small", { nFolds: 2, shuffle: false }, { algorithm: "logistic_regression" })] },
    group_kfold: { cases: () => ten(REG).map((c, i) => pcase(`${c}: ${3 + (i % 3)} folds, ${7 + i} groups`, "group_kfold", c, { nFolds: 3 + (i % 3), shuffle: false }, { groups: 7 + i })), edge: () => [pcase("as many groups as folds (unequal sizes)", "group_kfold", "reg_medium", { nFolds: 4, shuffle: false }, { groups: 4 })] },
    leave_one_out: { cases: () => ["reg_small", "bin_small", "multi_small", "edge_collinear", "edge_n_lt_p", "edge_categories", "edge_constant", "edge_ties", "edge_duplicates", "edge_single_class"].map((c) => pcase(c, "leave_one_out", c, {})), edge: () => [pcase("edge_categories_unseen (4 rows)", "leave_one_out", "edge_categories_unseen", {})] },
    leave_p_groups_out: { cases: () => ten(REG).map((c, i) => pcase(`${c}: p ${1 + (i % 2)}, ${4 + (i % 3)} groups`, "leave_p_groups_out", c, { p: 1 + (i % 2) }, { groups: 4 + (i % 3) })), edge: () => [pcase("p = groups − 1", "leave_p_groups_out", "reg_small", { p: 2 }, { groups: 3 })] },
    time_series_cv: { cases: () => ten(REG).map((c, i) => pcase(`${c}: ${2 + (i % 5) + (i >= 5 ? 3 : 0)} splits`, "time_series_cv", c, { nFolds: 2 + (i % 5) + (i >= 5 ? 3 : 0) })), edge: () => [pcase("as many splits as rows allow", "time_series_cv", "reg_small", { nFolds: 29 })] },
    temporal: { cases: () => ten(REG).map((c, i) => pcase(`${c}: test ${0.1 + 0.05 * i}`, "temporal", c, { test: 0.1 + 0.05 * i })), edge: () => [pcase("test 0.5", "temporal", "reg_small", { test: 0.5 })] },
    predefined: { cases: () => ten(REG).map((c, i) => { const n = corpusData(c)[TARGET(c)]!.length; const splits = [0, 1].map((f) => ({ train: Array.from({ length: n }, (_, r) => r).filter((r) => (r + f + i) % 3 !== 0).map(String), test: Array.from({ length: n }, (_, r) => r).filter((r) => (r + f + i) % 3 === 0).map(String) })); return pcase(`${c}: 2 explicit splits, pattern ${i}`, "predefined", c, { splits }); }), edge: () => [pcase("one row out", "predefined", "reg_small", { splits: [{ train: Array.from({ length: 29 }, (_, r) => String(r + 1)), test: ["0"] }] })] },
    none: { cases: () => ten([...REG, ...CLF]).map((c) => pcase(c, "none", c, {})), edge: () => [pcase("4 rows", "none", "edge_categories_unseen", {})] },
    holdout: { cases: () => ten([...REG, ...CLF]).map((c, i) => pcase(`${c}: test ${0.1 + 0.04 * i}`, "holdout", c, { test: 0.1 + 0.04 * i, seed: i }, { drawn: true })), edge: () => [pcase("test 0.5", "holdout", "reg_small", { test: 0.5, seed: 0 }, { drawn: true })] },
    train_val_test: { cases: () => ten([...REG, ...CLF]).map((c, i) => pcase(`${c}: ${0.1 + 0.02 * i} / ${0.15}`, "train_val_test", c, { validation: 0.1 + 0.02 * i, test: 0.15, seed: i }, { drawn: true })), edge: () => [pcase("0.15 / 0.15 on 30 rows", "train_val_test", "reg_small", { validation: 0.15, test: 0.15, seed: 0 }, { drawn: true })] },
  },
});
