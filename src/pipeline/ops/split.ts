/**
 * Split operations (Audit 01 SPLIT-*). A split defines the partitions used by
 * every following step: fitted steps then learn on "train" only.
 */
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import { splitByGroup, splitTemporal, splitTrainTest, splitTrainValTest } from "../../preprocessing/splits/partition";
import type { SplitResult } from "../../preprocessing/splits/types";
import { fitBinEdges, transformBin } from "../../engine/transforms-api";
import { seedOf, type ParamSpec, type ParamValues } from "../../core/params";
import type { OperationSpec, OpContext, Partitions } from "../spec";
import { newColumn, numericOf, py } from "./util";
import { createDataset } from "../../dataset/canonical";

const STRATIFY: ParamSpec[] = [
  { name: "stratify", type: "enum", default: "none", choices: ["none", "target", "column"], basic: true, doc: "Keep class proportions equal across partitions." },
  { name: "stratifyColumn", type: "column", default: null, nullable: true, dependsOn: { name: "stratify", values: ["column"] } },
  { name: "stratifyBins", type: "int", default: 5, min: 2, max: 50, dependsOn: { name: "stratify", values: ["target", "column"] }, doc: "A numeric column with more than 20 values is stratified on this many quantile bins." },
];
const SHUFFLE: ParamSpec[] = [
  { name: "shuffle", type: "bool", default: true },
  { name: "seed", type: "seed", default: "0" },
];

/**
 * Python reproducing SpinoML's partition sizes: largest remainder, exact, on the proportions read at 12
 * significant digits (floors,
 * then the leftover rows to the largest fractional parts, ties to the earlier partition). sklearn's
 * train_test_split rounds test_size·n up instead, so the exported code passes these exact counts.
 */
const SIZES_PY = [
  "from fractions import Fraction",
  "def _sizes(n, props):  # SpinoML: largest remainder, ties to the earlier partition",
  "    exact = [Fraction(format(p, \".12g\")) * n for p in props]",
  "    sizes = [int(x) for x in exact]",
  "    for i in sorted(range(len(props)), key=lambda i: -(exact[i] - sizes[i]))[: n - sum(sizes)]:",
  "        sizes[i] += 1",
  "    return sizes",
];

function findCol(ds: CanonicalDataset, ref: unknown): ColumnData {
  const c = ds.columns.find((x) => x.meta.id === ref || x.meta.name === ref);
  if (!c) throw new Error(`Column "${String(ref)}" not found.`);
  return c;
}

function roleColumn(ds: CanonicalDataset, ctx: OpContext, role: "target" | "group" | "time", explicit: unknown): ColumnData {
  if (explicit) return findCol(ds, explicit);
  const cols = ds.columns.filter((c) => ctx.roles[c.meta.id] === role);
  if (cols.length !== 1) throw new Error(`Choose the ${role} column (none or several have the "${role}" role).`);
  return cols[0]!;
}

/** Dataset + column name to stratify on (numeric with > 20 values → quantile bins). */
async function strataFor(ds: CanonicalDataset, p: ParamValues, ctx: OpContext): Promise<{ ds: CanonicalDataset; column: string | null; binned: boolean }> {
  if (p.stratify === "none") return { ds, column: null, binned: false };
  const col = p.stratify === "target" ? roleColumn(ds, ctx, "target", null) : findCol(ds, p.stratifyColumn);
  const numeric = col.meta.storedType === "Float" || col.meta.storedType === "Integer";
  const distinct = new Set(col.values.filter((_, i) => col.valid[i]).map(String)).size;
  if (!numeric || distinct <= 20) return { ds, column: col.meta.name, binned: false };
  const { values, valid } = numericOf(col);
  const edges = fitBinEdges(ctx.exports, values, valid, { nBins: p.stratifyBins as number, strategy: "quantile" });
  const b = transformBin(ctx.exports, values, valid, edges);
  const name = "\u0000strata";
  const tmp = await createDataset({
    id: ds.id,
    columns: [...ds.columns, newColumn("\u0000strata", name, "Categorical", b.values.map((v) => String(v)), b.valid)],
    rowCount: ds.rowIds.length,
    rowIds: ds.rowIds,
  });
  return { ds: tmp, column: name, binned: true };
}

function toPartitions(r: SplitResult, extra: Record<string, unknown> = {}): Partitions {
  return {
    kind: r.kind,
    names: r.partitions.map((p) => p.name),
    rowIds: r.rowIdsByPartition,
    fitPartition: "train",
    seed: r.seed.toString(),
    stratified: r.stratified,
    details: extra,
  };
}

function splitSpec(args: {
  id: string;
  label: string;
  doc: OperationSpec["doc"];
  params: ParamSpec[];
  run: (ds: CanonicalDataset, p: ParamValues, ctx: OpContext) => Promise<Partitions>;
  codegen: OperationSpec["codegen"];
}): OperationSpec {
  return {
    id: args.id,
    version: 1,
    family: "split",
    label: args.label,
    doc: args.doc,
    params: args.params,
    columns: null,
    kind: "split",
    split: (ds, _c, p, ctx) => args.run(ds, p, ctx),
    async apply(ds) {
      return { dataset: ds };
    },
    schemaEffect: (schema) => ({ schema }),
    ...(args.codegen ? { codegen: args.codegen } : {}),
  };
}

const trainTest = splitSpec({
  id: "split_train_test",
  label: "Split train / test",
  doc: {
    summary: "Random (optionally stratified) train / test partition, reproducible from the seed. Following fitted steps learn on train only.",
    reference: "sklearn.model_selection.train_test_split(test_size, shuffle, stratify, random_state)",
  },
  params: [{ name: "test", type: "number", default: 0.2, min: 0, max: 1, exclusiveMin: true, exclusiveMax: true, basic: true }, ...STRATIFY, ...SHUFFLE],
  run: async (ds, p, ctx) => {
    const strata = await strataFor(ds, p, ctx);
    const r = splitTrainTest(ctx.exports, strata.ds, {
      train: 1 - (p.test as number),
      test: p.test as number,
      seed: seedOf(p.seed),
      shuffle: p.shuffle as boolean,
      stratifyColumn: strata.column,
    });
    return toPartitions(r, { binnedStrata: strata.binned });
  },
  codegen: (_c, p) => [
    "from sklearn.model_selection import train_test_split",
    ...SIZES_PY,
    `_n_tr, _n_te = _sizes(len(df), [${1 - (p.test as number)}, ${p.test}])`,
    `_tr, _te = train_test_split(df.index, test_size=_n_te, shuffle=${p.shuffle ? "True" : "False"}, random_state=${p.seed}${p.stratify !== "none" ? `, stratify=df[${p.stratify === "target" ? "TARGET" : py(String(p.stratifyColumn))}]` : ""})`,
    "is_train = df.index.isin(_tr)",
    "# note: SpinoML's shuffle stream differs from numpy's: same proportions, different rows",
  ],
});

const trainValTest = splitSpec({
  id: "split_train_val_test",
  label: "Split train / validation / test",
  doc: { summary: "Three partitions (e.g. 60 / 20 / 20): fit on train, tune on validation, report on test." },
  params: [
    { name: "validation", type: "number", default: 0.2, min: 0, max: 1, exclusiveMin: true, exclusiveMax: true, basic: true },
    { name: "test", type: "number", default: 0.2, min: 0, max: 1, exclusiveMin: true, exclusiveMax: true, basic: true },
    ...STRATIFY,
    ...SHUFFLE,
  ],
  run: async (ds, p, ctx) => {
    const v = p.validation as number;
    const t = p.test as number;
    if (!(v + t < 1)) throw new Error("validation + test must be below 1.");
    const strata = await strataFor(ds, p, ctx);
    const r = splitTrainValTest(ctx.exports, strata.ds, {
      train: 1 - v - t,
      validation: v,
      test: t,
      seed: seedOf(p.seed),
      shuffle: p.shuffle as boolean,
      stratifyColumn: strata.column,
    });
    return toPartitions(r, { binnedStrata: strata.binned });
  },
  codegen: (_c, p) => [
    "from sklearn.model_selection import train_test_split",
    ...SIZES_PY,
    `_n_tr, _n_va, _n_te = _sizes(len(df), [${1 - (p.validation as number) - (p.test as number)}, ${p.validation}, ${p.test}])`,
    `_tr, _rest = train_test_split(df.index, test_size=_n_va + _n_te, shuffle=${p.shuffle ? "True" : "False"}, random_state=${p.seed})`,
    `_va, _te = train_test_split(_rest, test_size=_n_te, shuffle=${p.shuffle ? "True" : "False"}, random_state=${p.seed})`,
    "is_train = df.index.isin(_tr)",
  ],
});

const temporal = splitSpec({
  id: "split_temporal",
  label: "Temporal split",
  doc: { summary: "Earliest rows for training, latest for validation / test (never shuffled). Rows must be sorted by the time column.", reference: "time-ordered holdout" },
  params: [
    { name: "timeColumn", type: "column", default: null, nullable: true, doc: "Empty = the column with the time role." },
    { name: "validation", type: "number", default: 0, min: 0, max: 1 },
    { name: "test", type: "number", default: 0.2, min: 0, max: 1, exclusiveMin: true, exclusiveMax: true, basic: true },
  ],
  run: async (ds, p, ctx) => {
    const col = roleColumn(ds, ctx, "time", p.timeColumn);
    const v = p.validation as number;
    const t = p.test as number;
    if (!(v + t < 1)) throw new Error("validation + test must be below 1.");
    const r = splitTemporal(ds, col.meta.name, v > 0 ? { mode: "train_val_test", train: 1 - v - t, validation: v, test: t } : { mode: "train_test", train: 1 - t, test: t });
    return toPartitions(r, { timeColumn: col.meta.name });
  },
  codegen: (_c, p) => {
    const v = p.validation as number;
    const t = p.test as number;
    const props = v > 0 ? `[${1 - v - t}, ${v}, ${t}]` : `[${1 - t}, ${t}]`;
    return [...SIZES_PY, `_n = len(df); _cut = _sizes(_n, ${props})[0]  # df sorted by time`, "is_train = pd.Series(np.arange(_n) < _cut, index=df.index)"];
  },
});

const group = splitSpec({
  id: "split_group",
  label: "Group split",
  doc: {
    summary: "Whole groups (patients, sites, users…) go to train or test, never both — avoids leakage between related rows. The test share is in groups; the row ratio is reported.",
    reference: "sklearn.model_selection.GroupShuffleSplit",
  },
  params: [
    { name: "groupColumn", type: "column", default: null, nullable: true, doc: "Empty = the column with the group role." },
    { name: "test", type: "number", default: 0.2, min: 0, max: 1, exclusiveMin: true, exclusiveMax: true, basic: true },
    ...SHUFFLE,
  ],
  run: async (ds, p, ctx) => {
    const col = roleColumn(ds, ctx, "group", p.groupColumn);
    const r = splitByGroup(ctx.exports, ds, col.meta.name, { train: 1 - (p.test as number), test: p.test as number, seed: seedOf(p.seed), shuffle: p.shuffle as boolean });
    const n = ds.rowIds.length;
    return toPartitions(r, { groupColumn: col.meta.name, testRowShare: (r.rowIdsByPartition.test?.length ?? 0) / n });
  },
  codegen: (_c, p) => [
    "from sklearn.model_selection import GroupShuffleSplit",
    `_tr, _te = next(GroupShuffleSplit(n_splits=1, test_size=${p.test}, random_state=${p.seed}).split(df, groups=df[GROUP]))`,
    "is_train = pd.Series(False, index=df.index); is_train.iloc[_tr] = True",
  ],
});

export const splitOps: OperationSpec[] = [trainTest, trainValTest, temporal, group];
