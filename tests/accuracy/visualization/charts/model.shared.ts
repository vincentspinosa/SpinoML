/** Runs (experiments and Train sessions) for the model chart suites. */
import { computeChartAsync } from "../../../../src/charts/registry";
import { evalView } from "../../../../src/charts/specs/model";
import type { CanonicalDataset } from "../../../../src/dataset/types";
import type { EngineExports } from "../../../../src/engine/types";
import { planExperimentSplits, runExperiment, type ExperimentResult } from "../../../../src/evaluation/protocol";
import "../../../../src/models/register-implemented";
import type { AnnexCase } from "../../annex.shared";
import { dataset, keys, nn, values, type Src } from "./charts.shared";

export interface Setup { src: Src; algo: string; target?: string; features?: string[]; protocol: Record<string, unknown>; params?: Record<string, unknown> }
export const setupName = (s: Setup) => `${s.algo}${s.params && Object.keys(s.params).length ? ` ${JSON.stringify(s.params)}` : ""} on ${s.src.corpus}${s.src.rows ? ` (${s.src.rows} rows)` : ""}${s.src.miss ? ` (every ${s.src.miss}th cell missing)` : ""}, ${s.protocol.kind}${s.protocol.nFolds ? ` ${s.protocol.nFolds}` : ""}`;

export interface RunCtx { run: ExperimentResult; ds: CanonicalDataset; input: { dataset: CanonicalDataset; roles: Record<string, string> }; config: Record<string, unknown> }
const runs = new Map<string, Promise<RunCtx>>();
export function getRun(ex: EngineExports, s: Setup): Promise<RunCtx> {
  const key = JSON.stringify(s);
  if (!runs.has(key))
    runs.set(key, (async () => {
      const ds = await dataset(s.src);
      const roles = Object.fromEntries(ds.columns.map((c) => [c.meta.id, c.meta.name === s.target ? "target" : !s.features || s.features.includes(c.meta.name) ? "feature" : "exclude"]));
      const input = { dataset: ds, roles };
      const config = { algorithmId: s.algo, params: s.params ?? {}, protocol: s.protocol };
      const run = await runExperiment(ex, input as never, config as never);
      return { run, ds, input, config };
    })());
  return runs.get(key)!;
}

/** What the reference may need: the evaluation rows, the training matrix in the run's feature order, the splits. */
export function refInput(ex: EngineExports, c: RunCtx, s: Setup, evalSet = "auto"): Record<string, unknown> {
  const { run, ds } = c;
  const at = new Map(ds.rowIds.map((id, i) => [id, i]));
  const col = (n: string) => ds.columns.find((x) => x.meta.name === n)!;
  const X = ds.rowIds.map((_, i) => run.featureNames.map((f) => nn(values(col(f))[i] as number)));
  const labels = run.labels;
  // Classification: the target as SpinoML's labels (String of the value: "true" / "false" for Boolean columns).
  const tcol = s.target ? (labels ? keys(col(s.target)) : values(col(s.target))) : null;
  const y = tcol ? tcol.map((v) => (labels ? labels.indexOf(String(v)) : v)) : null;
  let E: Record<string, unknown> | null = null;
  try {
    const e = evalView(run, evalSet);
    E = { ...e, rows: e.rowIds.map((id) => at.get(id)!) };
  } catch { E = null; }
  const splits = s.protocol.kind === "none" ? [] : planExperimentSplits(ex, c.input as never, c.config as never).map((p) => ({ train: p.train, test: p.test }));
  return { E, labels, target: tcol, X, y, features: run.featureNames, algo: s.algo, params: s.params ?? {}, task: run.task, splits };
}

/** Index of the chart's class option among the run's labels (0 when not given). */
const classIndex = (c: RunCtx, o?: Record<string, unknown>) => (o?.class ? Math.max(0, (c.run.labels ?? []).indexOf(String(o.class))) : 0);

export function modelCase<D>(kind: string, name: string, s: Setup, req: { columns?: string[]; options?: Record<string, unknown> }, pick: (d: D, c: RunCtx) => number[], extra: (d: D, c: RunCtx, ex: EngineExports) => Record<string, unknown> | Promise<Record<string, unknown>> = () => ({}), tol?: number, ctxExtra: (c: RunCtx) => Record<string, unknown> = () => ({})): AnnexCase {
  let inp: Record<string, unknown> = {};
  return {
    name: `${name ? `${name}: ` : ""}${setupName(s)}`, corpus: s.src.corpus, ...(tol !== undefined ? { tol } : {}),
    get input() { return inp; },
    spino: async (ex: EngineExports) => {
      const c = await getRun(ex, s);
      const d = (await computeChartAsync(kind, { exports: ex, run: c.run, dataset: c.ds, experiment: { input: c.input as never, config: c.config as never }, ...ctxExtra(c) }, { columns: req.columns ?? [], options: req.options ?? {} })).data as D;
      inp = { ...refInput(ex, c, s, (req.options?.evalSet as string) ?? "auto"), req: { columns: req.columns ?? [] }, options: req.options ?? {}, extra: { classIndex: classIndex(c, req.options), ...(await extra(d, c, ex)) } };
      return pick(d, c).map(nn);
    },
  } as AnnexCase;
}
