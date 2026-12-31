/**
 * The interpreter behind the 54 generated operation functions: each
 * builds a one-step script and runs it as any script runs (Data.run), so there is one interpreter.
 * - A fitted operation called on a whole dataset learns from all its rows (`fitOn: "all"`), as
 *   an exploration: the result's `explorationFit` is true. For a learning step fitted on
 *   the training rows only, use a script with a split, or `Model.train({ script })`.
 * - A combining operation (join, concat_rows…) takes the other dataset(s) as the parameter it
 *   declares (`other`, `others`…): they become the script's inputs B, C…
 * - A split operation returns the parts ({ train, validation?, test? }).
 */
import { getOperation } from "../../../src/pipeline/registry";
import { extraSlot, LETTERS } from "../../../src/pipeline/multi";
import { Dataset, requireImported } from "../data/dataset";
import { buildStep, Data, DataScript, type SplitDatasets } from "../data/script";
import { OptionError } from "../internal/errors";
import { OPERATION_FUNCTIONS } from "../internal/names.generated";

/** The dataset an operation reads and returns. */
export type OperationData = Dataset;
export type { SplitDatasets };
export type { ColumnSelectorInput } from "../data/selector";

export async function runOperation(opId: string, data: OperationData, options: Record<string, unknown>): Promise<OperationData | SplitDatasets> {
  const fn = OPERATION_FUNCTIONS[opId] ?? opId;
  if (!(data instanceof Dataset)) throw new OptionError(`${fn}(): the first argument is a Dataset.`, { opId: opId });
  const s = requireImported(data, `${fn}()`);
  if (!options || typeof options !== "object" || Array.isArray(options)) throw new OptionError(`${fn}(): options must be an object.`, { opId: opId });
  const op = getOperation(opId);
  const { fitOn, ...rest } = options;
  if (fitOn !== undefined && (op.kind !== "fitted" || fitOn !== "all")) {
    throw new OptionError(op.kind === "fitted" ? `${fn}(): called on a whole dataset, the operation learns from all its rows (fitOn: "all"). To learn on the training rows only, use a DataScript with a split.` : `${fn}(): "fitOn" applies to operations that learn from the data.`, { opId: opId, option: "fitOn" });
  }
  // A combining operation's other dataset(s) become the inputs B, C…
  const slot = extraSlot(opId);
  const others: Dataset[] = [];
  if (slot) {
    const key = slot.param;
    const v = rest[key];
    delete rest[key];
    const list = slot.many ? v : v === undefined ? [] : [v];
    if (!Array.isArray(list) || !list.length || list.some((x) => !(x instanceof Dataset))) throw new OptionError(`${fn}(): "${key}" is ${slot.many ? "a list of Datasets" : "a Dataset"} (the data to combine with).`, { opId: opId, option: key });
    if (list.length >= LETTERS.length) throw new OptionError(`${fn}(): at most ${LETTERS.length - 1} other datasets.`, { opId: opId });
    others.push(...(list as Dataset[]));
  }
  const script = new DataScript(fn);
  const state = DataScript.stateOf(script);
  const step = buildStep(opId, { ...rest, ...(op.kind === "fitted" ? { fitOn: "all" } : {}), ...(others.length ? { inputs: LETTERS.slice(0, others.length + 1) } : {}) }, s.ds.columns.map((c) => c.meta.name), state.names, `${fn}()`);
  state.pipeline.steps.push(step);
  const out = await Data.run(script, others.length ? [data, ...others] : data, null).catch((err: unknown) => {
    // One operation was called, not a script: the message is about it.
    if (err instanceof Error) err.message = err.message.replace(/^Data\.run: /, "").replace(/(^|\. )[Ss]tep \d+ \([^)]*\): /, "$1").replace(/^/, `${fn}(): `);
    throw err;
  });
  return out as OperationData | SplitDatasets;
}
