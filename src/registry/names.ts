/**
 * Names of session elements (Plan MVP Improvement §2.1). Every element may get a name from the
 * user; otherwise it has a default name chosen when it is saved. Names are unique within a type:
 * a number is appended while a name is taken ("sales.csv", "sales.csv 2", "sales.csv 3"…).
 */
import type { ElementType } from "./formats";

/** `base` if free, else `base 2`, `base 3`… (the first free one). */
export function uniqueName(base: string, taken: Iterable<string>): string {
  const set = taken instanceof Set ? (taken as Set<string>) : new Set(taken);
  if (!set.has(base)) return base;
  for (let n = 2; ; n++) if (!set.has(`${base} ${n}`)) return `${base} ${n}`;
}

/** `prefix N`, N one more than the largest number already used with this prefix (1 for the first). */
export function nextNumbered(prefix: string, taken: Iterable<string>): string {
  const re = new RegExp(`^${prefix.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")} (\\d+)$`);
  let max = 0;
  for (const name of taken) {
    const m = re.exec(name);
    if (m) max = Math.max(max, Number(m[1]));
  }
  return `${prefix} ${max + 1}`;
}

export type DatasetPart = "full" | "training" | "testing" | "validation";

/** What a default name is made from (only the fields of the element's type are read). */
export interface NameContext {
  /** Imported dataset: the file name. */
  fileName?: string;
  /** Dataset made by a script: its source dataset and which part. */
  source?: string;
  part?: DatasetPart;
  /** Fix script, training, plot: the dataset it works on. */
  dataset?: string;
  /** Model: the algorithm's label. */
  algorithm?: string;
  /** Training: the model's name. */
  model?: string;
  /** Plot: the plot type's label. */
  plotType?: string;
}

/** The default name of a new element of `type`, unique among `taken` (the names of that type). */
export function defaultName(type: ElementType, ctx: NameContext, taken: Iterable<string>): string {
  const list = [...taken];
  const ds = ctx.dataset ?? "dataset";
  switch (type) {
    case "dataset":
      return uniqueName(ctx.part ? `${ctx.source ?? ds} — ${ctx.part}` : (ctx.fileName ?? ds), list);
    case "script":
      return nextNumbered("Script", list);
    case "scriptRun":
      return nextNumbered("Script run", list);
    case "fixScript":
      return nextNumbered(`Fix — ${ds}`, list);
    case "model":
      return nextNumbered(ctx.algorithm ?? "Model", list);
    case "trainingConfig":
      return nextNumbered("Training config", list);
    case "training":
    case "trainingRun":
      return uniqueName(`${ctx.model ?? ctx.algorithm ?? "Model"} on ${ds}`, list);
    case "predictionConfig":
      return nextNumbered("Prediction config", list);
    case "prediction":
      return nextNumbered("Predictions", list);
    case "predictionOutputs":
      return nextNumbered("Prediction outputs", list);
    case "performanceReport":
      return nextNumbered("Performance report", list);
    case "plot":
    case "visualization":
      return uniqueName(`${ctx.plotType ?? "Plot"} — ${ds}`, list);
  }
}
