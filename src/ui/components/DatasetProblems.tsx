/**
 * Dataset problems under a dataset select (Plan MVP Improvement §0 "Dataset problem messages",
 * M4.5). Shown right below the select that chose the dataset, one dataset per select, so changing
 * the dataset cannot hide its problems. A problem shows only when it will affect an action of the
 * current page; the message holds the dataset's name, the problem (in red) and a link to the page
 * or view that solves it — nothing else about the dataset.
 *
 * Per page:
 * - Create & Train: above the size warnings; the target has missing values or a single
 *   value; the training issues of the chosen features (missing values, text features, unscaled
 *   features for scale-sensitive models, class imbalance).
 * - Predictions: above the size warnings; the columns a model needs are missing.
 * - Every page that uses data: a dataset that needs fixing (Fix Dataset, next step of M4).
 */
import type { CanonicalDataset } from "../../dataset/types";
import type { DatasetEntry } from "../../workspace/workspace";
import type { EngineExports } from "../../engine/types";
import { memoryNoteCore, sizeProblemCore, targetProblems, trainProblemsCore, type DatasetProblem } from "../../app-core/preflight";
import { sizeWarnings } from "../store/display";
import { hrefOf, type RouteName } from "../router";
import { t } from "../../i18n/translate";

export type { DatasetProblem };

const FIX_LABEL: Partial<Record<RouteName, string>> = { prepare: "dp.fix.prepare", import: "dp.fix.import", fix: "dp.fix.fix" };

/** A dataset the importer could not type (every data page): usable only once fixed. */
export function needsFixingProblem(entry: Pick<DatasetEntry, "needsFixing"> | null | undefined): DatasetProblem | null {
  return entry?.needsFixing ? { id: "needs-fixing", text: t("dp.needsFixing"), fix: "fix" } : null;
}

/** The page's problems, or only "Needs fixing" when the dataset needs fixing (the rest would be noise). */
export function problemsFor(entry: Pick<DatasetEntry, "needsFixing"> | null | undefined, rest: () => DatasetProblem[]): DatasetProblem[] {
  const nf = needsFixingProblem(entry);
  return nf ? [nf] : rest();
}

/** Above the size warnings: the computation may be slow or run out of memory. */
export function sizeProblem(ds: CanonicalDataset): DatasetProblem | null {
  return sizeProblemCore(ds, sizeWarnings.value);
}

export { targetProblems };

/** Create & Train: everything that will get in the way of training on this dataset. */
export function trainProblems(ds: CanonicalDataset, ex: EngineExports | null, ctx: { features: string[] | null; target: string | null; scaleSensitive: boolean }): DatasetProblem[] {
  return trainProblemsCore(ds, ex, ctx, sizeWarnings.value);
}

/** Predictions: the size, and what each model needs that this dataset lacks. */
export function predictProblems(ds: CanonicalDataset, perModel: Array<{ label: string; errors: string[] }>): DatasetProblem[] {
  const out: DatasetProblem[] = [];
  const size = sizeProblem(ds);
  if (size) out.push(size);
  for (const m of perModel) if (m.errors.length) out.push({ id: `model-${m.label}`, text: t("dp.model", { model: m.label, errors: m.errors.join(" ") }), fix: "prepare" });
  return out;
}

export function DatasetProblems({ name, problems, testId = "dataset-problems" }: { name: string; problems: readonly DatasetProblem[]; testId?: string }) {
  if (!problems.length) return null;
  return (
    <ul class="dataset-problems" data-testid={testId}>
      {problems.map((p) => (
        <li key={p.id} data-testid={`${testId}-${p.id}`}>
          <strong>{name}</strong>: <span class="dataset-problem-text">{p.text}</span>
          {p.fix ? (
            <>
              {" "}
              <a href={hrefOf(p.fix)}>{t(FIX_LABEL[p.fix] ?? "dp.fix.prepare")}</a>
            </>
          ) : null}
        </li>
      ))}
    </ul>
  );
}

/** Memory estimate of a dataset against the size warnings (F-32): text and whether to warn (Train's size line). */
export function memoryNote(ds: CanonicalDataset): { mib: string; size: string; warn: string | null } {
  return memoryNoteCore(ds, sizeWarnings.value);
}
