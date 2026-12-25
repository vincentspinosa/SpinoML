/**
 * Step editor (UI plan U7.1): operation, ColumnSelector, ParamForm, "fit on", "Download dataset
 * after this action" (unchecked by default), live validation and the step's schema effect.
 * Generic: everything comes from the operation's registry spec.
 */
import { getOperation, hasOperation } from "../../../pipeline/registry";
import { opDocHref } from "../docs/reference";
import type { PipelineStep } from "../../../pipeline/spec";
import { ColumnSelector } from "../../components/ColumnSelector";
import { ParamForm } from "../../components/ParamForm";
import { schemaChange, stepContexts, updateStep, validation, addStep, script, runScript, runIndexOf, forkAt, runState, ORDER_OPS, orderConfirmed, confirmOrder, setOrderColumn } from "./state";
import { FormulaEditor } from "./FormulaEditor";
import { extraSlot } from "../../../pipeline/multi";
import type { CanonicalDataset } from "../../../dataset/types";
import { toast } from "../../store/notifications";
import { workspace } from "../../store/workspace";
import { scriptInput } from "./state";
import { useState } from "preact/hooks";
import { t } from "../../../i18n/translate";

export function StepEditor({ step, index }: { step: PipelineStep; index: number }) {
  const [view, setView] = useState<"basic" | "full">("basic");
  if (!hasOperation(step.opId)) return <p class="status-err">{t("sb.unknownOp", { id: step.opId })}</p>;
  const op = getOperation(step.opId);
  const ctx = stepContexts.value[index];
  const next = stepContexts.value[index + 1];
  const v = validation.value?.steps.find((s) => s.stepId === step.id);
  const input = scriptInput.value;
  const columns = ctx ? ctx.schema.columns.map((c) => ({ id: c.id, name: c.name })) : [];
  const datasets = [...workspace.value.datasets.values()].filter((e) => e.id !== input?.entry.id).map((e) => ({ id: e.id, name: e.name }));
  const change = ctx && next && step.enabled ? schemaChange(ctx.schema, next.schema) : null;
  const isFormula = op.id === "expression" || op.id === "filter_rows";
  // A combining step that names its datasets (several datasets in the script) takes them from its inputs.
  const slot = extraSlot(op.id);
  const fromInputs = slot && (step.inputs?.length ?? 0) > 1 ? slot.param : null;
  const otherParams = (isFormula ? op.params.filter((p) => p.name !== "formula" && p.name !== "name") : op.params).filter((p) => p.name !== fromInputs);
  return (
    <div class="step-editor" data-testid="sb-editor">
      <h3>
        {index + 1}. {op.label}
      </h3>
      <p class="hint">{op.doc.summary}</p>
      {op.doc.formula ? <p class="step-formula"><code>{op.doc.formula}</code></p> : null}
      {op.doc.reference ? <p class="hint">{t("sb.reference", { ref: op.doc.reference })}</p> : null}
      <p class="hint">
        <a href={opDocHref(step.opId)} data-testid={`sb-docs-${index}`}>
          {t("docs.more")}
        </a>
      </p>

      {op.columns && ctx ? (
        <fieldset class="step-section">
          <legend>{t("sb.columns")}</legend>
          <ColumnSelector
            schema={ctx.schema}
            roles={ctx.roles}
            value={step.columns}
            onChange={(sel) => updateStep(step.id, { columns: sel })}
            requirement={op.columns}
            onInsertCast={(colId, to) => {
              // One-click fix: a "Change type" step right before this one; this step stays open.
              addStep("cast", { columns: [colId], params: { to }, at: script.value.steps.findIndex((s) => s.id === step.id), select: false });
            }}
            testId={`sb-cols-${index}`}
          />
        </fieldset>
      ) : null}

      {isFormula ? <FormulaEditor step={step} index={index} columns={columns} previewData={previewData(index)} errors={v?.errors ?? []} /> : null}

      {ORDER_OPS.has(op.id) && input ? <OrderNotice index={index} datasetId={input.entry.id} /> : null}

      {op.id === "drop_column_by_index" ? <DeleteIdTarget index={index} column={Number(step.params.index ?? 1)} /> : null}

      {otherParams.length ? (
        <fieldset class="step-section">
          <legend>{t("sb.settings")}</legend>
          <ParamForm specs={otherParams} values={step.params} onChange={(p) => updateStep(step.id, { params: p })} docsHref={opDocHref(step.opId)} columns={columns} datasets={datasets} view={view} onViewChange={setView} testId={`sb-params-${index}`} />
        </fieldset>
      ) : null}

      {op.kind === "fitted" ? (
        <fieldset class="step-section" data-testid={`sb-fit-${index}`}>
          <legend>{t("sb.fitOn")}</legend>
          <label class="param-check">
            <input type="radio" name={`fit-${step.id}`} checked={step.fitOn === "train"} onChange={() => updateStep(step.id, { fitOn: "train" })} />
            {t("sb.fit.train")}
          </label>
          <label class="param-check">
            <input type="radio" name={`fit-${step.id}`} checked={step.fitOn === "all"} disabled={ctx?.afterSplit} onChange={() => updateStep(step.id, { fitOn: "all" })} />
            {t("sb.fit.all")}
          </label>
          <p class="hint">{ctx?.afterSplit ? t("sb.fit.afterSplit") : t("sb.fit.noSplit")}</p>
        </fieldset>
      ) : null}

      <div class="step-buttons">
        <button
          type="button"
          class="header-btn"
          disabled={!validation.value?.ok || runState.value?.status === "running"}
          data-testid={`sb-run-to-${index}`}
          onClick={() => void runScript({ untilStep: runIndexOf(index) }).catch((err) => toast((err as Error).message, "error"))}
        >
          {t("sb.runTo")}
        </button>
        <button type="button" class="header-btn" data-testid={`sb-fork-${index}`} onClick={() => forkAt(index)}>
          {t("sb.fork")}
        </button>
      </div>

      <label class="param-check step-download">
        <input type="checkbox" checked={step.downloadAfter} data-testid={`sb-download-${index}`} onChange={(e) => updateStep(step.id, { downloadAfter: (e.currentTarget as HTMLInputElement).checked })} />
        {t("sb.downloadAfter")}
      </label>

      {v?.errors.length && !isFormula ? (
        <ul class="step-errors" data-testid={`sb-errors-${index}`}>
          {v.errors.map((e) => (
            <li key={e} class="status-err">
              {e}
            </li>
          ))}
        </ul>
      ) : null}
      {v?.warnings.map((w) => (
        <p key={w} class="status-warn">
          {w}
        </p>
      ))}
      {change && !v?.errors.length ? <SchemaEffect change={change} resolved={v?.resolvedColumns ?? []} hasColumns={!!op.columns} index={index} /> : null}
    </div>
  );
}

function SchemaEffect({ change, resolved, hasColumns, index }: { change: ReturnType<typeof schemaChange>; resolved: string[]; hasColumns: boolean; index: number }) {
  const none = !change.added.length && !change.removed.length && !change.retyped.length;
  return (
    <div class="schema-effect" data-testid={`sb-effect-${index}`}>
      <strong>{t("sb.effect")}</strong>
      {hasColumns ? <p>{t("sb.effect.on", { n: resolved.length, cols: resolved.slice(0, 8).join(", ") + (resolved.length > 8 ? "…" : "") })}</p> : null}
      {none ? <p class="hint">{t("sb.effect.none")}</p> : null}
      {change.added.length ? <p>{t("sb.effect.added", { cols: change.added.join(", ") })}</p> : null}
      {change.removed.length ? <p>{t("sb.effect.removed", { cols: change.removed.join(", ") })}</p> : null}
      {change.retyped.length ? <p>{t("sb.effect.retyped", { cols: change.retyped.map((r) => `${r.name} (${r.from} → ${r.to})`).join(", ") })}</p> : null}
    </div>
  );
}

/**
 * Data the formula preview can use for step `index`: the script's input for the first step, else
 * the output of the previous step from the last run when it ran these same steps (otherwise the
 * preview waits for "Run up to here" on the previous step).
 */
function previewData(index: number): CanonicalDataset | null {
  const input = scriptInput.value;
  if (!input) return null;
  if (index === 0) return input.dataset;
  const r = runState.value;
  if (!r?.result || !r.ran || r.status !== "done") return null;
  const ids = script.value.steps.slice(0, index).map((s) => s.id);
  const ranIds = r.ran.steps.filter((s) => s.id !== "output_split").map((s) => s.id);
  if (!ids.every((id, k) => ranIds[k] === id)) return null;
  const at = runIndexOf(index) - 1;
  return r.result.stepOutputs[at] ?? null;
}

/** Order-dependent steps (audit 4.4.4): the order column is a role, confirmed the first time. */
function OrderNotice({ index, datasetId }: { index: number; datasetId: string }) {
  const ctx = stepContexts.value[index];
  if (!ctx) return null;
  const time = ctx.schema.columns.find((c) => ctx.roles[c.id] === "time");
  const confirmed = orderConfirmed.value.has(datasetId);
  return (
    <div class={`order-notice ${confirmed ? "" : "is-pending"}`} data-testid="prep-order-gate">
      <p>{time ? t("sb.order.with", { name: time.name }) : t("sb.order.none")}</p>
      {time ? (
        <button type="button" class="link-btn" data-testid={`sb-order-sort-${index}`} onClick={() => addStep("sort_rows", { columns: [time.id], at: script.value.steps.findIndex((s, k) => k === index), select: false })}>
          {t("sb.order.sortFirst", { name: time.name })}
        </button>
      ) : (
        <label>
          {t("sb.order.set")}{" "}
          <select value="" data-testid={`sb-order-col-${index}`} onChange={(e) => (e.currentTarget as HTMLSelectElement).value && setOrderColumn((e.currentTarget as HTMLSelectElement).value)}>
            <option value="">{t("auto.choose")}</option>
            {ctx.schema.columns.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>
        </label>
      )}
      {confirmed ? (
        <p class="status-ok">{t("sb.order.confirmed")}</p>
      ) : (
        <button type="button" class="header-btn" data-testid={`sb-order-confirm-${index}`} onClick={() => confirmOrder(datasetId)}>
          {t("sb.order.confirm")}
        </button>
      )}
    </div>
  );
}

/** "Delete ID column": the name the index points to (never a blind index) and the confirm button. */
function DeleteIdTarget({ index, column }: { index: number; column: number }) {
  const ctx = stepContexts.value[index];
  const cols = ctx?.schema.columns ?? [];
  const target = Number.isInteger(column) && column >= 1 && column <= cols.length ? cols[column - 1]! : null;
  const flagged = new Set((scriptInput.value?.dataset.columns ?? []).filter((c) => c.meta.identifierLike).map((c) => c.meta.id));
  return (
    <fieldset class="step-section" data-testid={`sb-delid-${index}`}>
      <legend>{t("sb.delid.title")}</legend>
      {target ? (
        <p data-testid={`sb-delid-name-${index}`}>
          {t("sb.delid.points", { index: column, name: target.name })} {flagged.has(target.id) ? <span class="badge badge-warn">{t("imp.likelyIdBadge")}</span> : null}
        </p>
      ) : (
        <p class="status-err">{t("sb.delid.outside", { index: column, n: cols.length })}</p>
      )}
      <button
        type="button"
        class="primary"
        disabled={!target || !validation.value?.ok || runState.value?.status === "running"}
        data-testid={`sb-delid-confirm-${index}`}
        onClick={() => void runScript({ untilStep: runIndexOf(index) }).catch((err) => toast((err as Error).message, "error"))}
      >
        {t("sb.delid.confirm")}
      </button>
    </fieldset>
  );
}
