/**
 * Fix Dataset view (Plan MVP Improvement §2.8): choose a dataset (those that need fixing first), see
 * its problems with their proposed fixes, build the Fix script, Run fixes, Save to the session.
 */
import { downloadRecord, latestOf } from "../../download-record";
import { useEffect } from "preact/hooks";
import { t } from "../../../i18n/translate";
import { hrefOf } from "../../router";
import { DATE_FORMATS } from "../../../preprocessing/import/dates";
import { IMPORT_ENCODINGS } from "../../../preprocessing/import/encoding";
import { FIX_OPS, dateReadings, type FixOp, type FixStep } from "../../../preprocessing/fix/steps";
import { toast } from "../../store/notifications";
import { ArtifactImport } from "../../components/ArtifactImport/ArtifactImport";
import type { ImportedItem } from "../../../registry/navigate";
import { ResetToDefault } from "../../components/ResetToDefault";
import { FIX_DEFAULT_KEY } from "../../../remembered/store";
import {
  addAllProposals,
  applyFixDefault,
  fixDefaultValues,
  SOFTWARE_FIX_DEFAULT,
  startFromRemembered,
  addProposal,
  addStep,
  chooseDataset,
  columnsBefore,
  decideDate,
  fixChoices,
  fixEntry,
  fixName,
  fixProposals,
  fixResult,
  fixRunning,
  fixSaveSkipped,
  fixSteps,
  fixTable,
  importFixItems,
  moveStep,
  removeStep,
  runFixes,
  saveFixScript,
  scriptName,
  updateStep,
} from "./state";

const THOUSANDS: Array<[string, string | null]> = [["none", null], ["comma", ","], ["dot", "."], ["space", " "], ["apostrophe", "'"]];

function ColumnSelect({ index, value, onChange, allowAll = false }: { index: number; value: string | null; onChange: (v: string | null) => void; allowAll?: boolean }) {
  const cols = columnsBefore(index);
  const list = value && !cols.includes(value) ? [value, ...cols] : cols;
  return (
    <select data-testid={`fix-step-${index + 1}-column`} value={value ?? ""} onChange={(e) => onChange((e.target as HTMLSelectElement).value || null)}>
      {allowAll ? <option value="">{t("fix.allColumns")}</option> : null}
      {list.map((c) => (
        <option key={c} value={c}>
          {c}
        </option>
      ))}
    </select>
  );
}

function StepParams({ step, index }: { step: FixStep; index: number }) {
  const set = (patch: Partial<FixStep>) => updateStep(index, patch);
  const id = (k: string) => `fix-step-${index + 1}-${k}`;
  switch (step.op) {
    case "ragged":
      return (
        <select data-testid={id("mode")} value={step.mode} onChange={(e) => set({ mode: (e.target as HTMLSelectElement).value } as Partial<FixStep>)}>
          {(["pad", "drop", "join"] as const).map((m) => (
            <option key={m} value={m}>
              {t(`fix.ragged.${m}`)}
            </option>
          ))}
        </select>
      );
    case "renameHeaders":
    case "dropEmpty":
      return null;
    case "unifyMissing":
      return (
        <>
          <label>
            {t("fix.tokens")}{" "}
            <input type="text" data-testid={id("tokens")} value={step.tokens.join(", ")} onChange={(e) => set({ tokens: (e.target as HTMLInputElement).value.split(",").map((x) => x.trim()).filter(Boolean) } as Partial<FixStep>)} />
          </label>
          <ColumnSelect index={index} value={step.column} allowAll onChange={(v) => set({ column: v } as Partial<FixStep>)} />
        </>
      );
    case "normalizeNumbers":
    case "toNumber":
      return (
        <>
          <ColumnSelect index={index} value={step.column} onChange={(v) => set({ column: v ?? "" } as Partial<FixStep>)} />
          <label>
            {t("fix.decimal")}{" "}
            <select data-testid={id("decimal")} value={step.decimal} onChange={(e) => set({ decimal: (e.target as HTMLSelectElement).value } as Partial<FixStep>)}>
              <option value=".">{t("fix.sep.dot")}</option>
              <option value=",">{t("fix.sep.comma")}</option>
            </select>
          </label>
          <label>
            {t("fix.thousands")}{" "}
            <select data-testid={id("thousands")} value={THOUSANDS.find(([, v]) => v === step.thousands)?.[0] ?? "none"} onChange={(e) => set({ thousands: THOUSANDS.find(([k]) => k === (e.target as HTMLSelectElement).value)![1] } as Partial<FixStep>)}>
              {THOUSANDS.map(([k]) => (
                <option key={k} value={k}>
                  {t(`fix.sep.${k}`)}
                </option>
              ))}
            </select>
          </label>
        </>
      );
    case "toText":
    case "toDecimal":
      return <ColumnSelect index={index} value={step.column} onChange={(v) => set({ column: v ?? "" } as Partial<FixStep>)} />;
    case "unifyDates":
      return (
        <>
          <ColumnSelect index={index} value={step.column} onChange={(v) => set({ column: v ?? "" } as Partial<FixStep>)} />
          <label>
            {t("fix.dateFormat")}{" "}
            <select data-testid={id("format")} value={step.format} onChange={(e) => set({ format: (e.target as HTMLSelectElement).value } as Partial<FixStep>)}>
              {DATE_FORMATS.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </select>
          </label>
        </>
      );
    case "unifyBooleans":
      return (
        <>
          <ColumnSelect index={index} value={step.column} onChange={(v) => set({ column: v ?? "" } as Partial<FixStep>)} />
          <label>
            {t("fix.trueTokens")} <input type="text" data-testid={id("true")} value={step.trueTokens.join(", ")} onChange={(e) => set({ trueTokens: (e.target as HTMLInputElement).value.split(",").map((x) => x.trim()).filter(Boolean) } as Partial<FixStep>)} />
          </label>
          <label>
            {t("fix.falseTokens")} <input type="text" data-testid={id("false")} value={step.falseTokens.join(", ")} onChange={(e) => set({ falseTokens: (e.target as HTMLInputElement).value.split(",").map((x) => x.trim()).filter(Boolean) } as Partial<FixStep>)} />
          </label>
        </>
      );
    case "redecode":
      return (
        <select data-testid={id("encoding")} value={step.encoding} onChange={(e) => set({ encoding: (e.target as HTMLSelectElement).value } as Partial<FixStep>)}>
          {IMPORT_ENCODINGS.map((x) => (
            <option key={x} value={x}>
              {x}
            </option>
          ))}
        </select>
      );
    case "editCell":
      return (
        <>
          <label>
            {t("fix.row")} <input type="number" min={1} data-testid={id("row")} value={step.row} onChange={(e) => set({ row: Number((e.target as HTMLInputElement).value) } as Partial<FixStep>)} />
          </label>
          <ColumnSelect index={index} value={step.column} onChange={(v) => set({ column: v ?? "" } as Partial<FixStep>)} />
          <label>
            {t("fix.value")} <input type="text" data-testid={id("value")} value={step.value} onChange={(e) => set({ value: (e.target as HTMLInputElement).value } as Partial<FixStep>)} />
          </label>
        </>
      );
  }
}

function Result() {
  const r = fixResult.value;
  if (!r) return null;
  return (
    <div class="fix-result" data-testid="fix-result" aria-live="polite">
      {r.ok ? (
        <p class="status-ok" data-testid="fix-ok">
          {t("fix.ok", { name: r.message })} <a href={hrefOf("prepare")}>{t("imp.st.prepareLink")}</a>
          {t("imp.st.reviewEnd")}
        </p>
      ) : r.message ? (
        <p class="status-err" data-testid="fix-error">
          {r.message}
        </p>
      ) : (
        <div class="status-err" data-testid="fix-still">
          <p>{t("fix.still")}</p>
          <ul>
            {r.reasons.map((x) => (
              <li key={x}>{x}</li>
            ))}
          </ul>
        </div>
      )}
      {fixSaveSkipped.value ? <p class="hint">{t("fix.saveSkipped")}</p> : null}
      {r.notes.length ? (
        <details open={r.notes.length <= 20} data-testid="fix-notes">
          <summary>{t("fix.notes", { n: r.notes.length })}</summary>
          <ul>
            {r.notes.slice(0, 200).map((n, i) => {
              const readings = n.message.includes(" or ") && n.row !== null ? [...new Set(dateReadings(n.value).values())] : [];
              return (
                <li key={i}>
                  {t("fix.noteStep", { n: n.step })} {n.message}
                  {readings.map((iso) => (
                    <button key={iso} type="button" class="link-btn" data-testid={`fix-decide-${n.row}-${iso}`} onClick={() => decideDate(n.step, n.row!, iso)}>
                      {iso}
                    </button>
                  ))}
                </li>
              );
            })}
          </ul>
        </details>
      ) : null}
    </div>
  );
}

/** Upload a Fix script (file), applied to the dataset being fixed. */
function FixUpload() {
  return (
    <div class="page-topbar page-topbar-start">
      <ArtifactImport
        accepted={["fixScript"]}
        note={t("fix.uploadNote")}
        zipNote={false}
        fileLabel={t("fix.upload")}
        testId="fix-upload"
        onImport={(items: ImportedItem[]) => {
          if (!importFixItems(items)) throw new Error(t("fix.uploadNothing"));
          toast(t("fix.opened"));
        }}
      />
    </div>
  );
}

export function FixPage() {
  useEffect(() => startFromRemembered(), []);
  const entries = fixChoices.value;
  const e = fixEntry.value;
  const table = fixTable.value;
  const steps = fixSteps.value;
  if (!entries.length) {
    return (
      <section class="page fix-page" data-testid="fix-page">
        <h1>{t("fix.title")}</h1>
        <FixUpload />
        <p>
          {t("fix.empty")} <a href={hrefOf("import")}>{t("nav.import")}</a>
        </p>
      </section>
    );
  }
  return (
    <section class="page fix-page" data-testid="fix-page">
      <h1>{t("fix.title")}</h1>
      <FixUpload />
      <p class="hint">{t("fix.intro")}</p>
      <label class="fix-dataset">
        {t("fix.dataset")}{" "}
        <select data-testid="fix-dataset" value={e?.id ?? ""} onChange={(ev) => chooseDataset((ev.target as HTMLSelectElement).value)}>
          {!e ? <option value="">{t("fix.choose")}</option> : null}
          {entries.map((x) => (
            <option key={x.id} value={x.id}>
              {x.needsFixing ? `${x.name} — ${t("dp.needsFixing.short")}` : x.name}
            </option>
          ))}
        </select>
      </label>
      {e && table ? (
        <>
          <p class="hint" data-testid="fix-size">
            {t("data.list.rowsCols", { rows: table.rows.length, cols: table.columns.length })}
          </p>
          <section class="fix-problems" aria-labelledby="fix-problems-h">
            <h2 id="fix-problems-h">{t("fix.problems")}</h2>
            {e.needsFixing ? (
              <ul class="dataset-problems" data-testid="fix-reasons">
                {e.needsFixing.reasons.map((r) => (
                  <li key={r}>
                    <span class="dataset-problem-text">{r}</span>
                  </li>
                ))}
              </ul>
            ) : null}
            {fixProposals.value.length ? (
              <>
                <ul class="fix-proposals" data-testid="fix-proposals">
                  {fixProposals.value.map((p) => (
                    <li key={p.id} data-testid={`fix-proposal-${p.id}`}>
                      {p.text}{" "}
                      <button type="button" class="link-btn" data-testid={`fix-add-${p.id}`} onClick={() => addProposal(p)}>
                        {t("fix.addProposal", { step: t(`fix.op.${p.step.op}`) })}
                      </button>
                    </li>
                  ))}
                </ul>
                <button type="button" class="header-btn" data-testid="fix-add-all" onClick={addAllProposals}>
                  {t("fix.addAll")}
                </button>
              </>
            ) : (
              <p class="hint" data-testid="fix-no-proposal">
                {t("fix.noProposal")}
              </p>
            )}
          </section>
          <section class="fix-script" aria-labelledby="fix-script-h">
            <h2 id="fix-script-h">{t("fix.script")}</h2>
            <ResetToDefault defaultsKey={FIX_DEFAULT_KEY} form={fixDefaultValues()} software={SOFTWARE_FIX_DEFAULT} onApply={applyFixDefault} testId="fix-defaults" />
            <label>
              {t("fix.name")}{" "}
              <input type="text" data-testid="fix-name" value={fixName.value} placeholder={scriptName.value} onInput={(ev) => (fixName.value = (ev.target as HTMLInputElement).value)} />
            </label>
            {steps.length ? (
              <ol class="fix-steps" data-testid="fix-steps">
                {steps.map((s, i) => (
                  <li key={i} class="fix-step" data-testid={`fix-step-${i + 1}`}>
                    <strong>{t(`fix.op.${s.op}`)}</strong> <StepParams step={s} index={i} />
                    <span class="fix-step-actions">
                      <button type="button" class="link-btn" aria-label={t("fix.up")} disabled={i === 0} onClick={() => moveStep(i, -1)}>
                        ↑
                      </button>
                      <button type="button" class="link-btn" aria-label={t("fix.down")} disabled={i === steps.length - 1} onClick={() => moveStep(i, 1)}>
                        ↓
                      </button>
                      <button type="button" class="link-btn" data-testid={`fix-step-${i + 1}-remove`} onClick={() => removeStep(i)}>
                        {t("fix.remove")}
                      </button>
                    </span>
                  </li>
                ))}
              </ol>
            ) : (
              <p class="hint">{t("fix.noStep")}</p>
            )}
            <label>
              {t("fix.addStep")}{" "}
              <select
                data-testid="fix-add-op"
                value=""
                onChange={(ev) => {
                  const v = (ev.target as HTMLSelectElement).value as FixOp;
                  if (v) addStep(v);
                  (ev.target as HTMLSelectElement).value = "";
                }}
              >
                <option value="">{t("fix.choose")}</option>
                {FIX_OPS.map((op) => (
                  <option key={op} value={op}>
                    {t(`fix.op.${op}`)}
                  </option>
                ))}
              </select>
            </label>
            <div class="fix-actions">
              <button type="button" class="primary" data-testid="fix-run" disabled={!steps.length || fixRunning.value} onClick={() => void runFixes()}>
                {fixRunning.value ? t("fix.running") : t("fix.run")}
              </button>
              <button
                type="button"
                class="header-btn"
                data-testid="fix-save"
                disabled={!steps.length}
                onClick={() =>
                  void saveFixScript()
                    .then((r) => downloadRecord(r ?? latestOf("fixScript")))
                    .then((name) => toast(t("dl.done", { name }), "success"))
                    .catch((err) => toast((err as Error).message, "error"))
                }
              >
                {t("fix.save")}
              </button>
            </div>
            <p class="hint">{t("fix.saveLegend")}</p>
          </section>
          <Result />
        </>
      ) : null}
    </section>
  );
}
