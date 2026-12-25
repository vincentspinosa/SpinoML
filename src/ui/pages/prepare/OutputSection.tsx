/** Download section under the step list (MVP plan 4.3, D2, D3): mode, linked percentages, stratify, seed. */
import { moveStep, outputConfig, placement, script, scriptInput, setOutput, targetId } from "./state";
import { outputProblems, partNames, setPart, withMode, type OutputMode } from "./output";
import { t } from "../../../i18n/translate";

const MODES: OutputMode[] = ["full", "train_test", "train_val", "train_val_test"];

export function OutputSection() {
  const c = outputConfig.value;
  const input = scriptInput.value;
  const p = placement.value;
  const names = partNames(c.mode);
  const target = targetId.value;
  const columns = input ? input.dataset.columns : [];
  const problems = outputProblems(c);
  // Steps whose dataset is also downloaded: the user chooses how theirs are made.
  const intermediate = script.value.steps.some((s) => s.enabled && s.downloadAfter);
  return (
    <fieldset class="output-section" data-testid="sb-output">
      <legend>{t("sb.out.title")}</legend>
      {intermediate ? (
        <p class="output-label" id="sb-out-final-label" data-testid="sb-out-final-label">
          {t("sb.out.final")}
        </p>
      ) : null}
      <div class="output-modes" role="radiogroup" aria-label={t("sb.out.mode")} {...(intermediate ? { "aria-labelledby": "sb-out-final-label" } : {})}>
        {MODES.map((m) => (
          <label key={m} class="param-check">
            <input type="radio" name="sb-out-mode" checked={c.mode === m} data-testid={`sb-out-${m}`} onChange={() => setOutput(withMode(c, m))} />
            {t(`sb.out.mode.${m}`)}
          </label>
        ))}
      </div>
      {intermediate ? (
        <>
          <p class="output-label" id="sb-out-steps-label" data-testid="sb-out-steps-label">
            {t("sb.out.steps")}
          </p>
          <div class="output-modes" role="radiogroup" aria-labelledby="sb-out-steps-label" data-testid="sb-out-steps">
            {(["same", "full"] as const).map((k) => (
              <label key={k} class={`param-check${c.mode === "full" ? " is-disabled" : ""}`}>
                <input type="radio" name="sb-out-steps" checked={(c.intermediate ?? "same") === k} disabled={c.mode === "full"} data-testid={`sb-out-steps-${k}`} onChange={() => setOutput({ ...c, intermediate: k })} />
                {t(`sb.out.steps.${k}`)}
              </label>
            ))}
          </div>
        </>
      ) : null}
      {c.mode !== "full" ? (
        <>
          <div class="output-parts" data-testid="sb-out-parts">
            {names.map((n, i) => (
              <label key={n}>
                {t(`sb.out.part.${n}`)}{" "}
                <input type="number" min={1} max={98} step={1} class="narrow" value={c.parts[i]} data-testid={`sb-out-part-${i}`} onChange={(e) => setOutput(setPart(c, i, Number((e.currentTarget as HTMLInputElement).value)))} />
                {" %"}
              </label>
            ))}
          </div>
          <label class="param-check">
            <input type="checkbox" checked={c.stratify} data-testid="sb-out-stratify" onChange={(e) => setOutput({ ...c, stratify: (e.currentTarget as HTMLInputElement).checked })} />
            {t("sb.out.stratify")}
          </label>
          {c.stratify ? (
            <label>
              {t("sb.out.stratifyBy")}{" "}
              <select value={c.stratifyColumn ?? target ?? ""} data-testid="sb-out-stratify-col" onChange={(e) => setOutput({ ...c, stratifyColumn: (e.currentTarget as HTMLSelectElement).value || null })}>
                {!target ? <option value="">{t("auto.choose")}</option> : null}
                {columns.map((col) => (
                  <option key={col.meta.id} value={col.meta.id}>
                    {col.meta.name}
                    {col.meta.id === target ? ` (${t("role.target")})` : ""}
                  </option>
                ))}
              </select>
            </label>
          ) : null}
          {c.stratify ? <p class="hint">{t("sb.out.stratifyHelp")}</p> : null}
          <label>
            {t("sb.out.seed")} <input type="text" inputMode="numeric" class="narrow" value={c.seed} data-testid="sb-out-seed" onInput={(e) => setOutput({ ...c, seed: (e.currentTarget as HTMLInputElement).value })} />
          </label>
          <p class="output-notice" data-testid="sb-out-notice">
            {t("sb.out.notice")}
          </p>
          {p.splitAt !== null ? <p class="hint">{p.splitAt === 0 ? t("sb.out.atStart") : t("sb.out.after", { n: p.splitAt })}</p> : null}
          {p.ownSplit ? <p class="status-warn">{t("sb.out.ownSplit")}</p> : null}
          {p.conflicts.map((k) => (
            <p key={k.stepIndex} class="status-err" data-testid={`sb-out-conflict-${k.stepIndex}`}>
              {k.message}{" "}
              <button type="button" class="link-btn" data-testid={`sb-out-fix-${k.stepIndex}`} onClick={() => moveStep(k.stepIndex, k.moveTo)}>
                {t("sb.out.moveFix", { n: k.stepIndex + 1, to: k.moveTo + 1 })}
              </button>
            </p>
          ))}
        </>
      ) : null}
      {problems.map((x) => (
        <p key={x} class="status-err">
          {x}
        </p>
      ))}
    </fieldset>
  );
}
