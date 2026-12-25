/**
 * Automation field (UI plan U4.4): a detected value with its confidence and evidence, a "Change"
 * control, and "Don't detect — I'll set it". On ambiguous evidence (confidence below 1, or flagged):
 * - `ambiguity: "require-choice"` shows nothing preselected and requires a choice (audit 0.5
 *   safeguard; used for Train's task type on an Integer target);
 * - `ambiguity: "best-guess"` keeps the detected value, highlighted, with the alternative one
 *   click away (MVP decision D4 for Import).
 */
import { useState } from "preact/hooks";
import { t } from "../../i18n/translate";

import type { Detected } from "../../app-core/automation";
export type { Detected };

import type { AutomationValue } from "../../app-core/automation";
export type { AutomationValue };

export interface AutomationFieldProps<T> {
  label: string;
  /** null: not detected yet (or detection off). */
  detection: Detected<T> | null;
  options: Array<{ value: T; label: string }>;
  state: AutomationValue<T>;
  onChange(next: AutomationValue<T>): void;
  ambiguity?: "require-choice" | "best-guess";
  testId?: string;
}

/** Value in force, or null when a choice is still required. */
export function effectiveValue<T>(state: AutomationValue<T>, detection: Detected<T> | null, ambiguity: "require-choice" | "best-guess" = "best-guess"): T | null {
  if (state.mode === "manual") return state.value;
  if (!detection) return null;
  if (isAmbiguous(detection) && ambiguity === "require-choice") return null;
  return detection.value;
}

export function isAmbiguous<T>(d: Detected<T>): boolean {
  return !!d.ambiguous || d.confidence < 1;
}

export function AutomationField<T>({ label, detection, options, state, onChange, ambiguity = "best-guess", testId }: AutomationFieldProps<T>) {
  const [editing, setEditing] = useState(false);
  const amb = !!detection && isAmbiguous(detection);
  const value = effectiveValue(state, detection, ambiguity);
  // A choice is required only when nothing is in force: no detection yet, or an ambiguous one
  // under "require-choice". A detected "none" (null option, e.g. no thousands separator) is a value.
  const required = state.mode === "manual" ? false : !detection || (ambiguity === "require-choice" && isAmbiguous(detection));
  const labelOf = (v: T | null) => options.find((o) => o.value === v)?.label ?? (v === null ? "—" : String(v));
  const idx = required ? "" : String(options.findIndex((o) => o.value === value));
  const select = (
    <select
      data-testid={testId ? `${testId}-select` : undefined}
      value={idx}
      aria-label={label}
      aria-required={required}
      onChange={(e) => {
        const i = Number((e.currentTarget as HTMLSelectElement).value);
        const o = options[i];
        if (o) {
          onChange({ mode: "manual", value: o.value });
          setEditing(false);
        }
      }}
    >
      {required ? <option value="">{t("auto.choose")}</option> : null}
      {options.map((o, i) => (
        <option key={i} value={String(i)}>
          {o.label}
        </option>
      ))}
    </select>
  );
  return (
    <div class={`automation-field${amb ? " is-ambiguous" : ""}${required ? " is-required" : ""}`} data-testid={testId}>
      <span class="automation-label">{label}</span>
      {state.mode === "manual" ? (
        <div class="automation-row">
          {select}
          <span class="badge">{t("auto.manual")}</span>
          {detection ? (
            <button type="button" class="link-btn" data-testid={testId ? `${testId}-auto` : undefined} onClick={() => onChange({ mode: "auto", value: null })}>
              {t("auto.backToDetected", { value: labelOf(detection.value) })}
            </button>
          ) : null}
        </div>
      ) : !detection ? (
        <div class="automation-row">
          <span class="hint">{t("auto.pending")}</span>
          <button type="button" class="link-btn" onClick={() => onChange({ mode: "manual", value: options[0]?.value ?? null })}>
            {t("auto.setMyself")}
          </button>
        </div>
      ) : (
        <div class="automation-row">
          {required || editing ? select : <strong data-testid={testId ? `${testId}-value` : undefined}>{labelOf(value)}</strong>}
          <span class={`badge ${amb ? "badge-warn" : "badge-ok"}`} title={detection.evidence}>
            {amb ? t("auto.ambiguous", { pct: Math.round(detection.confidence * 100) }) : t("auto.detected")}
          </span>
          {!required && !editing ? (
            <button type="button" class="link-btn" data-testid={testId ? `${testId}-change` : undefined} onClick={() => setEditing(true)}>
              {t("auto.change")}
            </button>
          ) : null}
          <button type="button" class="link-btn" data-testid={testId ? `${testId}-manual` : undefined} onClick={() => onChange({ mode: "manual", value: value ?? detection.value })}>
            {t("auto.dontDetect")}
          </button>
        </div>
      )}
      {detection && state.mode === "auto" ? (
        <p class={`hint automation-evidence${amb ? " status-warn" : ""}`}>
          {amb && required ? t("auto.requiredBecause") + " " : amb ? t("auto.bestGuess") + " " : ""}
          {detection.evidence}
        </p>
      ) : null}
    </div>
  );
}
