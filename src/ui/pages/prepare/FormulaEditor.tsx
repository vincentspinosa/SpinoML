/**
 * Formula editor of the "New column from a formula" and "Filter rows by a condition" steps
 * (UI plan U7.5, audit 4.5): syntax highlighting, completions for [columns] and functions with
 * their signatures, the function list, errors pointing at their position with "did you mean",
 * live preview (Wasm) and — for a new column — the output name, kept with a confirmation before
 * it replaces an existing column. "Add another formula" adds the next formula step.
 */
import { useMemo, useRef, useState } from "preact/hooks";
import type { PipelineStep } from "../../../pipeline/spec";
import type { CanonicalDataset } from "../../../dataset/types";
import { EXPRESSION_ALLOWLIST_GROUPS, classifyExpressionError, previewExpression } from "../../../preprocessing/expression";
import { addStep, updateStep, script } from "./state";
import { applySuggestion, completionsAt, errorPosition, freeName, signatureAt, suggestions, tokenize, SIGNATURES as SIGS_TITLE, type Completion } from "./formula";
import { wasmExports } from "../../store";
import { t } from "../../../i18n/translate";

export interface FormulaEditorProps {
  step: PipelineStep;
  index: number;
  /** Column names available at this step. */
  columns: Array<{ id: string; name: string }>;
  /** Data to preview on (null when this step's input is only known after a run). */
  previewData: CanonicalDataset | null;
  /** Engine validation errors of this step. */
  errors: string[];
}

export function FormulaEditor({ step, index, columns, previewData, errors }: FormulaEditorProps) {
  const isColumn = step.opId === "expression";
  const formula = String(step.params.formula ?? "");
  const name = String(step.params.name ?? "new_feature");
  const ref = useRef<HTMLTextAreaElement>(null);
  const [caret, setCaret] = useState(formula.length);
  const [active, setActive] = useState(0);
  const [closed, setClosed] = useState(false);
  const names = columns.map((c) => c.name);
  const set = (patch: Record<string, unknown>) => updateStep(step.id, { params: { ...step.params, ...patch } });

  const comps = closed ? [] : completionsAt(formula, caret, names);
  const signature = signatureAt(formula, caret);
  const accept = (c: Completion) => {
    // Read the box itself (keys typed since the last render are already in it) and write the
    // result and the caret back at once, so fast typing after a completion lands in the right place.
    const el = ref.current;
    const current = el ? el.value : formula;
    const next = current.slice(0, c.from) + c.insert + current.slice(c.to);
    const pos = c.from + c.insert.length;
    if (el) {
      el.value = next;
      el.focus();
      el.setSelectionRange(pos, pos);
    }
    set({ formula: next });
    setCaret(pos);
    setActive(0);
  };
  const insertAtCaret = (text: string) => {
    const pos = ref.current?.selectionStart ?? caret;
    accept({ insert: text, label: text, kind: "function", from: pos, to: pos });
  };

  const preview = useMemo(() => {
    const ex = wasmExports();
    if (!formula.trim() || !previewData || !ex) return null;
    try {
      return { ok: previewExpression(ex, formula, previewData, 8), error: null };
    } catch (err) {
      return { ok: null, error: classifyExpressionError(err) };
    }
  }, [formula, previewData?.fingerprint]);

  const parseError = preview?.error?.message ?? null;
  const pos = parseError ? errorPosition(parseError) : null;
  const did = formula.trim() ? suggestions(formula, names) : [];
  const exists = isColumn && names.includes(name.trim());
  const formulaErrors = errors.filter((e) => !(isColumn && /already named/.test(e)));

  return (
    <div class="formula-editor" data-testid="prep-expression">
      <label for={`formula-${step.id}`} class="formula-label">
        {isColumn ? t("fx.formula") : t("fx.condition")}
      </label>
      <div class="formula-input">
        <pre class="formula-highlight" aria-hidden="true">
          {tokenize(formula).map((tok, i) => (
            <span key={i} class={`tok-${tok.kind}`}>
              {tok.text}
            </span>
          ))}
          {"\n"}
        </pre>
        <textarea
          id={`formula-${step.id}`}
          ref={ref}
          rows={3}
          spellcheck={false}
          value={formula}
          aria-describedby={`formula-help-${step.id}`}
          aria-autocomplete="list"
          aria-expanded={comps.length > 0}
          data-testid={`fx-input-${index}`}
          onInput={(e) => {
            const el = e.currentTarget as HTMLTextAreaElement;
            set({ formula: el.value });
            setCaret(el.selectionStart);
            setClosed(false);
            setActive(0);
          }}
          onKeyUp={(e) => setCaret((e.currentTarget as HTMLTextAreaElement).selectionStart)}
          onClick={(e) => setCaret((e.currentTarget as HTMLTextAreaElement).selectionStart)}
          onKeyDown={(e) => {
            if (!comps.length) return;
            if (e.key === "ArrowDown") {
              e.preventDefault();
              setActive((active + 1) % comps.length);
            } else if (e.key === "ArrowUp") {
              e.preventDefault();
              setActive((active - 1 + comps.length) % comps.length);
            } else if (e.key === "Enter" || e.key === "Tab") {
              e.preventDefault();
              accept(comps[active] ?? comps[0]!);
            } else if (e.key === "Escape") {
              e.preventDefault();
              setClosed(true);
            }
          }}
        />
      </div>
      {comps.length ? (
        <ul class="formula-completions" role="listbox" data-testid={`fx-completions-${index}`}>
          {comps.map((c, i) => (
            <li key={c.insert} role="option" aria-selected={i === active}>
              <button type="button" onMouseDown={(e) => e.preventDefault()} onClick={() => accept(c)}>
                {c.kind === "column" ? <code>[{c.label}]</code> : <span>{c.label}</span>}
              </button>
            </li>
          ))}
        </ul>
      ) : null}
      <p class="hint" id={`formula-help-${step.id}`}>
        {signature ? <span class="formula-signature" data-testid={`fx-signature-${index}`}>{signature}</span> : isColumn ? t("fx.help") : t("fx.helpCondition")}
      </p>

      {parseError ? (
        <div class="status-err formula-error" data-testid={`fx-error-${index}`}>
          {parseError.replace(/\s*\((?:[A-Z]+-\d+)\)/g, "")}
          {pos !== null ? (
            <pre class="formula-caret">
              {formula}
              {"\n"}
              {" ".repeat(pos)}^
            </pre>
          ) : null}
        </div>
      ) : null}
      {formulaErrors.map((e) => (
        <p key={e} class="status-err">
          {e}
        </p>
      ))}
      {did.map((s) => (
        <p key={`${s.kind}-${s.wrong}`} class="formula-didyoumean" data-testid={`fx-did-${s.wrong}`}>
          {t(s.kind === "function" ? "fx.didFunction" : "fx.didColumn", { wrong: s.wrong, right: s.right })}{" "}
          <button type="button" class="link-btn" onClick={() => set({ formula: applySuggestion(formula, s) })}>
            {t("fx.useIt", { right: s.right })}
          </button>
        </p>
      ))}

      {isColumn ? (
        <div class="formula-name">
          <label>
            {t("fx.name")} <input type="text" value={name} data-testid={`fx-name-${index}`} onInput={(e) => set({ name: (e.currentTarget as HTMLInputElement).value })} />
          </label>
          {exists ? (
            <div class="status-warn" data-testid={`fx-exists-${index}`}>
              {t("fx.exists", { name: name.trim() })}{" "}
              <button type="button" class="link-btn" data-testid={`fx-rename-${index}`} onClick={() => set({ name: freeName(name.trim(), names) })}>
                {t("fx.useName", { name: freeName(name.trim(), names) })}
              </button>{" "}
              <button
                type="button"
                class="link-btn"
                data-testid={`fx-replace-${index}`}
                onClick={() => {
                  const col = columns.find((c) => c.name === name.trim());
                  if (col) addStep("drop_columns", { columns: [col.id], at: script.value.steps.findIndex((s) => s.id === step.id), select: false });
                }}
              >
                {t("fx.replace", { name: name.trim() })}
              </button>
            </div>
          ) : null}
        </div>
      ) : null}

      {preview?.ok ? (
        <div class="formula-preview" data-testid="expr-preview">
          <p class="hint">
            {t("fx.previewCounts", { valid: preview.ok.validCount, missing: preview.ok.invalidCount, inf: preview.ok.infOrNanCount })}
          </p>
          <table class="profile-table">
            <tbody>
              {preview.ok.rows.map((r) => (
                <tr key={r.rowIndex}>
                  <th scope="row">{t("fx.row", { n: r.rowIndex + 1 })}</th>
                  <td>{r.valid ? (isColumn ? previewNumber(r.value) : r.value ? t("fx.kept") : t("fx.dropped")) : "—"}</td>
                  {r.note ? <td class="hint">{r.note}</td> : null}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : formula.trim() && !previewData ? (
        <p class="hint">{t("fx.previewLater")}</p>
      ) : null}

      <details class="formula-functions" data-testid="expr-allowlist">
        <summary>{t("fx.functions")}</summary>
        {EXPRESSION_ALLOWLIST_GROUPS.map((g) => (
          <div key={g.id} class="formula-group">
            <span class="hint">{g.label.replace(/\s*\([A-Z]+-\d+\)/, "")}:</span>{" "}
            {g.names.map((f) => (
              <button key={f} type="button" class="fn-chip" title={SIGS_TITLE[f] ?? f} data-testid={`expr-fn-${f}`} onClick={() => insertAtCaret(`${f}(`)}>
                {f}
              </button>
            ))}
          </div>
        ))}
        <div class="formula-group">
          <span class="hint">{t("fx.more")}:</span>{" "}
          {["if", "ismissing", "mod", "floor", "ceil", "trunc", "sign", "atan2", "hypot", "rowmean", "rowsum", "rowstd", "rowmin", "rowmax", "rowcount"].map((f) => (
            <button key={f} type="button" class="fn-chip" title={SIGS_TITLE[f] ?? f} data-testid={`expr-fn-${f}`} onClick={() => insertAtCaret(`${f}(`)}>
              {f}
            </button>
          ))}
        </div>
      </details>

      {isColumn ? (
        <button type="button" class="header-btn" data-testid={`fx-another-${index}`} onClick={() => addStep("expression", { at: index + 1, params: { name: freeName("new_feature", [...names, name.trim()]) } })}>
          {t("fx.another")}
        </button>
      ) : null}
    </div>
  );
}


function previewNumber(v: number | null): string {
  if (v === null) return "—";
  if (!Number.isFinite(v) || Number.isInteger(v)) return String(v);
  return String(Number(v.toPrecision(8)));
}
