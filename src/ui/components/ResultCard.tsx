/**
 * Result card (UI plan U4.6): a readable summary of what happened. Internal codes (P-08, MET-09…)
 * and the raw log move into a "Details" disclosure instead of the main text (audit 0.3.4).
 */
import type { ComponentChildren } from "preact";
import { t } from "../../i18n/translate";

export type ResultStatus = "success" | "info" | "warning" | "error";

export interface ResultCardProps {
  title: string;
  status?: ResultStatus;
  children?: ComponentChildren;
  /** Key facts shown as a short list. */
  facts?: Array<{ label: string; value: ComponentChildren }>;
  /** Requirement / audit codes (shown under Details). */
  codes?: string[];
  /** Raw technical log (shown under Details). */
  raw?: string;
  actions?: ComponentChildren;
  testId?: string;
}

/** Pull codes such as "(P-08)", "F-25", "MET-15" out of a message: [clean text, codes]. */
export function splitCodes(message: string): [string, string[]] {
  const codes: string[] = [];
  const re = /\s*\(?\b((?:[A-Z]{1,4}-[A-Z]?\d{1,3}[a-z]?)(?:\s*\/\s*[A-Z]{1,4}-[A-Z]?\d{1,3})*)\b\)?/g;
  const clean = message
    .replace(re, (_m, code: string) => {
      for (const c of code.split(/\s*\/\s*/)) codes.push(c);
      return "";
    })
    .replace(/\s+([.,;:])/g, "$1")
    .replace(/\s{2,}/g, " ")
    .trim();
  return [clean, [...new Set(codes)]];
}

export function ResultCard({ title, status = "info", children, facts, codes, raw, actions, testId }: ResultCardProps) {
  const hasDetails = (codes && codes.length) || raw;
  return (
    <article class={`result-card result-${status}`} data-testid={testId} aria-live={status === "error" ? "assertive" : undefined}>
      <h3>{title}</h3>
      {children ? <div class="result-body">{children}</div> : null}
      {facts && facts.length ? (
        <dl class="result-facts">
          {facts.map((f) => (
            <div key={f.label}>
              <dt>{f.label}</dt>
              <dd>{f.value}</dd>
            </div>
          ))}
        </dl>
      ) : null}
      {actions ? <div class="result-actions">{actions}</div> : null}
      {hasDetails ? (
        <details class="result-details">
          <summary>{t("result.details")}</summary>
          {codes && codes.length ? (
            <p class="hint">
              {t("result.codes")}: {codes.join(", ")}
            </p>
          ) : null}
          {raw ? <pre class="log">{raw}</pre> : null}
        </details>
      ) : null}
    </article>
  );
}
