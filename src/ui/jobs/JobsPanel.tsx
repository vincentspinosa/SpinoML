/**
 * Job progress (UI plan U3.3): every queued or running job with its step, a progress bar,
 * elapsed time and Cancel. Finished jobs stay a few seconds, then leave the panel.
 */
import { useEffect, useState } from "preact/hooks";
import { jobs, type Job } from "./index";
import { t } from "../../i18n/translate";

const KEEP_MS = 4000;

function elapsed(job: Job, now: number): string {
  const s = Math.max(0, Math.round(((job.endedAt.value ?? now) - job.startedAt) / 1000));
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`;
}

/** Finished jobs shown at most (the newest), so they never pile up over the page. */
const MAX_FINISHED = 2;

export function JobsPanel() {
  const [now, setNow] = useState(Date.now());
  const [dismissed, setDismissed] = useState<Set<number>>(new Set());
  const running = jobs.value.filter((j) => j.endedAt.value === null);
  const finished = jobs.value
    .filter((j) => j.endedAt.value !== null && now - j.endedAt.value < KEEP_MS && !dismissed.has(j.id))
    .slice(-MAX_FINISHED);
  const list = [...running, ...finished];
  const active = list.some((j) => j.endedAt.value === null);
  useEffect(() => {
    if (!list.length) return;
    const id = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(id);
  }, [list.length, active]);
  if (!list.length) return null;
  return (
    <section class="jobs-panel" aria-label={t("jobs.panel")} data-testid="jobs-panel">
      {list.map((j) => {
        const p = j.progress.value;
        const st = j.status.value;
        const pct = p && p.total ? Math.min(100, Math.round(((p.done ?? 0) / p.total) * 100)) : null;
        return (
          <div key={j.id} class={`job job-${st}`} data-testid="job">
            <div class="job-head">
              <strong>{j.label}</strong>
              <span class="hint">
                {t(`jobs.status.${st}`)} · {elapsed(j, now)}
              </span>
              {j.endedAt.value !== null ? (
                <button type="button" class="icon-btn job-dismiss" aria-label={t("jobs.dismiss")} title={t("jobs.dismiss")} data-testid="job-dismiss" onClick={() => setDismissed(new Set([...dismissed, j.id]))}>
                  ×
                </button>
              ) : null}
            </div>
            {p?.stage || p?.label ? <div class="hint">{[p.label, p.stage].filter(Boolean).join(" · ")}</div> : null}
            {st === "running" || st === "queued" ? (
              <div class="job-row">
                <progress max={100} {...(pct !== null ? { value: pct } : {})} aria-label={j.label} />
                <button type="button" class="header-btn" data-testid="job-cancel" onClick={() => j.cancel()}>
                  {t("common.cancel")}
                </button>
              </div>
            ) : null}
          </div>
        );
      })}
    </section>
  );
}
