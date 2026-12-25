/**
 * Train → Advanced (MVP plan M3.4, D9; UI plan U10.3 / U10.4): hyperparameter search (space from
 * the parameter definitions, estimated fits and duration, progress, trials table, validation curve,
 * "Use best configuration"), and the cross-validation fold view.
 */
import { useState } from "preact/hooks";
import type { EChartsOption } from "echarts";
import type { Dimension } from "../../../search/experiment-search";
import type { ExperimentResult } from "../../../evaluation/protocol";
import { getMetric, listMetrics } from "../../../metrics/registry";
import { ChartView } from "../../components/ChartView";
import { labelOf } from "../../components/ParamForm";
import { toast } from "../../store/notifications";
import {
  algorithm,
  cancelSearch,
  fitState,
  foldsPerCandidate,
  runTrainSearch,
  saveModel,
  searchEstimate,
  searchIterations,
  searchMetric,
  searchState,
  searchStrategy,
  setSpaceEntry,
  spaceFor,
  task,
  useBestConfiguration,
  blockers,
  pausable,
} from "./state";
import { t } from "../../../i18n/translate";

function DimensionEditor({ dim, onChange, testId }: { dim: Dimension; onChange(d: Dimension): void; testId: string }) {
  if (dim.kind === "list") {
    return (
      <input
        type="text"
        class="dim-list"
        aria-label={t("tp.adv.values")}
        data-testid={testId}
        defaultValue={dim.values.map(String).join(", ")}
        onChange={(e) => {
          const parts = (e.currentTarget as HTMLInputElement).value.split(",").map((x) => x.trim()).filter(Boolean);
          const values = parts.map((x) => (x === "true" ? true : x === "false" ? false : x === "null" ? null : Number.isFinite(Number(x)) ? Number(x) : x));
          onChange({ kind: "list", values });
        }}
      />
    );
  }
  return (
    <span class="dim-range">
      <select value={dim.kind} aria-label={t("tp.adv.scale")} onChange={(e) => onChange({ ...dim, kind: (e.currentTarget as HTMLSelectElement).value as "uniform" | "log_uniform" | "int_uniform" })}>
        <option value="uniform">{t("tp.adv.uniform")}</option>
        <option value="log_uniform">{t("tp.adv.log")}</option>
        <option value="int_uniform">{t("tp.adv.int")}</option>
      </select>{" "}
      <input type="number" class="narrow" step="any" value={dim.low} aria-label={t("tp.adv.low")} onChange={(e) => onChange({ ...dim, low: Number((e.currentTarget as HTMLInputElement).value) })} /> –{" "}
      <input type="number" class="narrow" step="any" value={dim.high} aria-label={t("tp.adv.high")} onChange={(e) => onChange({ ...dim, high: Number((e.currentTarget as HTMLInputElement).value) })} />
    </span>
  );
}

function scoreCurve(trials: Array<{ params: Record<string, unknown>; score: number | null }>, param: string, metric: string): EChartsOption | null {
  const pts = trials.filter((x) => typeof x.params[param] === "number" && x.score !== null).map((x) => [x.params[param] as number, x.score as number]);
  if (pts.length < 2) return null;
  return {
    title: { text: `${metric} by ${param}`, left: "center", textStyle: { fontSize: 13 } },
    grid: { left: 60, right: 20, top: 40, bottom: 45 },
    tooltip: { trigger: "item" },
    xAxis: { type: "value", scale: true, name: param, nameLocation: "middle", nameGap: 28 },
    yAxis: { type: "value", scale: true, name: metric },
    series: [{ type: "scatter", symbolSize: 8, data: pts }],
  } as EChartsOption;
}

export function Advanced() {
  const a = algorithm.value;
  const [open, setOpen] = useState(false);
  const s = searchState.value;
  const est = searchEstimate.value;
  const last = fitState.value?.result;
  const perFit = last ? last.timings.totalMs / Math.max(1, last.splits.length + 1) : null;
  const metrics = listMetrics().filter((m) => m.summary && (task.value === "classification" ? m.tasks.includes("binary") || m.tasks.includes("multiclass") : task.value === "regression" ? m.tasks.includes("regression") : false));
  return (
    <details class="train-advanced" open={open} onToggle={(e) => setOpen((e.currentTarget as HTMLDetailsElement).open)} data-testid="train-advanced">
      <summary>{t("tp.adv.title")}</summary>
      {!a ? (
        <p class="hint">{t("tp.adv.pickAlgo")}</p>
      ) : (
        <section class="search-section" aria-labelledby="tp-search-title">
          <h3 id="tp-search-title">{t("tp.adv.search")}</h3>
          <p class="hint">{t("tp.adv.searchHelp")}</p>
          <table class="profile-table search-space" data-testid="train-search-space">
            <thead>
              <tr>
                <th scope="col">{t("tp.adv.search.on")}</th>
                <th scope="col">{t("tp.adv.param")}</th>
                <th scope="col">{t("tp.adv.range")}</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(spaceFor(a)).map(([name, e]) => (
                <tr key={name}>
                  <td>
                    <input type="checkbox" checked={e.on} aria-label={t("tp.adv.searchParam", { name })} data-testid={`train-search-on-${name}`} onChange={(ev) => setSpaceEntry(a, name, { ...e, on: (ev.currentTarget as HTMLInputElement).checked })} />
                  </td>
                  <th scope="row">{(() => { const p = a.params.find((x) => x.name === name); return p ? labelOf(p) : name; })()}</th>
                  <td>
                    <DimensionEditor dim={e.dim} onChange={(d) => setSpaceEntry(a, name, { ...e, dim: d })} testId={`train-search-dim-${name}`} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div class="search-controls">
            <label class="param-check">
              <input type="radio" name="search-strategy" checked={searchStrategy.value === "grid"} onChange={() => (searchStrategy.value = "grid")} />
              {t("tp.adv.grid")}
            </label>
            <label class="param-check">
              <input type="radio" name="search-strategy" checked={searchStrategy.value === "random"} data-testid="train-search-random" onChange={() => (searchStrategy.value = "random")} />
              {t("tp.adv.random")}
            </label>
            {searchStrategy.value === "random" ? (
              <label>
                {t("tp.adv.iterations")} <input type="number" min={1} max={500} class="narrow" value={searchIterations.value} onChange={(e) => (searchIterations.value = Math.max(1, Math.min(500, Number((e.currentTarget as HTMLInputElement).value) || 10)))} />
              </label>
            ) : null}
            <label>
              {t("tp.adv.metric")}{" "}
              <select value={searchMetric.value} onChange={(e) => (searchMetric.value = (e.currentTarget as HTMLSelectElement).value)}>
                <option value="auto">{t("tp.adv.metricAuto")}</option>
                {metrics.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <p class={est.error ? "status-warn" : "hint"} data-testid="train-search-estimate">
            {est.error ?? t("tp.adv.estimate", { c: est.candidates, folds: foldsPerCandidate(), fits: est.fits }) + (perFit !== null ? ` ${t("tp.adv.duration", { s: Math.max(1, Math.round((perFit * est.fits) / 1000)) })}` : "")}
          </p>
          <div class="run-bar">
            <button type="button" class="primary" disabled={!!est.error || blockers.value.length > 0 || s?.status === "running"} data-testid="train-search-run" onClick={() => void runTrainSearch().catch((err) => toast((err as Error).message, "error"))}>
              {t("tp.adv.run")}
            </button>
            {s?.status === "running" ? (
              <>
                <span role="status" data-testid="train-search-progress">
                  {s.progress ? t("tp.adv.progress", { done: s.progress.done, total: s.progress.total }) : t("sb.starting")}
                </span>
                {s.job ? (
                  <button type="button" class="header-btn" onClick={cancelSearch}>
                    {t("common.cancel")}
                  </button>
                ) : null}
              </>
            ) : null}
          </div>
          {s?.status === "failed" ? <p class="status-err">{s.error}</p> : null}
          {s?.status === "cancelled" ? <p class="status-warn">{t("tp.adv.cancelled")}</p> : null}
          {s?.status === "done" && s.outcome ? <SearchResults /> : null}
        </section>
      )}
    </details>
  );
}

function SearchResults() {
  const o = searchState.value!.outcome!;
  const [saved, setSaved] = useState(false);
  const metricLabel = (() => {
    try {
      return getMetric(o.metric).label;
    } catch {
      return o.metric;
    }
  })();
  const order = [...o.trials].sort((x, y) => (x.score === null ? 1 : y.score === null ? -1 : o.higherIsBetter ? y.score - x.score : x.score - y.score));
  const varied = [...new Set(o.trials.flatMap((x) => Object.keys(x.params)))];
  const fmt = (v: unknown) => (typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toPrecision(4)) : String(v));
  return (
    <div class="search-results" data-testid="train-search-results">
      <p>
        <strong>{o.bestIndex !== null ? t("tp.adv.best", { metric: metricLabel, set: o.evalSet, score: fmt(o.trials[o.bestIndex]!.score) }) : t("tp.adv.noBest")}</strong>
        {o.tiedBest.length > 1 ? ` ${t("tp.adv.tied", { n: o.tiedBest.length })}` : ""}
      </p>
      <p>
        <button
          type="button"
          class="primary"
          disabled={!o.preset}
          data-testid="train-search-use-best"
          onClick={() => {
            if (useBestConfiguration()) toast(t("tp.adv.used"), "success");
          }}
        >
          {t("tp.adv.useBest")}
        </button>{" "}
        <button
          type="button"
          class="header-btn"
          disabled={!o.preset || saved}
          data-testid="train-search-save-preset"
          onClick={() => {
            // The best configuration in the Model section, then saved to the session (Save Model).
            useBestConfiguration();
            void saveModel()
              .then(() => {
                setSaved(true);
                toast(t("tp.adv.savedBest", { metric: metricLabel }), "success");
              })
              .catch((err) => toast((err as Error).message, "error"));
          }}
        >
          {t("tp.adv.saveBest")}
        </button>
      </p>
      <p class="hint">{t("tp.adv.bestShown")}</p>
      <div class="table-scroll">
        <table class="profile-table" data-testid="train-search-trials">
          <thead>
            <tr>
              <th scope="col">#</th>
              {varied.map((p) => (
                <th key={p} scope="col">
                  {p}
                </th>
              ))}
              <th scope="col">{metricLabel}</th>
              <th scope="col">±</th>
              <th scope="col">ms</th>
            </tr>
          </thead>
          <tbody>
            {order.map((x) => (
              <tr key={x.index} class={x.index === o.bestIndex ? "is-best" : ""}>
                <th scope="row">{x.index + 1}</th>
                {varied.map((p) => (
                  <td key={p}>{fmt(x.params[p])}</td>
                ))}
                <td>{x.error ? <span class="status-err">{x.error}</span> : x.score === null ? "—" : fmt(x.score)}</td>
                <td>{x.std === null ? "—" : fmt(x.std)}</td>
                <td>{Math.round(x.ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {varied.map((p) => {
        const opt = scoreCurve(o.trials, p, metricLabel);
        return opt ? <ChartView key={p} option={opt} label={t("tp.adv.curve", { param: p })} heightRem={14} testId={`train-search-curve-${p}`} /> : null;
      })}
    </div>
  );
}

/** Cross-validation fold view (UI plan U10.3): one row per fold with its score. */
export function FoldView({ r, metric }: { r: ExperimentResult; metric: string | null }) {
  if (r.splits.length < 2) return null;
  const m = metric ?? Object.keys(r.splits[0]?.evals[0]?.metrics ?? {})[0] ?? null;
  const label = (() => {
    try {
      return m ? getMetric(m).label : "";
    } catch {
      return m ?? "";
    }
  })();
  const fmt = (v: number | null | undefined) => (v === null || v === undefined || Number.isNaN(v) ? "—" : v.toPrecision(4));
  return (
    <section class="results-section" aria-labelledby="tp-folds-title" data-testid="train-fold-view">
      <h3 id="tp-folds-title">{t("tp.folds.title")}</h3>
      <div class="table-scroll">
        <table class="profile-table">
          <thead>
            <tr>
              <th scope="col">{t("tp.folds.fold")}</th>
              <th scope="col">{t("tp.folds.train")}</th>
              <th scope="col">{t("tp.folds.test")}</th>
              {m ? <th scope="col">{label}</th> : null}
              {m ? <th scope="col">{t("tp.folds.baseline")}</th> : null}
              <th scope="col">{t("tp.fact.converged")}</th>
              <th scope="col">ms</th>
            </tr>
          </thead>
          <tbody>
            {r.splits.map((s) => {
              const e = s.evals[0];
              return (
                <tr key={`${s.repeat}-${s.fold}`}>
                  <th scope="row">{r.splits.some((x) => x.repeat > 0) ? `${s.repeat + 1}.${s.fold + 1}` : s.fold + 1}</th>
                  <td>{s.nTrain}</td>
                  <td>{e?.rowIds.length ?? "—"}</td>
                  {m ? <td>{fmt(e?.metrics[m] as number | undefined)}</td> : null}
                  {m ? <td>{fmt(e?.baselineMetrics[m] as number | undefined)}</td> : null}
                  <td>{s.converged === null ? "—" : s.converged ? t("param.yes") : t("param.no")}</td>
                  <td>{Math.round(s.fitMs)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

/** Live loss curve while the neural network trains. */
export function LiveLoss({ loss }: { loss: number[] }) {
  if (loss.length < 2) return null;
  const option = {
    animation: false,
    grid: { left: 60, right: 20, top: 30, bottom: 40 },
    xAxis: { type: "value", name: "epoch", nameLocation: "middle", nameGap: 26, min: 1 },
    yAxis: { type: "value", scale: true, name: "loss" },
    series: [{ type: "line", showSymbol: false, data: loss.map((v, i) => [i + 1, v]) }],
  } as EChartsOption;
  return <ChartView option={option} label={t("tp.liveLoss", { n: loss.length, last: loss[loss.length - 1]!.toPrecision(4) })} heightRem={12} testId="train-live-loss" />;
}
