/**
 * Profile view of a dataset version (UI plan U5.3): summary table, missing values by column,
 * correlation heatmap, class balance of the target, co-missingness; exportable as CSV and JSON.
 * The profile table leaves the chart catalogue: it lives here.
 */
import { useMemo, useState } from "preact/hooks";
import type { EngineExports } from "../../../engine/types";
import type { CanonicalDataset } from "../../../dataset/types";
import type { DatasetEntry } from "../../../workspace/workspace";
// The two charts are drawn without the chart registry, which would pull every chart spec (and the
// model-refitting code) into the page bundle; the Charts page (U11) brings the registry.
import { computeCorrelationHeatmap, computeMissingBars, computeProfileTable } from "../../../charts/compute";
import { toEchartsOption } from "../../../charts/echarts-options";
import { classBalanceProfile, coMissingness } from "../../../profiling/extended";
import { classBalanceEligible, profileCsv, profileDocument } from "../../../app-core/profile";
import { columnsWithRole } from "../../../workspace/roles";
import { ChartView } from "../../components/ChartView";
import { downloadBlob, downloadName } from "../../download";
import { t } from "../../../i18n/translate";

function num(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined) return "—";
  if (!Number.isFinite(v)) return String(v);
  return Number.isInteger(v) ? String(v) : v.toPrecision(digits);
}

function attempt<T>(fn: () => T): { value: T | null; error: string | null } {
  try {
    return { value: fn(), error: null };
  } catch (err) {
    return { value: null, error: (err as Error).message };
  }
}

export { profileCsv };

export function ProfileView({ entry, dataset, exports }: { entry: DatasetEntry; dataset: CanonicalDataset; exports: EngineExports }) {
  const [method, setMethod] = useState<"pearson" | "spearman" | "kendall">("pearson");
  const key = dataset.fingerprint;
  const table = useMemo(() => attempt(() => computeProfileTable(exports, dataset)), [key]);
  const missing = useMemo(() => attempt(() => ({ option: toEchartsOption(computeMissingBars(dataset)) })), [key]);
  const corr = useMemo(() => attempt(() => ({ option: toEchartsOption(computeCorrelationHeatmap(exports, dataset, { method })) })), [key, method]);
  const target = columnsWithRole(dataset, entry.roles, "target")[0];
  const targetCol = target ? dataset.columns.find((c) => c.meta.id === target) : undefined;
  const balance = useMemo(() => (targetCol && classBalanceEligible(targetCol) ? attempt(() => classBalanceProfile(exports, targetCol)) : null), [key, target]);
  const comiss = useMemo(() => attempt(() => coMissingness(exports, dataset)), [key]);
  const p = table.value;

  const exportJson = () => {
    const doc = profileDocument(entry.name, dataset, p, balance?.value ?? null, comiss.value);
    downloadBlob(downloadName({ dataset: entry.name, version: dataset.version, operation: "profile", ext: "json" }), JSON.stringify(doc, null, 2), "application/json");
  };

  return (
    <div class="profile-view" data-testid="profile-view">
      <div class="profile-actions">
        <button type="button" class="header-btn" data-testid="profile-csv" disabled={!p} onClick={() => p && downloadBlob(downloadName({ dataset: entry.name, version: dataset.version, operation: "profile", ext: "csv" }), profileCsv(p), "text/csv;charset=utf-8")}>
          {t("profile.downloadCsv")}
        </button>
        <button type="button" class="header-btn" data-testid="profile-json" disabled={!p} onClick={exportJson}>
          {t("profile.downloadJson")}
        </button>
      </div>

      <h3>{t("profile.summary")}</h3>
      {table.error ? <p class="status-err">{table.error}</p> : null}
      {p && p.numericRows.length ? (
        <div class="table-scroll">
          <table class="profile-table" data-testid="profile-numeric">
            <thead>
              <tr>
                {["column", "count", "missing", "mean", "std", "min", "q1", "median", "q3", "max", "skew"].map((h) => (
                  <th key={h} scope="col">
                    {t(`profile.col.${h}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {p.numericRows.map((r) => (
                <tr key={r.column}>
                  <th scope="row">{r.column}</th>
                  <td>{r.count}</td>
                  <td>{r.missing}</td>
                  <td>{num(r.mean)}</td>
                  <td>{num(r.sampleStd)}</td>
                  <td>{num(r.min)}</td>
                  <td>{num(r.q1)}</td>
                  <td>{num(r.q2)}</td>
                  <td>{num(r.q3)}</td>
                  <td>{num(r.max)}</td>
                  <td>{num(r.skewness, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
      {p && p.categoricalRows.length ? (
        <div class="table-scroll">
          <table class="profile-table" data-testid="profile-categorical">
            <thead>
              <tr>
                {["column", "count", "missing", "levels"].map((h) => (
                  <th key={h} scope="col">
                    {t(`profile.col.${h}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {p.categoricalRows.map((r) => (
                <tr key={r.column}>
                  <th scope="row">{r.column}</th>
                  <td>{r.count}</td>
                  <td>{r.missing}</td>
                  <td>{r.topLevels}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}

      <h3>{t("profile.missing")}</h3>
      {!dataset.columns.some((c) => c.valid.some((v) => !v)) ? (
        <p class="status-ok" data-testid="profile-no-missing">{t("profile.noMissing")}</p>
      ) : missing.value ? (
        <ChartView option={missing.value.option} label={t("profile.missing")} testId="profile-missing-chart" />
      ) : (
        <p class="hint">{missing.error}</p>
      )}
      {comiss.value && comiss.value.columns.length > 1 ? (
        <details>
          <summary>{t("profile.comissing")}</summary>
          <div class="table-scroll">
            <table class="profile-table" data-testid="profile-comissing">
              <thead>
                <tr>
                  <th scope="col">{t("profile.col.column")}</th>
                  {comiss.value.columns.map((c) => (
                    <th key={c} scope="col">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {comiss.value.columns.map((c, i) => (
                  <tr key={c}>
                    <th scope="row">{c}</th>
                    {comiss.value!.bothMissing[i]!.map((n, j) => (
                      <td key={j}>{n}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p class="hint">{t("profile.comissingHelp")}</p>
        </details>
      ) : null}

      <h3>{t("profile.correlation")}</h3>
      <label>
        {t("profile.method")}{" "}
        <select value={method} data-testid="profile-corr-method" onChange={(e) => setMethod((e.currentTarget as HTMLSelectElement).value as typeof method)}>
          <option value="pearson">Pearson</option>
          <option value="spearman">Spearman</option>
          <option value="kendall">Kendall</option>
        </select>
      </label>
      {corr.value ? <ChartView option={corr.value.option} label={t("profile.correlation")} heightRem={26} testId="profile-corr-chart" /> : <p class="hint">{corr.error}</p>}

      {balance ? (
        <>
          <h3>{t("profile.balance", { name: targetCol!.meta.name })}</h3>
          {balance.error ? <p class="hint">{balance.error}</p> : null}
          {balance.value ? (
            <div data-testid="profile-balance">
              <table class="profile-table">
                <tbody>
                  {balance.value.classes.map((c) => (
                    <tr key={c.label}>
                      <th scope="row">{c.label}</th>
                      <td>{c.count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p class="hint">{t("profile.balanceLine", { ratio: num(balance.value.imbalanceRatio, 3), share: num(balance.value.majorityShare, 3) })}</p>
              {balance.value.warnings.map((w) => (
                <p key={w} class="status-warn">
                  {w}
                </p>
              ))}
            </div>
          ) : null}
        </>
      ) : null}
    </div>
  );
}
