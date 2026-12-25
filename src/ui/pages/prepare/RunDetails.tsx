/**
 * Per-step result details after a run (UI plan U7.1–U7.2): what changed (rows, columns, before /
 * after statistics of the numeric columns), fitted values, engine diagnostics (outlier counts …),
 * columns left out because of their role, warnings. Pandas code of the run.
 */
import { useMemo, useState } from "preact/hooks";
import { getOperation, hasOperation } from "../../../pipeline/registry";
import type { RunResult, StepRecord } from "../../../pipeline/executor";
import type { CanonicalDataset } from "../../../dataset/types";
import { generatePandasScript } from "../../../pipeline/codegen/pandas";
import { columnStats } from "../../components/table-model";
import { Modal } from "../../components/Modal";
import { downloadBlob } from "../../download";
import { wasmExports } from "../../store";
import { t } from "../../../i18n/translate";

function short(v: unknown, depth = 0): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toPrecision(5);
  if (typeof v === "string" || typeof v === "boolean" || typeof v === "bigint") return String(v);
  if (Array.isArray(v)) {
    const head = v.slice(0, 6).map((x) => short(x, depth + 1));
    return `[${head.join(", ")}${v.length > 6 ? `, … (${v.length})` : ""}]`;
  }
  if (depth > 1) return "{…}";
  return `{ ${Object.entries(v as Record<string, unknown>)
    .slice(0, 8)
    .map(([k, x]) => `${k}: ${short(x, depth + 1)}`)
    .join(", ")} }`;
}

/** Top-level entries of a fitted state or diagnostics object, readable. */
export function readableEntries(v: unknown): Array<[string, string]> {
  if (v === null || v === undefined) return [];
  if (typeof v !== "object" || Array.isArray(v)) return [["value", short(v)]];
  return Object.entries(v as Record<string, unknown>).map(([k, x]) => [k, short(x)]);
}

function BeforeAfter({ before, after, cols }: { before: CanonicalDataset; after: CanonicalDataset; cols: Array<{ id: string; name: string }> }) {
  const ex = wasmExports();
  const rows = useMemo(
    () =>
      cols.slice(0, 8).flatMap((c) => {
        const b = before.columns.find((x) => x.meta.id === c.id);
        const a = after.columns.find((x) => x.meta.id === c.id);
        if (!b || !a) return [];
        const sb = columnStats(b, ex);
        const sa = columnStats(a, ex);
        if (sb.mean === undefined && sa.mean === undefined && sb.missing === sa.missing) return [];
        return [{ name: c.name, sb, sa }];
      }),
    [before.fingerprint, after.fingerprint],
  );
  if (!rows.length) return null;
  const f = (x?: number) => (x === undefined ? "—" : Number.isInteger(x) ? String(x) : x.toPrecision(4));
  return (
    <table class="profile-table before-after">
      <thead>
        <tr>
          <th scope="col">{t("profile.col.column")}</th>
          <th scope="col">{t("sb.ba.missing")}</th>
          <th scope="col">{t("profile.col.mean")}</th>
          <th scope="col">{t("profile.col.min")}</th>
          <th scope="col">{t("profile.col.max")}</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.name}>
            <th scope="row">{r.name}</th>
            <td>
              {r.sb.missing} → {r.sa.missing}
            </td>
            <td>
              {f(r.sb.mean)} → {f(r.sa.mean)}
            </td>
            <td>
              {f(r.sb.min)} → {f(r.sa.min)}
            </td>
            <td>
              {f(r.sb.max)} → {f(r.sa.max)}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function StepDetails({ st, index, result, input }: { st: StepRecord; index: number; result: RunResult; input: CanonicalDataset }) {
  const before = index === 0 ? input : result.stepOutputs[index - 1];
  const after = result.stepOutputs[index];
  const fitted = st.fittedState !== null && st.fittedState !== undefined ? readableEntries(st.fittedState) : [];
  const diag = readableEntries(st.diagnostics).filter(([k]) => k !== "ms");
  return (
    <details class="step-details" data-testid={`sb-details-${index}`}>
      <summary>{t("sb.details")}</summary>
      {st.resolvedColumns.length ? <p>{t("sb.effect.on", { n: st.resolvedColumns.length, cols: st.resolvedColumns.map((c) => c.name).join(", ") })}</p> : null}
      {st.protectedByRole.length ? <p class="status-warn">{t("sb.protected", { n: st.protectedByRole.length })}</p> : null}
      {before && after ? <BeforeAfter before={before} after={after} cols={st.resolvedColumns} /> : null}
      {fitted.length ? (
        <>
          <p>
            <strong>{t("sb.fitted", { n: st.fitRowCount ?? 0 })}</strong>
          </p>
          <dl class="kv-list" data-testid={`sb-fitted-${index}`}>
            {fitted.map(([k, v]) => (
              <div key={k}>
                <dt>{k}</dt>
                <dd>
                  <code>{v}</code>
                </dd>
              </div>
            ))}
          </dl>
        </>
      ) : null}
      {diag.length ? (
        <>
          <p>
            <strong>{t("sb.diagnostics")}</strong>
          </p>
          <dl class="kv-list">
            {diag.map(([k, v]) => (
              <div key={k}>
                <dt>{k}</dt>
                <dd>
                  <code>{v}</code>
                </dd>
              </div>
            ))}
          </dl>
        </>
      ) : null}
    </details>
  );
}

export function PandasButton({ result, datasetName }: { result: RunResult; datasetName: string }) {
  const [open, setOpen] = useState(false);
  const code = open ? generatePandasScript(result.record, `${datasetName.replace(/\.csv$/i, "")}.csv`) : "";
  return (
    <>
      <button type="button" class="header-btn" data-testid="sb-pandas" onClick={() => setOpen(true)}>
        {t("sb.pandas")}
      </button>
      {open ? (
        <Modal
          title={t("sb.pandasTitle")}
          onClose={() => setOpen(false)}
          testId="sb-pandas-dialog"
          actions={
            <>
              <button type="button" class="primary" onClick={() => downloadBlob(`${result.record.pipeline.name.replace(/[^\p{L}\p{N} _.-]+/gu, "_")}.py`, code, "text/x-python")}>
                {t("sb.pandasDownload")}
              </button>
              <button type="button" onClick={() => void navigator.clipboard?.writeText(code)}>
                {t("sb.copy")}
              </button>
            </>
          }
        >
          <pre class="code-block" data-testid="sb-pandas-code">
            {code}
          </pre>
        </Modal>
      ) : null}
    </>
  );
}

export function opLabel(id: string): string {
  return hasOperation(id) ? getOperation(id).label : id;
}
