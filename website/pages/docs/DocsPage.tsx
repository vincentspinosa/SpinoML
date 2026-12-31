/**
 * The Documentation, at `#/docs/<section>/<topic>/<view>[#anchor]`: the tree of website/docs/reference/tree.ts.
 * - Left menu: collapsible sections (the current one open and highlighted), a search box over every
 *   title, and a drawer on narrow screens.
 * - Content: hand-written Markdown (website/docs/en/) and the package's reference (NodeDocs.tsx), with
 *   tables generated from the registries (metrics, capacity, accuracy, scikit-learn's names), so that
 *   they never drift from the engine. Every heading has an anchor.
 */
import { useEffect, useMemo, useState } from "preact/hooks";
import type { ComponentChildren } from "preact";
import { listMetrics } from "../../../src/metrics/registry";
import "../../../src/metrics/specs";
import { CAPACITY } from "../../../src/validation/capacity-data";
import type { CapacityEntry } from "../../../src/validation/capacity";
import { validationSummary, type ValidationRow, type ValidationSummary } from "../../docs/validation";
import { divergencesFor } from "../../../src/validation/divergences";
import { t } from "../../i18n";
import { docsTree } from "../../docs/reference/tree";
import { route } from "../../router";
import { DocsMenu, DocsNodePage, resolveNode } from "./NodeDocs";
import { docHref } from "./reference";
import { SklearnFunctions, SklearnModels } from "./Sklearn";

// ── Generated blocks ──────────────────────────────────────────────────────

function Metrics() {
  return (
    <dl class="docs-metrics">
      {listMetrics().map((m) => (
        <div key={m.id} id={`metric-${m.id}`} data-testid={`docs-metric-${m.id}`}>
          <dt>
            <strong>{m.label}</strong> <span class="hint">({m.direction === "higher" ? t("docs.higher") : m.direction === "lower" ? t("docs.lower") : t("docs.neither")})</span>
          </dt>
          <dd>
            <code>{m.doc.formula}</code> · {t("docs.range", { range: m.doc.range })}
            <div class="hint">{t("docs.reference", { ref: m.doc.reference })}</div>
            {m.doc.note ? <div class="hint">{m.doc.note}</div> : null}
            {divergencesFor("metric", m.id).map((d) => (
              <div key={d.topic} class="hint">
                <strong>{d.topic}</strong>: {d.detail}
              </div>
            ))}
          </dd>
        </div>
      ))}
    </dl>
  );
}

const fmtMs = (ms: number) => (ms < 1000 ? `${ms.toFixed(0)} ms` : `${(ms / 1000).toFixed(1)} s`);
const fmtMiB = (b: number) => `${(b / 1024 / 1024).toFixed(0)} MiB`;

function CapacityTable({ title, entries }: { title: string; entries: Record<string, CapacityEntry> }) {
  const rows = Object.entries(entries).filter(([, e]) => e.points.length);
  if (!rows.length) return null;
  return (
    <details class="docs-details">
      <summary>
        {title} ({rows.length})
      </summary>
      <div class="table-scroll">
        <table class="profile-table docs-table">
          <thead>
            <tr>
              <th scope="col">{t("docs.capacity.name")}</th>
              <th scope="col">{t("docs.capacity.largest")}</th>
              <th scope="col">{t("docs.capacity.time")}</th>
              <th scope="col">{t("docs.capacity.memory")}</th>
              <th scope="col">{t("docs.capacity.growth")}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([id, e]) => {
              const p = e.points[e.points.length - 1]!;
              return (
                <tr key={id}>
                  <td>{e.label}</td>
                  <td>
                    {p.rows.toLocaleString("en")} rows{e.stoppedAt ? <div class="hint">{e.stoppedAt.reason}</div> : null}
                  </td>
                  <td>{fmtMs(p.ms)}</td>
                  <td>{fmtMiB(p.engineBytes)}</td>
                  <td>{e.fit ? `rows^${e.fit.timeExponent.toFixed(2)}` : "—"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </details>
  );
}

function Capacity() {
  const c = CAPACITY;
  if (!c.generatedAt) return <p class="hint">{t("docs.capacity.none")}</p>;
  return (
    <div data-testid="docs-capacity">
      <p class="hint">{t("docs.capacity.measured", { date: c.generatedAt.slice(0, 10), env: c.environment ?? "?", f: c.benchFeatures })}</p>
      <CapacityTable title={t("docs.capacity.algorithms")} entries={c.algorithm} />
      <CapacityTable title={t("docs.capacity.operations")} entries={c.operation} />
    </div>
  );
}

function AccuracyTable({ area, rows }: { area: "algorithms" | "operations" | "metrics" | "charts" | "annex"; rows: ValidationRow[] }) {
  return (
    <details class="docs-details">
      <summary>
        {t(`docs.accuracy.area.${area}`)} ({rows.length})
      </summary>
      <div class="table-scroll">
        <table class="profile-table docs-table" data-testid={`docs-accuracy-${area}`}>
          <thead>
            <tr>
              <th scope="col">{t("docs.capacity.name")}</th>
              <th scope="col">{t("docs.accuracy.reference")}</th>
              <th scope="col">{t("docs.accuracy.status")}</th>
              <th scope="col">{t("docs.accuracy.cases")}</th>
              <th scope="col">{t("docs.accuracy.tests")}</th>
              <th scope="col">{t("docs.accuracy.worst")}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id}>
                <td>{r.label}</td>
                <td>{r.reference ? <code>{r.reference}</code> : "—"}</td>
                <td>{t(`docs.status.${r.status}`)}</td>
                <td>{r.parity.cases}</td>
                <td>
                  {r.tests.passed}
                  {r.tests.failed ? ` (${r.tests.failed} failed)` : ""}
                  {r.tests.referenceUnavailable ? ` (+${r.tests.referenceUnavailable} not run)` : ""}
                </td>
                <td>{r.parity.worst ? (r.parity.worst.maxError / r.parity.worst.tolerance).toExponential(1) : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

/** The proof of the proof: mutation score, the engine's hash and the reference versions. */
function AccuracyProof({ s }: { s: ValidationSummary }) {
  const p = s.proof;
  if (!p) return null;
  const libs = Object.entries(p.libraries ?? {})
    .filter(([, v]) => v)
    .map(([k, v]) => `${k} ${v}`)
    .join(", ");
  return (
    <div data-testid="docs-accuracy-proof">
      {p.mutation ? <p class="hint">{t("docs.accuracy.mutation", { killed: p.mutation.killed, total: p.mutation.total, equivalent: p.mutation.equivalent, date: p.mutation.date })}</p> : null}
      {libs ? <p class="hint">{t("docs.accuracy.versions", { python: p.python ?? "—", libs })}</p> : null}
      {p.engineSha256 ? (
        <p class="hint">
          {t("docs.accuracy.engine")} <code>{p.engineSha256}</code>
        </p>
      ) : null}
    </div>
  );
}

function Accuracy() {
  const s = validationSummary();
  if (!s) return <p class="hint">{t("docs.accuracy.none")}</p>;
  const tt = s.totals;
  return (
    <div data-testid="docs-accuracy">
      <p class="hint">{t("docs.accuracy.totals", { tests: tt.tests, suites: tt.suites, passed: tt.passed, failed: tt.failed, unavailable: tt.referenceUnavailable, parity: tt.parityCases, date: s.generatedAt.slice(0, 10) })}</p>
      <AccuracyTable area="algorithms" rows={s.algorithms} />
      <AccuracyTable area="operations" rows={s.operations} />
      <AccuracyTable area="metrics" rows={s.metrics} />
      {s.charts?.length ? <AccuracyTable area="charts" rows={s.charts} /> : null}
      {s.annex?.length ? <AccuracyTable area="annex" rows={s.annex} /> : null}
      <AccuracyProof s={s} />
    </div>
  );
}

/** The blocks a page of text can hold (`{{metrics}}`…). */
const directive = (name: string): ComponentChildren => {
  switch (name) {
    case "metrics":
      return <Metrics />;
    case "capacity":
      return <Capacity />;
    case "accuracy":
      return <Accuracy />;
    case "sklearn-models":
      return <SklearnModels />;
    case "sklearn-functions":
      return <SklearnFunctions />;
    default:
      return <p class="status-warn">{`Unknown block "${name}".`}</p>;
  }
};

// ── Page ──────────────────────────────────────────────────────────────────

export function DocsPage() {
  const r = route.value;
  const [drawer, setDrawer] = useState(false);
  const parts = [r.params.section, r.params.topic, r.params.view].filter((x): x is string => !!x);
  const anchor = r.params.anchor;
  const tree = useMemo(() => docsTree(), []);
  const found = resolveNode(tree, parts);
  const shown = found ?? resolveNode(tree, ["start"])!;
  const path = found && parts.length ? parts : ["start"];
  const current = path.join("/");
  useEffect(() => {
    if (anchor) document.getElementById(anchor)?.scrollIntoView?.();
  }, [current, anchor]);
  const trail = shown.trail;
  const parent = trail.length > 1 ? trail[trail.length - 2] : undefined;
  const leafOfClass = !shown.node.children?.length && parent && trail.length > 2;
  const title = leafOfClass ? `${parent.title} › ${shown.node.title}` : shown.node.title;
  return (
    <section class={`page docs-page${drawer ? " drawer-open" : ""}`} data-testid="docs-page">
      <button type="button" class="header-btn docs-menu-toggle" aria-expanded={drawer} aria-controls="docs-menu" onClick={() => setDrawer(!drawer)}>
        {t("docs.menuToggle")}
      </button>
      <div class="docs-layout">
        <aside class="docs-menu" id="docs-menu">
          <DocsMenu tree={tree} current={current} onPick={() => setDrawer(false)} />
        </aside>
        <article class="docs-content">
          <nav class="docs-crumbs" aria-label={t("docs.crumbs")}>
            <a href={docHref()}>{t("docs.title")}</a>
            {trail.slice(0, -1).map((n, i) => (
              <span key={n.id}>
                {" › "}
                <a href={docHref(path.slice(0, i + 1).join("/"))}>{n.title}</a>
              </span>
            ))}
          </nav>
          {found ? null : (
            <p class="status-warn" data-testid="docs-not-found">
              {t("docs.notFound")} <a href={docHref("start")}>{t("docs.backToIndex")}</a>
            </p>
          )}
          <h1>{title}</h1>
          <DocsNodePage key={current} node={shown.node} path={path} directive={directive} />
        </article>
      </div>
    </section>
  );
}
