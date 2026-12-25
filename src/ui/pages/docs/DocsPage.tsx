/**
 * Documentation (MVP plan M7, D21): offline, in the app, in two views (SDK Implementation, Step 14):
 * No-Code `#/docs/nocode/<section>[/<topic>][#anchor]` and NodeJS `#/docs/nodejs/<module>/<sub>/<view>`
 * (NodeDocs.tsx), with the switch button above the search; the search covers the current view only.
 * - Left menu: collapsible sections in menu order (the current one open and highlighted), a search
 *   box over every title, and a drawer on narrow screens.
 * - Content: hand-written Markdown (src/docs/<locale>/) rendered safely, with generated blocks
 *   from the registries (steps, models, charts, metrics, capacity, accuracy) so the reference
 *   never drifts from the engine. Every heading has an anchor.
 */
import { useEffect, useMemo, useState } from "preact/hooks";
import type { ComponentChildren } from "preact";
import type { ParamSpec } from "../../../core/params";
import { getAlgorithm, hasAlgorithm } from "../../../models/registry";
import { getOperation, hasOperation } from "../../../pipeline/registry";
import { getChart, listCharts } from "../../../charts/registry";
import { listMetrics } from "../../../metrics/registry";
import "../../../metrics/specs";
import { divergencesFor, type Divergence } from "../../../validation/divergences";
import { CAPACITY } from "../../../validation/capacity-data";
import type { CapacityEntry } from "../../../validation/cost";
import { docText, DOC_IMAGES } from "../../../docs/content";
import { renderMarkdown } from "../../../docs/markdown";
import { validationSummary, type ValidationRow, type ValidationSummary } from "../../../docs/validation";
import { TUTORIAL_CSV } from "../../../distribution/embedded";
import { route, hrefOf, navigate } from "../../router";
import { displayValue, labelOf } from "../../components/ParamForm";
import { downloadBlob } from "../../download";
import { toast } from "../../store/notifications";
import { importTutorial } from "../import/state";
import { getLocale, t } from "../../../i18n/translate";
import { docHref, nodeDocHref, DOC_SECTIONS, type DocSection } from "./reference";
import { docsMenu, type MenuSection } from "./menu";
import { nodeTree } from "../../../docs/nodejs/tree";
import { NodeMenu, NodePage, resolveNode } from "./NodeDocs";

// ── Generated blocks ──────────────────────────────────────────────────────

function rangeOf(s: ParamSpec): string {
  if (s.choices) return s.choices.map((c) => displayValue(c)).join(" · ");
  const lo = s.min !== undefined ? `${s.exclusiveMin ? ">" : "≥"} ${s.min}` : "";
  const hi = s.max !== undefined ? `${s.exclusiveMax ? "<" : "≤"} ${s.max}` : "";
  return [lo, hi].filter(Boolean).join(", ") || "—";
}

function Params({ specs }: { specs: readonly ParamSpec[] }) {
  const shown = specs;
  if (!shown.length) return <p class="hint">{t("docs.noParams")}</p>;
  return (
    <div class="table-scroll">
      <table class="profile-table docs-params">
        <thead>
          <tr>
            <th scope="col">{t("docs.param")}</th>
            <th scope="col">{t("docs.default")}</th>
            <th scope="col">{t("docs.rangeCol")}</th>
            <th scope="col">{t("docs.meaning")}</th>
          </tr>
        </thead>
        <tbody>
          {shown.map((s) => (
            <tr key={s.name} id={`param-${s.name}`}>
              <td>
                <strong>{labelOf(s)}</strong>
                <div class="hint">
                  <code>{s.name}</code>
                </div>
              </td>
              <td>
                <code>{displayValue(s.default)}</code>
              </td>
              <td>{rangeOf(s)}</td>
              <td>
                {s.doc ?? ""}
                {s.dependsOn ? (
                  <div class="hint">
                    {t("docs.when")}: <code>{s.dependsOn.name}</code> = {s.dependsOn.values.map((v) => displayValue(v)).join(" / ")}
                  </div>
                ) : null}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Divergences({ list }: { list: Divergence[] }) {
  if (!list.length) return null;
  return (
    <>
      <h3 id="divergences">{t("docs.divergences")}</h3>
      <ul>
        {list.map((d, i) => (
          <li key={i}>
            <strong>{d.topic}</strong>
            {d.kind === "not_supported" ? ` (${t("docs.notSupported")})` : ""}: {d.detail}
          </li>
        ))}
      </ul>
    </>
  );
}

function Status({ area, id }: { area: "algorithms" | "operations" | "metrics"; id: string }) {
  const row = validationSummary()?.[area].find((r) => r.id === id);
  if (!row) return null;
  return <p class="hint">{t("docs.accuracyStatus", { status: t(`docs.status.${row.status}`) })} <a href={docHref("accuracy", undefined, "proof")}>{t("docs.section.accuracy")}</a></p>;
}

function OpBlock({ id }: { id: string }) {
  const o = getOperation(id);
  const c = o.columns;
  return (
    <div data-testid="docs-topic">
      <p>{o.doc.summary}</p>
      {o.doc.formula ? (
        <p>
          {t("docs.formula")}: <code>{o.doc.formula}</code>
        </p>
      ) : null}
      {o.doc.reference ? <p class="hint">{t("docs.reference", { ref: o.doc.reference })}</p> : null}
      {o.doc.notes ? <p class="hint">{o.doc.notes}</p> : null}
      <p class="hint">
        {t(`docs.kind.${o.kind}`)} {c ? (c.min === 0 && c.max === undefined && !c.types ? t("docs.columnsAny") : t("docs.columns", { n: c.max === undefined ? `${c.min} or more` : c.min === c.max ? String(c.min) : `${c.min}–${c.max}`, types: c.types ? ` (${c.types.join(", ")})` : "" })) : t("docs.noColumns")}
      </p>
      <Status area="operations" id={id} />
      <h3 id="parameters">{t("docs.params")}</h3>
      <Params specs={o.params} />
      <Divergences list={divergencesFor("operation", id)} />
    </div>
  );
}

function ModelBlock({ id }: { id: string }) {
  const a = getAlgorithm(id);
  const sup = a.supports;
  const yes = [
    sup.sampleWeight ? t("docs.sup.sampleWeight") : null,
    sup.classWeight ? t("docs.sup.classWeight") : null,
    sup.proba === true ? t("docs.sup.proba") : sup.proba === "option" ? t("docs.sup.probaOption") : null,
    sup.decision ? t("docs.sup.decision") : null,
    sup.predictsNewData ? t("docs.sup.predictsNewData") : null,
  ].filter(Boolean);
  return (
    <div data-testid="docs-topic">
      <p>{a.doc.summary}</p>
      {a.doc.reference ? <p class="hint">{t("docs.reference", { ref: a.doc.reference })}</p> : null}
      {a.doc.notes ? <p class="hint">{a.doc.notes}</p> : null}
      <p class="hint">
        {t("docs.task")}: {a.family}. {yes.length ? `${t("docs.supports")}: ${yes.join(", ")}.` : ""}
      </p>
      <Status area="algorithms" id={id} />
      <h3 id="parameters">{t("docs.params")}</h3>
      <Params specs={a.params} />
      <Divergences list={divergencesFor("algorithm", id)} />
    </div>
  );
}

function ChartBlock({ kind }: { kind: string }) {
  const c = getChart(kind);
  const col = c.inputs.columns;
  return (
    <div data-testid="docs-topic">
      <p>{c.doc}</p>
      <p class="hint">
        {t("docs.chartNeeds", { needs: c.inputs.needs.map((n) => t(`docs.needs.${n}`)).join(", ") })} {col ? t("docs.chartColumns", { range: col.min === col.max ? String(col.min) : `${col.min}–${col.max}`, numeric: col.numeric ? t("docs.numeric") : "" }) : t("docs.chartNoColumns")}
      </p>
      <h3 id="parameters">{t("docs.params")}</h3>
      <Params specs={c.options} />
    </div>
  );
}

function TopicList({ menu }: { menu: MenuSection }) {
  const groups = [...new Set(menu.topics.map((x) => x.group))];
  const summary = (topic: string) => (menu.section === "preprocess" ? getOperation(topic).doc.summary : menu.section === "models" ? getAlgorithm(topic).doc.summary : getChart(topic).doc);
  return (
    <>
      {groups.map((g) => (
        <section key={g}>
          <h3>{g}</h3>
          <ul>
            {menu.topics
              .filter((x) => x.group === g)
              .map((x) => (
                <li key={x.topic}>
                  <a href={docHref(menu.section, x.topic)}>{x.title}</a> — <span class="hint">{summary(x.topic)}</span>
                </li>
              ))}
          </ul>
        </section>
      ))}
    </>
  );
}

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

/** The proof of the proof: mutation score, the engine's hash and the reference versions [D18]. */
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

function TutorialDownload() {
  return (
    <p class="docs-actions">
      <button type="button" class="primary" disabled={!TUTORIAL_CSV} data-testid="docs-tutorial-download" onClick={() => downloadBlob("breast-cancer-dataset.csv", TUTORIAL_CSV, "text/csv")}>
        {t("docs.tutorialDownload")}
      </button>{" "}
      <button
        type="button"
        class="header-btn"
        disabled={!TUTORIAL_CSV}
        data-testid="docs-tutorial-import"
        onClick={() =>
          void importTutorial()
            .then(() => navigate("import"))
            .catch((err) => toast((err as Error).message, "error"))
        }
      >
        {t("docs.tutorialImport")}
      </button>
    </p>
  );
}

function directiveFor(section: DocSection, topic: string | undefined, menu: MenuSection | undefined) {
  return (name: string): ComponentChildren => {
    switch (name) {
      case "tutorial-download":
        return <TutorialDownload />;
      case "op-categories":
      case "model-list":
      case "chart-list":
        return menu ? <TopicList menu={menu} /> : null;
      case "op":
        return topic ? <OpBlock id={topic} /> : null;
      case "model":
        return topic ? <ModelBlock id={topic} /> : null;
      case "chart":
        return topic ? <ChartBlock kind={topic} /> : null;
      case "metrics":
        return <Metrics />;
      case "capacity":
        return <Capacity />;
      case "accuracy":
        return <Accuracy />;
      default:
        return <p class="status-warn">{`Unknown block "${name}" in ${section}.`}</p>;
    }
  };
}

// ── Page ──────────────────────────────────────────────────────────────────

function topicExists(section: DocSection, topic: string): boolean {
  if (section === "preprocess") return hasOperation(topic);
  if (section === "models") return hasAlgorithm(topic);
  if (section === "visualize") return listCharts().some((c) => c.kind === topic);
  return false;
}

function NotFound({ home = docHref("start") }: { home?: string }) {
  return (
    <p class="status-warn" data-testid="docs-not-found">
      {t("docs.notFound")} <a href={home}>{t("docs.backToIndex")}</a>
    </p>
  );
}

/** "Switch to NodeJS Documentation" / "Switch to No-Code Documentation", above the search. */
function SwitchButton({ mode }: { mode: "nocode" | "nodejs" }) {
  const label = mode === "nocode" ? t("docs.switchToNode") : t("docs.switchToNoCode");
  return (
    <button type="button" class="header-btn docs-switch" aria-label={label} data-testid="docs-switch" onClick={() => (location.hash = mode === "nocode" ? nodeDocHref() : hrefOf("docs"))}>
      {label}
    </button>
  );
}

function NodeDocsView({ parts, anchor, drawer, setDrawer }: { parts: string[]; anchor: string | undefined; drawer: boolean; setDrawer(v: boolean): void }) {
  const tree = useMemo(() => nodeTree(), []);
  const found = resolveNode(tree, parts);
  const shown = found ?? resolveNode(tree, ["start"])!;
  const path = found ? (parts.length ? parts : ["start"]) : ["start"];
  const current = path.join("/");
  useEffect(() => {
    if (anchor) document.getElementById(anchor)?.scrollIntoView?.();
  }, [current, anchor]);
  const directive = useMemo(() => directiveFor("info", undefined, undefined), []);
  const trail = shown.trail;
  const parent = trail.length > 1 ? trail[trail.length - 2] : undefined;
  const leafOfClass = !shown.node.children?.length && parent && trail.length > 2;
  const title = leafOfClass ? `${parent.title} › ${shown.node.title}` : shown.node.title;
  return (
    <section class={`page docs-page${drawer ? " drawer-open" : ""}`} data-testid="docs-page" data-mode="nodejs">
      <button type="button" class="header-btn docs-menu-toggle" aria-expanded={drawer} aria-controls="docs-menu" onClick={() => setDrawer(!drawer)}>
        {t("docs.menuToggle")}
      </button>
      <div class="docs-layout">
        <aside class="docs-menu" id="docs-menu">
          <SwitchButton mode="nodejs" />
          <NodeMenu tree={tree} current={current} onPick={() => setDrawer(false)} />
        </aside>
        <article class="docs-content">
          <nav class="docs-crumbs" aria-label={t("docs.crumbs")}>
            <a href={nodeDocHref()}>{t("docs.node.title")}</a>
            {trail.slice(0, -1).map((n, i) => (
              <span key={n.id}>
                {" › "}
                <a href={nodeDocHref(path.slice(0, i + 1).join("/"))}>{n.title}</a>
              </span>
            ))}
          </nav>
          {found ? null : <NotFound home={nodeDocHref("start")} />}
          <h1>{title}</h1>
          <NodePage key={current} node={shown.node} path={path} directive={directive} />
        </article>
      </div>
    </section>
  );
}

function Menu({ menu, section, topic, onPick }: { menu: MenuSection[]; section: DocSection; topic: string | undefined; onPick(): void }) {
  const [q, setQ] = useState("");
  const needle = q.trim().toLowerCase();
  const hit = (s: string) => !needle || s.toLowerCase().includes(needle);
  const shown = menu
    .map((m) => ({ m, topics: m.topics.filter((x) => hit(x.title)), self: hit(m.title) }))
    .filter((x) => !needle || x.self || x.topics.length);
  return (
    <nav class="docs-menu-nav" aria-label={t("docs.menu")}>
      <input type="search" class="docs-search" placeholder={t("docs.search")} aria-label={t("docs.search")} value={q} data-testid="docs-search" onInput={(e) => setQ((e.currentTarget as HTMLInputElement).value)} />
      {shown.length ? null : <p class="hint">{t("docs.noMatch")}</p>}
      <ul class="docs-menu-list">
        {shown.map(({ m, topics }) => {
          const current = m.section === section;
          const link = (
            <a href={docHref(m.section)} aria-current={current && !topic ? "page" : undefined} class={current ? "current" : ""} onClick={onPick} data-testid={`docs-menu-${m.section}`}>
              {m.title}
            </a>
          );
          return (
            <li key={m.section}>
              {m.topics.length ? (
                <details open={current || !!needle}>
                  <summary>{link}</summary>
                  <ul>
                    {(needle ? topics : m.topics).map((x) => (
                      <li key={x.topic}>
                        <a href={docHref(m.section, x.topic)} aria-current={current && topic === x.topic ? "page" : undefined} class={current && topic === x.topic ? "current" : ""} onClick={onPick}>
                          {x.title}
                        </a>
                      </li>
                    ))}
                  </ul>
                </details>
              ) : (
                link
              )}
            </li>
          );
        })}
      </ul>
    </nav>
  );
}

export function DocsPage() {
  const r = route.value;
  const [drawer, setDrawer] = useState(false);
  if (r.params.mode === "nodejs") {
    const parts = [r.params.section, r.params.topic, r.params.view].filter((x): x is string => !!x);
    return <NodeDocsView parts={parts} anchor={r.params.anchor} drawer={drawer} setDrawer={setDrawer} />;
  }
  return <NoCodeDocs drawer={drawer} setDrawer={setDrawer} />;
}

function NoCodeDocs({ drawer, setDrawer }: { drawer: boolean; setDrawer(v: boolean): void }) {
  const r = route.value;
  // "offline" was the former name of Local Usage: old links still open it.
  const section = (r.params.section === "offline" ? "local" : (r.params.section ?? "start")) as DocSection;
  const topic = r.params.topic;
  const anchor = r.params.anchor;
  const menu = useMemo(() => docsMenu(), []);
  useEffect(() => {
    if (anchor) document.getElementById(anchor)?.scrollIntoView?.();
  }, [section, topic, anchor]);
  const known = (DOC_SECTIONS as readonly string[]).includes(section);
  const m = menu.find((x) => x.section === section);
  const ok = known && (!topic || topicExists(section, topic));
  const title = !ok ? t("docs.title") : topic ? (m?.topics.find((x) => x.topic === topic)?.title ?? topic) : t(`docs.section.${section}`);
  const file = !ok || !m ? "" : topic ? (m.topicFile ?? "") : m.file;
  const body = useMemo(
    () => (file ? renderMarkdown(docText(file, getLocale()), { directive: directiveFor(section, topic, m), images: DOC_IMAGES, anchorHref: (id) => docHref(section, topic, id) }) : []),
    [file, section, topic],
  );
  return (
    <section class={`page docs-page${drawer ? " drawer-open" : ""}`} data-testid="docs-page" data-mode="nocode">
      <button type="button" class="header-btn docs-menu-toggle" aria-expanded={drawer} aria-controls="docs-menu" onClick={() => setDrawer(!drawer)}>
        {t("docs.menuToggle")}
      </button>
      <div class="docs-layout">
        <aside class="docs-menu" id="docs-menu">
          <SwitchButton mode="nocode" />
          <Menu menu={menu} section={section} topic={topic} onPick={() => setDrawer(false)} />
        </aside>
        <article class="docs-content">
          <nav class="docs-crumbs" aria-label={t("docs.crumbs")}>
            <a href={hrefOf("docs")}>{t("docs.title")}</a>
            {ok && (section !== "start" || topic) ? (
              <>
                {" › "}
                <a href={docHref(section)}>{t(`docs.section.${section}`)}</a>
              </>
            ) : null}
          </nav>
          <h1>{title}</h1>
          {ok ? <div data-testid={`docs-section-${section}`}>{body}</div> : <NotFound />}
        </article>
      </div>
    </section>
  );
}
