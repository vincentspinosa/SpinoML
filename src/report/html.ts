/**
 * Self-contained HTML report: inline CSS, charts as inline SVG, no external
 * resources; prints to PDF through the browser (print stylesheet).
 */
import type { ReportModel, ReportTable } from "./model";
import { renderChartSvg } from "./svg";
import { directionText, fmtValue } from "./format";
import { chartPalette } from "../styles/palette";

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

function table(t: ReportTable): string {
  return `<section class="tbl"><h4>${esc(t.title)}</h4><table><thead><tr>${t.columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${t.rows
    .map((r) => `<tr>${r.map((v, i) => `<td${i > 0 && typeof v === "number" ? ' class="num"' : ""}>${esc(fmtValue(v))}</td>`).join("")}</tr>`)
    .join("")}</tbody></table>${t.note ? `<p class="note">${esc(t.note)}</p>` : ""}</section>`;
}

function css(): string {
  let c = { ink: "", accent: "", paper: "", warn: "" };
  try {
    const p = chartPalette();
    c = { ink: p.black, accent: p.blue, paper: p.white, warn: p.red };
  } catch {
    /* no palette: browser defaults */
  }
  const v = (name: string, value: string) => (value ? `${name}:${value};` : "");
  return `:root{${v("--ink", c.ink)}${v("--accent", c.accent)}${v("--paper", c.paper)}${v("--warn", c.warn)}}
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);max-width:1000px;margin:2rem auto;padding:0 1rem;line-height:1.45}
h1{font-size:1.6rem;margin-bottom:.2rem}h2{border-bottom:2px solid var(--accent);padding-bottom:.2rem;margin-top:2rem}h4{margin:.8rem 0 .3rem}
table{border-collapse:collapse;width:100%;font-size:.9rem;margin:.3rem 0}th,td{border:1px solid var(--paper);padding:.25rem .5rem;text-align:left;vertical-align:top}
th{background:var(--paper)}td.num{text-align:right;font-variant-numeric:tabular-nums}.note,.meta{font-size:.85rem;opacity:.8}
.warn{color:var(--warn)}figure{margin:1rem 0;break-inside:avoid}figcaption{font-size:.85rem;opacity:.8}code{font-size:.85rem}
.tbl{break-inside:avoid}@media print{body{margin:0;max-width:none}h2{break-after:avoid}}`;
}

export function renderReportHtml(m: ReportModel, options: { charts?: boolean } = {}): string {
  const parts: string[] = [];
  parts.push(`<h1>${esc(m.title)}</h1><p class="meta">Created ${esc(m.createdAt)} · SpinoML ${esc(m.versions.spinoml ?? "")} · ${esc(m.versions.engine ?? "")}</p>`);
  parts.push(`<h2>Summary</h2><p><strong>${esc(m.model.label)}</strong> (${esc(m.model.task)}) ${m.data.targetName === null ? "trained" : `predicting <strong>${esc(m.data.targetName)}</strong>`} from ${m.data.featureNames.length} feature(s).</p><p>${esc(m.protocol.description)}</p>${m.metricSource ? `<p class="note">Metric report: ${esc(m.metricSource)} ${m.data.nRowsEvaluated} row(s).</p>` : ""}`);
  if (m.warnings.length) parts.push(`<h2>Warnings</h2><ul>${m.warnings.map((w) => `<li class="warn">${esc(w)}</li>`).join("")}</ul>`);
  parts.push(`<h2>Data</h2><p>Dataset fingerprint <code>${esc(m.data.fingerprint)}</code>.</p><p>Features: ${m.data.featureNames.map((f) => `<code>${esc(f)}</code>`).join(", ")}</p>${m.data.lineage.length ? `<h4>Lineage</h4><ol>${m.data.lineage.map((l) => `<li>${esc(l)}</li>`).join("")}</ol>` : ""}`);
  if (m.pipeline.length) {
    parts.push(
      `<h2>Preprocessing script</h2>${table({
        title: "Steps (fitted on the training rows of each split)",
        columns: ["#", "Operation", "Columns", "Parameters", "What it does"],
        rows: m.pipeline.map((s) => [s.index, `${s.label}${s.enabled ? "" : " (disabled)"}`, s.columns, Object.entries(s.params).map(([k, v]) => `${k}=${fmtValue(v)}`).join(", "), s.doc ? `${s.doc.summary}${s.doc.formula ? ` — ${s.doc.formula}` : ""}${s.doc.reference ? ` (${s.doc.reference})` : ""}` : ""]),
      })}`,
    );
  }
  parts.push(`<h2>Model</h2><p>${esc(m.model.summary)}${m.model.reference ? ` <span class="note">Reference: ${esc(m.model.reference)}.</span>` : ""}</p>${m.model.labels ? `<p>Classes: ${m.model.labels.map((l) => `<code>${esc(l)}</code>`).join(", ")}</p>` : ""}${table({ title: "Parameters (all, defaults included)", columns: ["Parameter", "Value"], rows: Object.entries(m.model.params).map(([k, v]) => [k, fmtValue(v)]) })}`);
  parts.push(`<h2>Results</h2>`);
  if (m.metrics) {
    parts.push(
      table({
        title: "Metrics with 95% confidence intervals",
        columns: ["Metric", "Value", "Interval", "Method", "Direction"],
        rows: m.metrics.metrics.map((x) => [x.label, x.value, x.ci ? `${fmtValue(x.ci.low)} – ${fmtValue(x.ci.high)}` : x.note ?? "—", x.ci?.method ?? "", directionText(x.direction)]),
        note: m.metricSource,
      }),
    );
  }
  for (const t of m.summaryTables) parts.push(table(t));
  for (const t of m.detailTables) parts.push(table(t));
  if (options.charts !== false && m.charts.length) {
    parts.push(`<h2>Charts</h2>`);
    for (const c of m.charts) {
      let svg: string;
      try {
        svg = renderChartSvg(c);
      } catch (e) {
        svg = `<p class="warn">Chart unavailable: ${esc(e instanceof Error ? e.message : String(e))}</p>`;
      }
      parts.push(`<figure><h4>${esc(c.title)}</h4>${svg}${c.caption ? `<figcaption>${esc(c.caption)}</figcaption>` : ""}</figure>`);
    }
  }
  if (m.modelDetails.length) parts.push(`<h2>Model details</h2>${m.modelDetails.map(table).join("")}`);
  if (m.extras.length) parts.push(`<h2>Further analyses</h2>${m.extras.map(table).join("")}`);
  parts.push(`<h2>Metric definitions</h2>${table({ title: "Definitions", columns: ["Metric", "How to read it", "Formula", "Range", "Reference"], rows: m.metricDocs.map((d) => [d.label, d.meaning, `${d.formula}${d.note ? ` (${d.note})` : ""}`, d.range, d.reference]) })}`);
  parts.push(`<h2>Versions and settings</h2>${table({ title: "Reproducibility", columns: ["Item", "Value"], rows: [...Object.entries(m.versions), ...Object.entries(m.protocol.settings).map(([k, v]) => [`protocol.${k}`, fmtValue(v)] as [string, string])] })}`);
  return `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>${esc(m.title)}</title><style>${css()}</style></head><body>${parts.join("\n")}</body></html>\n`;
}
