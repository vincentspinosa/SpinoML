/** Markdown report: the HTML report's content without charts. */
import type { ReportModel, ReportTable } from "./model";
import { directionText, fmtValue } from "./format";

const cell = (v: unknown) => fmtValue(v).replace(/\|/g, "\\|").replace(/\n/g, " ");

function table(t: ReportTable): string {
  const head = `| ${t.columns.map(cell).join(" | ")} |\n| ${t.columns.map(() => "---").join(" | ")} |`;
  const body = t.rows.map((r) => `| ${r.map(cell).join(" | ")} |`).join("\n");
  return `#### ${t.title}\n\n${head}\n${body}\n${t.note ? `\n_${t.note}_\n` : ""}`;
}

export function renderReportMarkdown(m: ReportModel): string {
  const out: string[] = [];
  out.push(`# ${m.title}\n\nCreated ${m.createdAt} · SpinoML ${m.versions.spinoml ?? ""} · ${m.versions.engine ?? ""}\n`);
  out.push(`## Summary\n\n**${m.model.label}** (${m.model.task}) ${m.data.targetName === null ? "trained" : `predicting **${m.data.targetName}**`} from ${m.data.featureNames.length} feature(s).\n\n${m.protocol.description}\n`);
  if (m.warnings.length) out.push(`## Warnings\n\n${m.warnings.map((w) => `- ${w}`).join("\n")}\n`);
  out.push(`## Data\n\nDataset fingerprint \`${m.data.fingerprint}\`.\n\nFeatures: ${m.data.featureNames.map((f) => `\`${f}\``).join(", ")}\n${m.data.lineage.length ? `\nLineage:\n\n${m.data.lineage.map((l, i) => `${i + 1}. ${l}`).join("\n")}\n` : ""}`);
  if (m.pipeline.length) out.push(`## Preprocessing script\n\n${table({ title: "Steps (fitted on the training rows of each split)", columns: ["#", "Operation", "Columns", "Parameters", "What it does"], rows: m.pipeline.map((s) => [s.index, `${s.label}${s.enabled ? "" : " (disabled)"}`, s.columns, Object.entries(s.params).map(([k, v]) => `${k}=${fmtValue(v)}`).join(", "), s.doc ? `${s.doc.summary}${s.doc.formula ? ` — ${s.doc.formula}` : ""}${s.doc.reference ? ` (${s.doc.reference})` : ""}` : ""]) })}`);
  out.push(`## Model\n\n${m.model.summary}${m.model.reference ? ` Reference: ${m.model.reference}.` : ""}\n\n${table({ title: "Parameters (all, defaults included)", columns: ["Parameter", "Value"], rows: Object.entries(m.model.params).map(([k, v]) => [k, fmtValue(v)]) })}`);
  out.push(`## Results\n`);
  if (m.metrics) out.push(table({ title: "Metrics with 95% confidence intervals", columns: ["Metric", "Value", "Interval", "Method", "Direction"], rows: m.metrics.metrics.map((x) => [x.label, x.value, x.ci ? `${fmtValue(x.ci.low)} – ${fmtValue(x.ci.high)}` : x.note ?? "—", x.ci?.method ?? "", directionText(x.direction)]), note: m.metricSource }));
  for (const t of [...m.summaryTables, ...m.detailTables]) out.push(table(t));
  if (m.charts.length) out.push(`_Charts (${m.charts.map((c) => c.title).join(", ")}) are in the HTML report._\n`);
  if (m.modelDetails.length) out.push(`## Model details\n\n${m.modelDetails.map(table).join("\n")}`);
  if (m.extras.length) out.push(`## Further analyses\n\n${m.extras.map(table).join("\n")}`);
  out.push(`## Metric definitions\n\n${table({ title: "Definitions", columns: ["Metric", "How to read it", "Formula", "Range", "Reference"], rows: m.metricDocs.map((d) => [d.label, d.meaning, `${d.formula}${d.note ? ` (${d.note})` : ""}`, d.range, d.reference]) })}`);
  out.push(`## Versions and settings\n\n${table({ title: "Reproducibility", columns: ["Item", "Value"], rows: [...Object.entries(m.versions), ...Object.entries(m.protocol.settings).map(([k, v]) => [`protocol.${k}`, fmtValue(v)] as [string, string])] })}`);
  return out.join("\n");
}
