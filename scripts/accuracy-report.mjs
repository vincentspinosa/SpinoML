#!/usr/bin/env node
/**
 * The accuracy report (Proving scientific accuracy §7.2) and the replication kit's expected outputs (§7.3).
 *
 *   npm run accuracy:report            validation/report.html and validation/replication.json, from the last run
 *   npm run accuracy:report -- --pdf   also validation/report.pdf (Playwright's Chromium)
 *
 * Reads validation/summary.json, matrix.json, mutants.json, platform/*.json and the per-case records of the last
 * run (validation/raw/*.jsonl). The page is self-contained: no script, no font, no request.
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const V = (...p) => path.join(root, "validation", ...p);
const readJson = (p) => (fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : null);
const sha256 = (buf) => crypto.createHash("sha256").update(buf).digest("hex");

const summary = readJson(V("summary.json"));
if (!summary) {
  console.error("validation/summary.json is missing: run `npm run accuracy` first.");
  process.exit(1);
}
const matrix = readJson(V("matrix.json"));
const mutants = readJson(V("mutants.json"));
const knownGaps = readJson(V("known-gaps.json"));
const platforms = fs.existsSync(V("platform"))
  ? fs.readdirSync(V("platform")).filter((f) => f.endsWith(".json")).sort().map((f) => ({ file: f, ...readJson(V("platform", f)) }))
  : [];
// A batch run again appends the same records once more: identical records count once.
const records = [
  ...new Map(
    (fs.existsSync(V("raw")) ? fs.readdirSync(V("raw")).filter((f) => f.endsWith(".jsonl")).sort((x, y) => fs.statSync(V("raw", x)).mtimeMs - fs.statSync(V("raw", y)).mtimeMs) : [])
      .flatMap((f) => fs.readFileSync(V("raw", f), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l)))
      .map((r) => [JSON.stringify(r), r]),
  ).values(),
];

const AREAS = [
  ["algorithms", "Algorithms", "algorithm"],
  ["operations", "Preprocessing operations", "operation"],
  ["metrics", "Metrics", "metric"],
  ["charts", "Charts", "chart"],
  ["annex", "Supporting computations", "annex"],
];
const items = AREAS.flatMap(([key, , area]) => (summary[key] ?? []).map((i) => ({ ...i, area })));
const byKey = new Map(items.map((i) => [`${i.area}:${i.id}`, i]));
const casesOf = new Map();
for (const r of records) {
  if (!r.id) continue;
  const k = `${r.area}:${r.id}`;
  if (!casesOf.has(k)) casesOf.set(k, []);
  casesOf.get(k).push(r);
}

// Statistical checks (§3.3, §3.6): the recorded "error" is a test statistic, the "tolerance" its critical value.
const STATISTICAL = {
  "annex:tree-splitter.random": "|z| of SpinoML's mean held-out score against scikit-learn's, over 200 seeds each (critical value 4); a two-sample Kolmogorov–Smirnov test must also accept (p ≥ 0.01)",
  "algorithm:isolation_forest": "mean |score difference| against scikit-learn over seeds (bound 0.015)",
  "annex:intervals.coverage": "|z| of the simulated coverage against the nominal level (critical value 2.576, 99 %)",
};
const PASS_FAIL = {
  "annex:tests.calibration": "Rejection rate under the null within its binomial band at α = 0.01, 0.05 and 0.10, and a uniform p-value distribution (Kolmogorov–Smirnov).",
  "annex:prng.uniformity": "Uniformity, independence and moments of the generator's output (χ², serial correlation, Kolmogorov–Smirnov).",
};

// ---------- helpers ----------
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const fmtErr = (x) => (x == null ? "—" : x === 0 ? "0" : Math.abs(x) >= 0.01 && Math.abs(x) < 1000 ? String(+x.toPrecision(4)) : x.toExponential(2));
const ratio = (e, t) => (e == null || t == null ? null : t === 0 ? (e === 0 ? 0 : Infinity) : e / t);
const fmtRatio = (r) => (r == null ? "—" : r === 0 ? "0" : r === Infinity ? "∞" : r.toExponential(1));
const n = (x) => Number(x ?? 0).toLocaleString("en-US");
const env = summary.environment ?? {};
const generated = new Date().toISOString();

// ---------- release criteria (§7) ----------
const statusCounts = {};
for (const i of items) statusCounts[i.status] = (statusCounts[i.status] ?? 0) + 1;
const verified = statusCounts.verified ?? 0;
const divergenceCount = items.reduce((s, i) => s + (i.divergences?.length ?? 0), 0);
const undocumented = items.filter((i) => (i.divergences ?? []).some((d) => !d.detail)).length;
const digests = [...new Set(platforms.map((p) => p.sha256))];
const criteria = [
  ["Every item of the traceability matrix verified", verified === items.length, `${verified} of ${items.length} verified`],
  ["No failing test", summary.totals.failed === 0, `${n(summary.totals.passed)} passed, ${summary.totals.failed} failed, ${summary.totals.referenceUnavailable} could not run`],
  ["Every divergence from a reference documented", undocumented === 0, `${divergenceCount} documented divergences and unsupported variants`],
  ["Mutation score ≥ 95 %", mutants ? mutants.score >= 0.95 : null, mutants ? `${mutants.killed} of ${mutants.killed + mutants.survived.length} mutants killed (${(mutants.score * 100).toFixed(0)} %), ${mutants.equivalent.length} equivalent` : "not run (npm run accuracy:mutants)"],
  ["Identical results in every browser and on every platform", platforms.length ? digests.length === 1 && platforms.every((p) => p.identical) : null, platforms.length ? `${platforms.length} platform and browser runs, ${digests.length === 1 ? "one result digest" : `${digests.length} different digests`}` : "no run recorded in validation/platform (npm run accuracy:browsers, and the CI)"],
];
const verdict = criteria.every(([, ok]) => ok === true) ? "met" : criteria.some(([, ok]) => ok === false) ? "not met" : "met so far (checks still to run)";
const mark = (ok) => (ok === true ? '<span class="ok">✓ met</span>' : ok === false ? '<span class="bad">✗ not met</span>' : '<span class="pending">… not run here</span>');

// ---------- charts (inline SVG) ----------
function errorHistogram() {
  const bins = new Map();
  let exact = 0, total = 0;
  for (const r of records) {
    if (!(r.tolerance > 0) || r.tolerance >= 0.5) continue; // numerical comparisons only
    total++;
    if (r.maxError === 0) { exact++; continue; }
    const b = Math.max(-16, Math.min(0, Math.floor(Math.log10(r.maxError / r.tolerance))));
    bins.set(b, (bins.get(b) ?? 0) + 1);
  }
  const cols = [["exact", exact], ...Array.from({ length: 17 }, (_, k) => [`1e${k - 16}`, bins.get(k - 16) ?? 0])];
  const W = 760, H = 220, L = 46, B = 40, bw = (W - L - 10) / cols.length, max = Math.max(1, ...cols.map((c) => c[1]));
  const y = (v) => H - B - (v / max) * (H - B - 12);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Distribution of error over tolerance"><g class="axis">`;
  for (const t of [0, 0.5, 1]) s += `<line x1="${L}" x2="${W - 10}" y1="${y(max * t)}" y2="${y(max * t)}"/><text x="${L - 6}" y="${y(max * t) + 4}" text-anchor="end">${Math.round(max * t)}</text>`;
  s += `</g>`;
  cols.forEach(([label, v], k) => {
    const x = L + k * bw;
    s += `<rect class="${k === 0 ? "bar exact" : "bar"}" x="${x + 2}" y="${y(v)}" width="${bw - 4}" height="${H - B - y(v)}"><title>${label}: ${v} cases</title></rect>`;
    s += `<text class="tick" x="${x + bw / 2}" y="${H - B + 14}" text-anchor="middle">${k === 0 || k % 2 === 1 ? label : ""}</text>`;
  });
  s += `<text class="tick" x="${(W + L) / 2}" y="${H - 6}" text-anchor="middle">largest error ÷ tolerance per case (order of magnitude; 1e0 = at the tolerance)</text></svg>`;
  return { svg: s, total, exact };
}

function statisticalPlot() {
  // One header line per item, then one line per case.
  const lines = [];
  for (const key of Object.keys(STATISTICAL)) {
    const cs = (casesOf.get(key) ?? []).filter((r) => r.tolerance >= 0.01);
    if (!cs.length) continue;
    lines.push({ head: byKey.get(key)?.label ?? key });
    for (const r of cs) lines.push({ r });
  }
  if (!lines.length) return "";
  const W = 760, rowH = 16, T = 24, L = 360, H = T + lines.length * rowH + 34, x = (v) => L + (Math.min(1.25, v) / 1.25) * (W - L - 20);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Statistical checks"><g class="axis">`;
  for (const t of [0, 0.25, 0.5, 0.75, 1, 1.25]) s += `<line x1="${x(t)}" x2="${x(t)}" y1="${T - 6}" y2="${H - 30}"/><text x="${x(t)}" y="${H - 16}" text-anchor="middle">${t}</text>`;
  s += `</g><line class="limit" x1="${x(1)}" x2="${x(1)}" y1="${T - 10}" y2="${H - 30}"/><text class="tick" x="${x(1) + 4}" y="${T - 12}">critical value</text>`;
  lines.forEach((ln, k) => {
    const yy = T + k * rowH + rowH / 2;
    if (ln.head) { s += `<text class="group" x="4" y="${yy + 4}">${esc(ln.head)}</text>`; return; }
    const r = ln.r, v = r.maxError == null ? Infinity : r.maxError / r.tolerance;
    s += `<text class="tick" x="${L - 8}" y="${yy + 4}" text-anchor="end">${esc(r.case.length > 52 ? r.case.slice(0, 51) + "…" : r.case)}</text>`;
    s += `<line class="stem" x1="${x(0)}" x2="${x(v)}" y1="${yy}" y2="${yy}"/><circle class="${r.pass ? "dot" : "dot bad"}" cx="${x(v)}" cy="${yy}" r="4"><title>${esc(r.case)}: statistic ${fmtErr(r.maxError)}, critical value ${r.tolerance}</title></circle>`;
  });
  return `${s}<text class="tick" x="${W - 20}" y="${H - 2}" text-anchor="end">statistic ÷ critical value (below 1: no detectable difference from the reference)</text></svg>`;
}

// ---------- sections ----------
const hist = errorHistogram();
const toc = [
  ["verdict", "Release criteria"], ["totals", "Totals"], ["matrix", "Traceability matrix"], ["errors", "How close to the references"],
  ["statistics", "Stochastic equivalence, coverage and calibration"], ["mutation", "Testing the tests (mutation runs)"], ["platforms", "Same results everywhere"],
  ["divergences", "Documented divergences"], ["cases", "Every comparison case"], ["environment", "Environment"], ["reproduce", "Reproduce this report"],
];

function matrixSection() {
  let out = "";
  for (const [key, title, area] of AREAS) {
    const rows = summary[key] ?? [];
    if (!rows.length) continue;
    out += `<h3>${title} (${rows.length})</h3><table class="matrix"><thead><tr><th>Item</th><th>Reference</th><th>Status</th><th class="num">Cases</th><th class="num">Edge</th><th class="num">Fuzz</th><th class="num">Tests</th><th class="num">Worst error ÷ tolerance</th></tr></thead><tbody>`;
    for (const i of rows) {
      const w = i.parity?.worst;
      out += `<tr id="item-${area}-${esc(i.id)}"><td>${esc(i.label)} <code>${esc(i.id)}</code></td><td><code>${esc(i.reference ?? "—")}</code></td><td class="st-${esc(i.status)}">${esc(i.status)}</td><td class="num">${i.parity?.cases ?? 0}</td><td class="num">${i.parity?.edge ?? 0}</td><td class="num">${i.parity?.fuzz ?? 0}${i.parity?.needsFuzz ? "" : " ·"}</td><td class="num">${i.tests?.passed ?? 0}${i.tests?.failed ? ` / <span class="bad">${i.tests.failed} failed</span>` : ""}</td><td class="num">${w ? fmtRatio(ratio(w.maxError, w.tolerance)) : "—"}</td></tr>`;
    }
    out += `</tbody></table>`;
  }
  return out;
}

function statisticsSection() {
  let out = `<p>Where SpinoML draws random numbers with its own generator (xoshiro256**, documented as a divergence), a run cannot match the reference draw for draw. These computations are proven three ways: with the reference's randomness injected (forests, bagging, shuffles: exact match), by comparing distributions over many seeds (below), and by the statistical properties the computation must have.</p>`;
  out += statisticalPlot();
  for (const [key, text] of Object.entries(STATISTICAL)) out += `<p class="small"><b>${esc(byKey.get(key)?.label ?? key)}</b>: ${esc(text)}.</p>`;
  for (const key of ["annex:intervals.coverage", "annex:tests.calibration", "annex:prng.uniformity"]) {
    const cs = casesOf.get(key) ?? [];
    if (!cs.length) continue;
    out += `<h3>${esc(byKey.get(key)?.label ?? key)}</h3>${PASS_FAIL[key] ? `<p class="small">${esc(PASS_FAIL[key])}</p>` : ""}<table><thead><tr><th>Case</th><th>Kind</th><th class="num">Value</th><th class="num">Limit</th><th>Result</th></tr></thead><tbody>`;
    for (const r of cs) out += `<tr><td>${esc(r.case)}</td><td>${esc(r.kind)}</td><td class="num">${r.tolerance === 0 ? "—" : fmtErr(r.maxError)}</td><td class="num">${r.tolerance === 0 ? "pass / fail" : r.tolerance}</td><td>${r.pass ? '<span class="ok">✓</span>' : '<span class="bad">✗</span>'}</td></tr>`;
    out += `</tbody></table>`;
  }
  return out;
}

function mutationSection() {
  if (!mutants) return `<p>Not run. <code>npm run accuracy:mutants</code> writes <code>validation/mutants.json</code>.</p>`;
  let out = `<p>Each mutant is one deliberate fault put into the code (an off-by-one, n instead of n − 1, a sign, a constant, a lost tie-break…). The suites that cover that code must fail. Score: <b>${mutants.killed} of ${mutants.killed + mutants.survived.length} killed (${(mutants.score * 100).toFixed(0)} %)</b>; ${mutants.equivalent.length} equivalent mutant${mutants.equivalent.length === 1 ? "" : "s"} (no effect any comparison can observe, with the reason), run ${esc(String(mutants.generatedAt).slice(0, 10))}.</p>`;
  out += `<table><thead><tr><th>Mutant</th><th>Fault</th><th>File</th><th>Result</th><th class="num">Failing tests</th></tr></thead><tbody>`;
  for (const m of mutants.mutants) out += `<tr><td><code>${esc(m.id)}</code></td><td>${esc(m.kind)}${m.equivalent ? `<br><span class="small">${esc(m.equivalent)}</span>` : ""}</td><td><code>${esc(m.file)}</code></td><td class="${m.status === "killed" ? "ok" : m.status === "survived" ? "bad" : "pending"}">${esc(m.status)}</td><td class="num">${(m.failing ?? []).length || "—"}</td></tr>`;
  return out + `</tbody></table>`;
}

function platformSection() {
  let out = `<p>The engine embedded in the published <code>dist/index.html</code> is extracted, checked byte for byte against the engine the tests ran on, then made to run a fixed workload (special functions, distributions, activations, the generator, correlation, bandwidths, a density estimate, sorting, k-distances, a k-means fit) in the browser and in Node. Every result is compared bit for bit, and the digest of the results is recorded per platform and browser (<code>npm run accuracy:browsers</code>; in CI on Linux x86-64 and ARM64, macOS and Windows, with Chromium, Firefox and WebKit).</p>`;
  if (!platforms.length) return out + `<p class="pending">No platform run is recorded in <code>validation/platform/</code> on the machine that produced this report: see the CI artifacts of the release.</p>`;
  out += `<table><thead><tr><th>Platform</th><th>Browser</th><th>Node</th><th class="num">Results</th><th>Identical to Node</th><th>Result digest (SHA-256)</th></tr></thead><tbody>`;
  for (const p of platforms) out += `<tr><td>${esc(p.platform)} ${esc(p.arch)}</td><td>${esc(p.browser)}</td><td>${esc(p.node)}</td><td class="num">${n(p.results)}</td><td>${p.identical ? '<span class="ok">✓ bit for bit</span>' : '<span class="bad">✗</span>'}</td><td><code>${esc(p.sha256)}</code></td></tr>`;
  return out + `</tbody></table>`;
}

function divergenceSection() {
  let out = `<p>Every place where SpinoML deliberately differs from its reference, or does not support a variant the reference offers, is listed here and on the item's page of the Documentation.</p><table><thead><tr><th>Item</th><th>Kind</th><th>Topic</th><th>Detail</th></tr></thead><tbody>`;
  for (const i of items) for (const d of i.divergences ?? []) out += `<tr><td>${esc(i.label)}</td><td>${d.kind === "not_supported" ? "not supported" : "divergence"}</td><td>${esc(d.topic)}</td><td>${esc(d.detail)}</td></tr>`;
  return out + `</tbody></table>`;
}

function casesSection() {
  if (!records.length) return `<p class="pending">The per-case records of the last run (<code>validation/raw/</code>) are not on this machine: run <code>npm run accuracy</code>, then this command again.</p>`;
  let out = `<p>${n(records.length)} recorded comparison cases. For each: the case, its kind (parity on a corpus dataset, edge case, or a batch of random inputs), the dataset, the number of compared values, the largest difference from the reference and the tolerance. Open an item to see its cases.</p>`;
  for (const [key, title, area] of AREAS) {
    const rows = summary[key] ?? [];
    out += `<h3>${title}</h3>`;
    for (const i of rows) {
      const cs = casesOf.get(`${area}:${i.id}`) ?? [];
      if (!cs.length) continue;
      const worst = cs.reduce((m, r) => Math.max(m, ratio(r.maxError, r.tolerance) ?? 0), 0);
      out += `<details><summary>${esc(i.label)} <code>${esc(i.id)}</code> — ${cs.length} cases, worst ${fmtRatio(worst)} of tolerance</summary><table class="cases"><thead><tr><th>Case</th><th>Kind</th><th>Dataset</th><th class="num">Values</th><th class="num">Largest error</th><th class="num">Tolerance</th><th></th></tr></thead><tbody>`;
      for (const r of cs) out += `<tr><td>${esc(r.case)}</td><td>${esc(r.kind)}</td><td>${esc(r.corpus ?? "—")}</td><td class="num">${n(r.n)}</td><td class="num">${fmtErr(r.maxError)}</td><td class="num">${r.tolerance === 0 && STATISTICAL[`${area}:${i.id}`] == null ? "exact" : fmtErr(r.tolerance)}</td><td>${r.pass ? "✓" : '<span class="bad">✗</span>'}</td></tr>`;
      out += `</tbody></table></details>`;
    }
  }
  return out;
}

function environmentSection() {
  const lib = env.reference?.libraries ?? {};
  const rows = [
    ["SpinoML", summary.appVersion], ["Git commit", env.gitCommit ? `${env.gitCommit}${env.gitDirty ? " (with uncommitted changes)" : ""}` : "—"],
    ["Engine (build/spinoml-engine.wasm) SHA-256", env.engineSha256], ["Run", summary.generatedAt],
    ["Operating system", `${env.os ?? "—"} (${env.platform ?? "—"} ${env.arch ?? ""})`], ["CPU", env.cpu], ["Node", env.node], ["Python", env.reference?.python],
    ...Object.entries(lib).map(([k, v]) => [k, v ?? "not installed"]),
  ];
  let out = `<table><tbody>${rows.map(([k, v]) => `<tr><th>${esc(k)}</th><td><code>${esc(v ?? "—")}</code></td></tr>`).join("")}</tbody></table>`;
  if (env.corpus) out += `<details><summary>Reference datasets (${Object.keys(env.corpus).length}) and their SHA-256</summary><table><tbody>${Object.entries(env.corpus).map(([k, v]) => `<tr><td>${esc(k)}</td><td><code>${esc(v)}</code></td></tr>`).join("")}</tbody></table></details>`;
  return out;
}

const reproduce = `<p>Everything in this report can be regenerated by anyone, without trusting SpinoML's authors: the reference libraries are pinned, the datasets are hashed, and every reference computation is a standalone Python script (<code>tests/accuracy/reference/</code>) that runs without SpinoML.</p>
<pre>git clone &lt;the SpinoML repository&gt; &amp;&amp; cd SpinoML
git checkout ${esc(env.gitCommit ?? "<the commit above>")}

# Either with Docker (Python 3.10, the pinned packages, Node 22):
docker build -f tests/accuracy/Dockerfile -t spinoml-accuracy .
docker run --rm spinoml-accuracy sh -c "npm run accuracy &amp;&amp; npm run accuracy:replicate"

# Or directly (Node 22, Python 3.10):
npm ci
python3 -m pip install -r tests/accuracy/requirements.lock
npm run asbuild
npm run accuracy              # every comparison; writes validation/summary.json and matrix.md
npm run accuracy:replicate    # compares your results with validation/replication.json
npm run accuracy:report       # this report, from your run</pre>
<p><code>npm run accuracy:replicate</code> checks that the engine compiled from the source has the published hash, that the reference datasets have the published hashes, that every item has the published status and no test fails, and, when <code>npm run accuracy:browsers</code> has run, that the shipped engine gives the published result digest in your browsers. Narrower runs: <code>npm run accuracy -- --engine models --component mlp</code>, or one test with <code>--test &lt;file&gt; -t "&lt;name&gt;"</code>. The reference outputs can also be regenerated from Python alone (<code>npm run accuracy -- --write-golden</code>) and compared with <code>tests/accuracy/golden/</code>.</p>`;

const css = `
:root{--fg:#1b1f24;--muted:#5b6470;--line:#d9dde3;--bg:#fff;--accent:#2457c5;--ok:#1a7f37;--bad:#c62828;--pend:#9a6700}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--fg);background:var(--bg)}
main{max-width:1060px;margin:0 auto;padding:32px 24px 80px}h1{font-size:28px;margin:0 0 4px}h2{font-size:20px;margin:40px 0 8px;padding-top:12px;border-top:1px solid var(--line)}h3{font-size:15px;margin:22px 0 6px}
.sub{color:var(--muted);margin:0 0 20px}.small{font-size:12.5px;color:var(--muted)}code{font:12px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;word-break:break-all}
table{border-collapse:collapse;width:100%;margin:8px 0 12px;font-size:12.5px}th,td{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}thead th{background:#f3f5f8;position:sticky;top:0}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}.ok{color:var(--ok);font-weight:600}.bad{color:var(--bad);font-weight:600}.pending{color:var(--pend)}.st-verified{color:var(--ok)}
.verdict{display:flex;gap:16px;align-items:baseline;padding:14px 16px;border:1px solid var(--line);border-left:4px solid var(--ok);border-radius:6px;margin:12px 0}.verdict.no{border-left-color:var(--bad)}.verdict.some{border-left-color:var(--pend)}
.totals{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:10px 0}.totals div{border:1px solid var(--line);border-radius:6px;padding:10px 12px}.totals b{display:block;font-size:22px}
nav ol{columns:2;padding-left:20px;margin:6px 0}details{margin:2px 0}summary{cursor:pointer;padding:3px 0}pre{background:#f3f5f8;padding:12px;border-radius:6px;overflow:auto;font-size:12px}
svg{width:100%;height:auto;display:block;margin:8px 0}svg text{font:11px system-ui,sans-serif;fill:var(--muted)}svg .group{font-weight:600;fill:var(--fg)}svg .axis line{stroke:#e6e9ee}svg .bar{fill:#6b8fd6}svg .bar.exact{fill:var(--ok)}svg .limit{stroke:var(--bad);stroke-dasharray:4 3}svg .stem{stroke:#b8c3d6}svg .dot{fill:var(--accent)}svg .dot.bad{fill:var(--bad)}
@media print{main{padding:0;max-width:none}h2{break-before:auto;break-after:avoid}thead th{position:static}table,svg{break-inside:auto}tr{break-inside:avoid}nav{display:none}}
`;

const t = summary.totals;
const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SpinoML ${esc(summary.appVersion)} — Accuracy report</title><style>${css}</style></head><body><main>
<h1>SpinoML accuracy report</h1>
<p class="sub">SpinoML ${esc(summary.appVersion)} · tests run ${esc(String(summary.generatedAt).slice(0, 10))} · commit <code>${esc(env.gitCommit ?? "—")}</code> · report generated ${esc(generated.slice(0, 10))}</p>
<p>SpinoML is checked number by number against the libraries researchers already trust: scikit-learn, SciPy, statsmodels, NumPy, pandas and PyTorch. This report lists every computation SpinoML performs, how it was compared, how close it came, and how to reproduce every figure yourself.</p>
<nav><ol>${toc.map(([id, title]) => `<li><a href="#${id}">${title}</a></li>`).join("")}</ol></nav>

<h2 id="verdict">Release criteria</h2>
<div class="verdict ${verdict === "met" ? "" : verdict === "not met" ? "no" : "some"}"><b>${verdict === "met" ? "All release criteria are met." : verdict === "not met" ? "Some release criteria are not met." : "Every criterion checked here is met; some are checked elsewhere."}</b></div>
<table><thead><tr><th>Criterion</th><th>Result</th><th>Evidence</th></tr></thead><tbody>${criteria.map(([c, ok, e]) => `<tr><td>${esc(c)}</td><td>${mark(ok)}</td><td>${esc(e)}</td></tr>`).join("")}</tbody></table>
<p class="small"><b>Verified</b> means at least 10 distinct cases compared with the reference, at least one edge case, and, for closed-form computations, a batch of random inputs (fuzzing); every case within its tolerance. Known gaps: ${knownGaps ? (knownGaps.items?.length ?? 0) : "—"}.</p>

<h2 id="totals">Totals</h2>
<div class="totals"><div><b>${items.length}</b>items in the matrix</div><div><b>${n(t.parityCases)}</b>comparison cases</div><div><b>${n(t.tests)}</b>tests in ${n(t.suites)} suites</div><div><b>${n(t.passed)}</b>passed</div><div><b>${t.failed}</b>failed</div><div><b>${mutants ? `${(mutants.score * 100).toFixed(0)} %` : "—"}</b>mutation score</div></div>
<table><thead><tr><th>Area</th><th class="num">Items</th>${["verified", "compared", "named", "untested", "failing"].map((s) => `<th class="num">${s}</th>`).join("")}</tr></thead><tbody>${AREAS.map(([key, title]) => { const rows = summary[key] ?? []; return `<tr><td>${title}</td><td class="num">${rows.length}</td>${["verified", "compared", "named", "untested", "failing"].map((s) => `<td class="num">${rows.filter((r) => r.status === s).length}</td>`).join("")}</tr>`; }).join("")}</tbody></table>

<h2 id="matrix">Traceability matrix</h2>
<p>Generated from the registries of the code: an item added to SpinoML without a comparison makes the gate test fail. "·" in the Fuzz column: fuzzing does not apply (an iterative or data-driven computation proven on the reference datasets).${matrix ? ` Matrix generated ${esc(String(matrix.generatedAt).slice(0, 10))}.` : ""}</p>
${matrixSection()}

<h2 id="errors">How close to the references</h2>
<p>Of ${n(hist.total)} numerical comparison cases, <b>${n(hist.exact)}</b> match the reference exactly. The others differ by the amounts below, relative to their tolerance (1e-12 relative for closed-form computations; wider, and justified per item, for iterative solvers that stop at a convergence criterion).</p>
${hist.svg}

<h2 id="statistics">Stochastic equivalence, coverage and calibration</h2>
${statisticsSection()}

<h2 id="mutation">Testing the tests (mutation runs)</h2>
${mutationSection()}

<h2 id="platforms">Same results everywhere</h2>
${platformSection()}

<h2 id="divergences">Documented divergences</h2>
${divergenceSection()}

<h2 id="cases">Every comparison case</h2>
${casesSection()}

<h2 id="environment">Environment</h2>
${environmentSection()}

<h2 id="reproduce">Reproduce this report</h2>
${reproduce}
</main></body></html>
`;
fs.writeFileSync(V("report.html"), html);
console.log(`validation/report.html: ${(html.length / 1024).toFixed(0)} KiB, ${items.length} items, ${records.length} cases; release criteria ${verdict}.`);

// ---------- replication kit: expected outputs (§7.3) ----------
const goldenDir = path.join(root, "tests/accuracy/golden");
const corpusDir = path.join(root, "tests/accuracy/corpus");
const manifest = readJson(path.join(corpusDir, "manifest.json"));
const statuses = Object.fromEntries(items.map((i) => [`${i.area}:${i.id}`, i.status]));
const replication = {
  format: "spinoml-replication",
  note: "Expected outputs of an accuracy run (Proving scientific accuracy §7.3), checked by `npm run accuracy:replicate`.",
  generatedAt: generated,
  appVersion: summary.appVersion,
  gitCommit: env.gitCommit ?? null,
  engineSha256: env.engineSha256 ?? null,
  corpus: manifest ? Object.fromEntries(Object.values(manifest.files).map((f) => [f.file, f.sha256])) : {},
  golden: fs.existsSync(goldenDir) ? Object.fromEntries(fs.readdirSync(goldenDir).filter((f) => f.endsWith(".json")).sort().map((f) => [f, sha256(fs.readFileSync(path.join(goldenDir, f)))])) : {},
  items: items.length,
  statuses,
  statusDigest: sha256(JSON.stringify(Object.entries(statuses).sort())),
  probeDigest: digests.length === 1 ? digests[0] : null,
  mutation: mutants ? { score: mutants.score, killed: mutants.killed, equivalent: mutants.equivalent } : null,
};
fs.writeFileSync(V("replication.json"), `${JSON.stringify(replication, null, 1)}\n`);
console.log(`validation/replication.json: engine ${String(replication.engineSha256).slice(0, 12)}…, ${Object.keys(replication.corpus).length} datasets, ${Object.keys(replication.golden).length} reference output files.`);

// ---------- PDF ----------
if (process.argv.includes("--pdf")) {
  const { chromium } = await import("@playwright/test");
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto(`file://${V("report.html")}`);
  await page.evaluate(() => document.querySelectorAll("details").forEach((d) => (d.open = true)));
  await page.pdf({ path: V("report.pdf"), format: "A4", margin: { top: "14mm", bottom: "14mm", left: "12mm", right: "12mm" }, printBackground: true, displayHeaderFooter: true, headerTemplate: "<span></span>", footerTemplate: `<div style="font-size:8px;width:100%;text-align:center;color:#888">SpinoML ${summary.appVersion} accuracy report · <span class="pageNumber"></span> / <span class="totalPages"></span></div>` });
  await browser.close();
  console.log("validation/report.pdf written.");
}
