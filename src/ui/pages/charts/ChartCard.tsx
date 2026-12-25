/**
 * One chart card (UI plan U11.2–U11.5): kind, data source, columns, group, facet, options, export
 * settings; auto-redraw (debounced) or "Draw" for heavy charts; click a point → its rows.
 */
import { markLatestDownloaded } from "../../download-record";
import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { getChart, type ChartContext } from "../../../charts/registry";
import { JOURNAL_WIDTH_MM } from "../../../charts/export";
import { ChartView } from "../../components/ChartView";
import { ParamForm } from "../../components/ParamForm";
import { DataTable } from "../../components/DataTable";
import { toast } from "../../store/notifications";
import { normalizeValues, paramDefaults, plotDefaultKey, softwareValues, validValues } from "../../../remembered/store";
import { ResetToDefault } from "../../components/ResetToDefault";
import { chartDocHref } from "../docs/reference";
import { workspace } from "../../store/workspace";
import { wasmExports } from "../../store";
import { trainedModels } from "../train/state";
import { cardOptions, contextFor, drawCard, duplicateCard, kindsFor, manualReason, recordDrawnPlot, redrawsByItself, moveCard, removeCard, sourceDataset, updateCard, type ChartCardSpec, type ChartSource, type Drawn, canFacet } from "./state";
import { copyPng, documentOf, downloadCsv, downloadPdf, downloadPng, downloadSvg } from "./exports";
import { attachModel, defaultKind, importedOutputs, markPlotShown, openedCards, outputsChartBlock, plotSaveSkipped, recordPlotExport, savePlot } from "./state";
import { getSlot } from "../../../registry/store";
import { parseModelFile, type SpinomlModelFile } from "../../../models/bundle";
import { t } from "../../../i18n/translate";

export interface CardDraw {
  card: ChartCardSpec;
  drawn: Drawn | null;
  ctx: ChartContext | null;
}

const isNumeric = (ty: string) => ty === "Integer" || ty === "Float" || ty === "Boolean";
const isGroup = (ty: string) => ty === "Categorical" || ty === "Text" || ty === "Boolean" || ty === "Integer";

export function ChartCard({ card, index, count, onDrawn }: { card: ChartCardSpec; index: number; count: number; onDrawn(d: CardDraw): void }) {
  const ctx = useMemo(() => contextFor(card), [card.source, workspace.value, trainedModels.value, importedOutputs.value, wasmExports()]);
  const spec = getChart(card.kind);
  const ds = ctx?.dataset ?? sourceDataset(card.source);
  const reason = manualReason(card, ctx);
  const [drawn, setDrawn] = useState<Drawn | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [picked, setPicked] = useState<string[] | null>(null);
  const [view, setView] = useState<"basic" | "full">("basic");
  const gen = useRef(0);
  const key = JSON.stringify([card.kind, card.source, importedOutputs.value.find((o) => card.source.type === "outputs" && o.key === card.source.key)?.model ? 1 : 0, card.columns, card.groupBy, card.facetBy, card.options, ds?.fingerprint ?? null, !!card.redraw]);
  const [imgFormat, setImgFormat] = useState<"png" | "svg" | "pdf">("png");

  const draw = (opened = false) => {
    if (!ctx) {
      setError(t("ch.noSource"));
      return;
    }
    const g = ++gen.current;
    setBusy(true);
    setError(null);
    void drawCard(card, ctx)
      .then((d) => {
        if (g !== gen.current) return;
        setDrawn(d);
        setPicked(null);
        onDrawn({ card, drawn: d, ctx });
        // Redraw off: a displayed plot is saved to the session (plot and main element) unless unchanged;
        // one just opened from the session is already there.
        if (opened) markPlotShown(card, documentOf(card, ctx));
        else if (!card.redraw) void recordDrawnPlot(card, documentOf(card, ctx)).catch((err) => toast((err as Error).message, "error"));
      })
      .catch((err) => g === gen.current && (setDrawn(null), setError((err as Error).message), onDrawn({ card, drawn: null, ctx })))
      .finally(() => g === gen.current && setBusy(false));
  };

  // Opened from a file: displayed once, right away.
  useEffect(() => {
    if (!ctx || !openedCards.has(card.id)) return;
    openedCards.delete(card.id);
    draw(true);
  }, [!!ctx]);

  // "Redraw after each change" on: debounced redraw; heavy charts wait for Display Plot.
  useEffect(() => {
    if (!redrawsByItself(card, ctx)) return;
    const tm = setTimeout(draw, 300);
    return () => clearTimeout(tm);
  }, [key, !!ctx]);

  const cols = ds?.columns ?? [];
  const want = spec.inputs.columns;
  const colChoices = want ? cols.filter((c) => !want.numeric || isNumeric(c.meta.storedType)) : [];
  const groupChoices = cols.filter((c) => isGroup(c.meta.storedType));
  const sources: Array<{ value: string; label: string; src: ChartSource }> = [
    ...workspace.value.order.map((id) => ({ value: `d:${id}`, label: workspace.value.datasets.get(id)!.name, src: { type: "dataset" as const, id, version: null } })),
    ...trainedModels.value.map((m) => ({ value: `m:${m.id}`, label: t("ch.model", { label: m.label }), src: { type: "run" as const, modelId: m.id } })),
    ...importedOutputs.value.map((o) => ({ value: `o:${o.key}`, label: t("ch.outputs", { label: o.label }), src: { type: "outputs" as const, key: o.key } })),
  ];
  const srcValue = card.source.type === "dataset" ? `d:${card.source.id}` : card.source.type === "run" ? `m:${card.source.modelId}` : `o:${card.source.key}`;
  const kinds = kindsFor(card.source);
  const setSlot = (i: number, v: string) => {
    const next = [...card.columns];
    next[i] = v;
    updateCard(card.id, { columns: next.filter(Boolean) });
  };
  const run = (fn: () => Promise<void> | void) => void Promise.resolve().then(fn).catch((err) => toast((err as Error).message, "error"));
  const pickedRow = picked?.[0] ?? null;

  return (
    <article class="chart-card" data-testid={`chart-card-${index}`} aria-label={card.title || spec.label}>
      <header class="chart-card-head">
        <input type="text" class="chart-title" placeholder={spec.label} aria-label={t("ch.title")} value={card.title} onInput={(e) => updateCard(card.id, { title: (e.currentTarget as HTMLInputElement).value })} />
        <span class="chart-card-actions">
          <button type="button" class="icon-btn" aria-label={t("ch.up")} disabled={index === 0} onClick={() => moveCard(card.id, -1)}>
            ↑
          </button>
          <button type="button" class="icon-btn" aria-label={t("ch.down")} disabled={index === count - 1} onClick={() => moveCard(card.id, 1)}>
            ↓
          </button>
          <button type="button" class="icon-btn" aria-label={t("ch.duplicate")} title={t("ch.duplicate")} data-testid={`chart-dup-${index}`} onClick={() => duplicateCard(card.id)}>
            ⧉
          </button>
          <button type="button" class="icon-btn danger" aria-label={t("ch.remove")} title={t("ch.remove")} data-testid={`chart-remove-${index}`} onClick={() => removeCard(card.id)}>
            ✕
          </button>
        </span>
      </header>
      <div class="chart-card-body">
        <div class="chart-controls">
          <label class="field">
            <span>{t("ch.source")}</span>
            <select
              value={srcValue}
              data-testid={`chart-source-${index}`}
              onChange={(e) => {
                const s = sources.find((x) => x.value === (e.currentTarget as HTMLSelectElement).value);
                if (!s) return;
                const ks = kindsFor(s.src);
                updateCard(card.id, { source: s.src, ...(ks.some((k) => k.kind === card.kind) ? {} : { kind: defaultKind(s.src), columns: [], options: {} }) });
              }}
            >
              {sources.map((s) => (
                <option key={s.value} value={s.value}>
                  {s.label}
                </option>
              ))}
            </select>
          </label>
          <label class="field">
            <span>{t("ch.kind")}</span>
            <select value={card.kind} data-testid={`chart-kind-${index}`} onChange={(e) => updateCard(card.id, { kind: (e.currentTarget as HTMLSelectElement).value, columns: [], groupBy: null, options: {} })}>
              {kinds.map((k) => (
                <option key={k.kind} value={k.kind}>
                  {k.label}
                </option>
              ))}
            </select>
          </label>
          <p class="hint">
            {spec.doc}{" "}
            <a href={chartDocHref(card.kind)} data-testid={`chart-docs-${index}`}>
              {t("docs.more")}
            </a>
          </p>
          {want ? (
            want.max <= 4 ? (
              Array.from({ length: want.max }, (_, i) => (
                <label key={i} class="field">
                  <span>{i < want.min ? t("ch.column", { n: i + 1 }) : t("ch.columnOptional", { n: i + 1 })}</span>
                  <select value={card.columns[i] ?? ""} data-testid={`chart-col-${index}-${i}`} onChange={(e) => setSlot(i, (e.currentTarget as HTMLSelectElement).value)}>
                    <option value="">{i < want.min ? t("auto.choose") : "—"}</option>
                    {colChoices.map((c) => (
                      <option key={c.meta.id} value={c.meta.name}>
                        {c.meta.name}
                      </option>
                    ))}
                  </select>
                </label>
              ))
            ) : (
              <fieldset class="chart-cols" data-testid={`chart-cols-${index}`}>
                <legend>{t("ch.columns", { min: want.min })}</legend>
                {colChoices.map((c) => (
                  <label key={c.meta.id} class="param-check">
                    <input
                      type="checkbox"
                      checked={card.columns.includes(c.meta.name)}
                      onChange={() => updateCard(card.id, { columns: card.columns.includes(c.meta.name) ? card.columns.filter((x) => x !== c.meta.name) : [...card.columns, c.meta.name] })}
                    />
                    {c.meta.name}
                  </label>
                ))}
              </fieldset>
            )
          ) : null}
          {spec.inputs.groupBy ? (
            <label class="field">
              <span>{t("ch.groupBy")}</span>
              <select value={card.groupBy ?? ""} data-testid={`chart-group-${index}`} onChange={(e) => updateCard(card.id, { groupBy: (e.currentTarget as HTMLSelectElement).value || null })}>
                <option value="">{t("ch.none")}</option>
                {groupChoices.map((c) => (
                  <option key={c.meta.id} value={c.meta.name}>
                    {c.meta.name}
                  </option>
                ))}
              </select>
            </label>
          ) : null}
          {canFacet(card) ? (
            <label class="field">
              <span>{t("ch.facetBy")}</span>
              <select value={card.facetBy ?? ""} data-testid={`chart-facet-${index}`} onChange={(e) => updateCard(card.id, { facetBy: (e.currentTarget as HTMLSelectElement).value || null })}>
                <option value="">{t("ch.none")}</option>
                {groupChoices.map((c) => (
                  <option key={c.meta.id} value={c.meta.name}>
                    {c.meta.name}
                  </option>
                ))}
              </select>
            </label>
          ) : null}
          {spec.options.length ? <ResetToDefault defaultsKey={plotDefaultKey(card.kind)} form={normalizeValues(cardOptions(card), spec.options)} software={softwareValues(spec.options)} onApply={(v) => updateCard(card.id, { options: { ...card.options, ...validValues(v, spec.options) } })} testId={`chart-defaults-${index}`} /> : null}
          {spec.options.length ? (
            <details class="chart-options">
              <summary>{t("ch.options")}</summary>
              <ParamForm specs={spec.options} values={card.options} onChange={(v) => updateCard(card.id, { options: v })} personalDefaults={paramDefaults(plotDefaultKey(card.kind), spec.options)} docsHref={chartDocHref(card.kind)} columns={cols.map((c) => ({ id: c.meta.name, name: c.meta.name }))} view={view} onViewChange={setView} testId={`chart-opts-${index}`} />
            </details>
          ) : null}
          <details class="chart-options">
            <summary>{t("ch.exportSettings")}</summary>
            <label class="field">
              <span>{t("ch.width")}</span>
              <select value={String(card.export.widthMm)} onChange={(e) => updateCard(card.id, { export: { ...card.export, widthMm: Number((e.currentTarget as HTMLSelectElement).value) } })}>
                <option value={String(JOURNAL_WIDTH_MM.single)}>{t("ch.width.single", { mm: JOURNAL_WIDTH_MM.single })}</option>
                <option value={String(JOURNAL_WIDTH_MM.oneAndHalf)}>{t("ch.width.oneHalf", { mm: JOURNAL_WIDTH_MM.oneAndHalf })}</option>
                <option value={String(JOURNAL_WIDTH_MM.double)}>{t("ch.width.double", { mm: JOURNAL_WIDTH_MM.double })}</option>
              </select>
            </label>
            <label>
              {t("ch.height")} <input type="number" min={30} max={250} class="narrow" value={card.export.heightMm} onChange={(e) => updateCard(card.id, { export: { ...card.export, heightMm: Math.min(250, Math.max(30, Number((e.currentTarget as HTMLInputElement).value) || 70)) } })} /> mm
            </label>
            <label>
              {t("ch.font")} <input type="number" min={6} max={16} class="narrow" value={card.export.fontSize} onChange={(e) => updateCard(card.id, { export: { ...card.export, fontSize: Math.min(16, Math.max(6, Number((e.currentTarget as HTMLInputElement).value) || 9)) } })} /> pt
            </label>
            <label class="field">
              <span>{t("ch.dpi")}</span>
              <select value={String(Math.round(card.export.scale * 96))} data-testid={`chart-dpi-${index}`} onChange={(e) => updateCard(card.id, { export: { ...card.export, scale: Number((e.currentTarget as HTMLSelectElement).value) / 96 } })}>
                {[150, 300, 600].map((d) => (
                  <option key={d} value={String(d)}>
                    {d} dpi
                  </option>
                ))}
                {![150, 300, 600].includes(Math.round(card.export.scale * 96)) ? <option value={String(Math.round(card.export.scale * 96))}>{Math.round(card.export.scale * 96)} dpi</option> : null}
              </select>
            </label>
          </details>
          <label class="param-check">
            <input type="checkbox" checked={!!card.redraw} data-testid={`chart-redraw-${index}`} onChange={(e) => updateCard(card.id, { redraw: (e.currentTarget as HTMLInputElement).checked })} />
            {t("ch.redraw")}
          </label>
          {card.redraw && reason ? <p class="hint">{reason}</p> : null}
          <button type="button" class="primary" disabled={busy || !ctx} data-testid={`chart-draw-${index}`} onClick={() => draw()}>
            {t("ch.display")}
          </button>
        </div>
        <div class="chart-area">
          {busy ? <p class="hint" role="status">{t("ch.drawing")}</p> : null}
          {error ? (
            <p class="status-warn" data-testid={`chart-error-${index}`}>
              {error}
            </p>
          ) : null}
          {outputsChartBlock(card) ? <AttachModel card={card} index={index} /> : null}
          {drawn ? (
            <>
              <ChartView
                option={drawn.option}
                label={card.title || spec.label}
                heightRem={22}
                testId={`chart-view-${index}`}
                onPick={
                  spec.rowsAt && drawn.data
                    ? (p) => {
                        try {
                          setPicked(spec.rowsAt!(drawn.data, p, ctx!));
                        } catch {
                          setPicked([]);
                        }
                      }
                    : undefined
                }
              />
              {drawn.warnings.map((w) => (
                <p key={w} class="hint">
                  {w}
                </p>
              ))}
              {spec.rowsAt ? <p class="hint">{t("tp.chartClick")}</p> : null}
              <div class="export-buttons" data-testid={`chart-exports-${index}`}>
                <button type="button" class="header-btn" data-testid={`chart-csv-${index}`} onClick={() => run(() => downloadCsv(card, drawn.option))}>
                  {t("ch.exp.csv")}
                </button>
                <select value={imgFormat} aria-label={t("ch.format")} data-testid={`chart-format-${index}`} onChange={(e) => setImgFormat((e.currentTarget as HTMLSelectElement).value as "png" | "svg" | "pdf")}>
                  <option value="png">PNG</option>
                  <option value="svg">SVG</option>
                  <option value="pdf">PDF</option>
                </select>
                <button
                  type="button"
                  class="header-btn"
                  data-testid={`chart-download-${index}`}
                  onClick={() =>
                    run(async () => {
                      await (imgFormat === "svg" ? downloadSvg : imgFormat === "pdf" ? downloadPdf : downloadPng)(card, drawn.option, ctx);
                      await recordPlotExport(card, documentOf(card, ctx));
                      markLatestDownloaded("plot", "visualization");
                    })
                  }
                >
                  {t("ch.download")}
                </button>
                <button type="button" class="header-btn" onClick={() => run(async () => {
                  await copyPng(card, drawn.option, ctx);
                  toast(t("ch.copied"), "success");
                })}>
                  {t("ch.copy")}
                </button>
              </div>
            </>
          ) : null}
          {picked && ds ? (
            <div class="picked-rows" data-testid={`chart-picked-${index}`}>
              <p>
                <strong>{t("tp.pickedRows", { n: picked.length })}</strong> {picked.slice(0, 8).join(", ")}
                {picked.length > 8 ? "…" : ""}
              </p>
              {pickedRow ? <DataTable dataset={ds} exports={wasmExports()} selectedRowId={pickedRow} viewportRem={12} testId={`chart-table-${index}`} /> : null}
            </div>
          ) : null}
        </div>
      </div>
    </article>
  );
}

/** A chart that reads the fitted model, on imported outputs: bring the training's model. */
function AttachModel({ card, index }: { card: ChartCardSpec; index: number }) {
  const key = card.source.type === "outputs" ? card.source.key : "";
  const o = importedOutputs.value.find((x) => x.key === key);
  if (!o) return null;
  const fail = (err: unknown) => toast((err as Error).message, "error");
  return (
    <div class="chart-attach-model" data-testid={`chart-attach-model-${index}`}>
      {o.recordId ? (
        <button
          type="button"
          class="header-btn"
          data-testid={`chart-attach-history-${index}`}
          onClick={() =>
            void getSlot<SpinomlModelFile | undefined>(o.recordId!, "model")
              .then((m) => {
                if (!m) throw new Error("This element has no model (only its outputs).");
                attachModel(key, m);
                toast(t("ch.modelAttached"), "success");
              })
              .catch(fail)
          }
        >
          {t("ch.attachFromSession")}
        </button>
      ) : null}
      <label class="header-btn file-btn">
        {t("ch.attachFile")}
        <input
          type="file"
          accept=".json,.spinoml,application/json"
          hidden
          data-testid={`chart-attach-file-${index}`}
          onChange={(e) => {
            const input = e.currentTarget as HTMLInputElement;
            const f = input.files?.[0];
            input.value = "";
            if (!f) return;
            void f
              .text()
              .then((text) => parseModelFile(text))
              .then((m) => {
                if (m.manifest.algorithmId !== o.outputs.algorithmId) throw new Error(`This model is a ${m.manifest.algorithmId}; these outputs come from a ${o.outputs.algorithmId}.`);
                attachModel(key, m);
                toast(t("ch.modelAttached"), "success");
              })
              .catch(fail);
          }}
        />
      </label>
    </div>
  );
}
