/**
 * Add-action palette (Plan MVP Improvement M5.4): the action categories as a wrapping grid. A
 * category with one action adds it at once; one with several opens a dialog listing its actions.
 * Search and the recently used actions are kept.
 */
import { useState } from "preact/hooks";
import { getOperation, hasOperation } from "../../../pipeline/registry";
import { CATEGORIES } from "./categories";
import { addStep, recentOps } from "./state";
import { Modal } from "../../components/Modal";
import { t } from "../../../i18n/translate";

export function Palette({ onAdded }: { onAdded?: (stepId: string) => void }) {
  const [open, setOpen] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const add = (opId: string) => {
    const id = addStep(opId);
    setOpen(null);
    setQuery("");
    onAdded?.(id);
  };
  const q = query.trim().toLowerCase();
  const matches = q
    ? CATEGORIES.filter((c) => c.palette)
        .flatMap((c) => c.ops)
        .filter(hasOperation)
        .map(getOperation)
        .filter((op) => op.label.toLowerCase().includes(q) || op.doc.summary.toLowerCase().includes(q) || op.id.includes(q))
    : [];
  const item = (opId: string) => {
    const op = getOperation(opId);
    return (
      <li key={opId}>
        <button type="button" class="palette-op" data-testid={`sb-add-${opId}`} onClick={() => add(opId)}>
          <strong>{op.label}</strong>
          <span class="hint">{op.doc.summary}</span>
        </button>
      </li>
    );
  };
  const cat = CATEGORIES.find((c) => c.id === open);
  return (
    <section class="palette" aria-labelledby="sb-palette-title" data-testid="sb-palette">
      <h2 id="sb-palette-title">{t("sb.palette")}</h2>
      <input type="search" placeholder={t("sb.search")} aria-label={t("sb.search")} value={query} data-testid="sb-search" onInput={(e) => setQuery((e.currentTarget as HTMLInputElement).value)} />
      {q ? (
        <ul class="palette-list" data-testid="sb-search-results">
          {matches.length ? matches.map((op) => item(op.id)) : <li class="hint">{t("sb.noMatch")}</li>}
        </ul>
      ) : (
        <>
          {recentOps.value.length ? (
            <div class="palette-recent">
              <span class="hint">{t("sb.recent")}</span>
              {recentOps.value.filter(hasOperation).map((id) => (
                <button key={id} type="button" class="recent-chip" onClick={() => add(id)}>
                  {getOperation(id).label}
                </button>
              ))}
            </div>
          ) : null}
          <ul class="palette-grid" data-testid="sb-categories">
            {CATEGORIES.filter((c) => c.palette).map((c) => {
              const ops = c.ops.filter(hasOperation);
              const single = ops.length === 1;
              return (
                <li key={c.id}>
                  <button type="button" class="palette-cat" aria-haspopup={single ? undefined : "dialog"} data-testid={`sb-cat-${c.id}`} onClick={() => (single ? add(ops[0]!) : setOpen(c.id))}>
                    {t(c.labelKey)}
                    {single ? null : <span class="hint"> ({ops.length})</span>}
                  </button>
                </li>
              );
            })}
          </ul>
        </>
      )}
      {cat ? (
        <Modal title={t(cat.labelKey)} onClose={() => setOpen(null)} testId="sb-cat-dialog">
          <ul class="palette-list">{cat.ops.filter(hasOperation).map(item)}</ul>
        </Modal>
      ) : null}
    </section>
  );
}
