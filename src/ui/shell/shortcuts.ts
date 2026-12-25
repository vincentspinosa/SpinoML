/**
 * Keyboard shortcuts (audit 1.4, UI plan U13):
 * - Ctrl/Cmd+Enter: the page's main action (Import → add to session, Prepare → run, Train → train,
 *   Predict → predict), only when its button is enabled — the page's own checks still apply.
 * - Ctrl/Cmd+Z, Ctrl/Cmd+Shift+Z (or Ctrl+Y): undo / redo in the script builder.
 * Safeguard: undo / redo and Ctrl/Cmd+Enter leave text editing alone — in a text field the browser's
 * own undo and new lines keep working.
 */
import { route, type RouteName } from "../router";
import { toast } from "../store/notifications";
import { redo, undo } from "../pages/prepare/state";

/** The main button of each page (Ctrl/Cmd+Enter). */
export const PRIMARY_ACTION: Partial<Record<RouteName, string>> = {
  import: "scan-dataset",
  prepare: "sb-run",
  train: "train-fit",
  train_config: "train-fit",
  predict: "predict-run",
};

const TEXT_INPUTS = new Set(["text", "search", "email", "url", "tel", "password", "number", ""]);

/** Is the focus where typing edits text (undo / redo belong to the field there)? */
export function isTextEditing(el: Element | null): boolean {
  if (!el) return false;
  if ((el as HTMLElement).isContentEditable) return true;
  const tag = el.tagName;
  if (tag === "TEXTAREA") return true;
  if (tag === "INPUT") return TEXT_INPUTS.has(((el as HTMLInputElement).getAttribute("type") ?? "").toLowerCase());
  return false;
}

/** Handle one key press; true when it was a shortcut (the browser's default is then prevented). */
export function handleShortcut(e: KeyboardEvent, doc: Document = document): boolean {
  if (e.altKey || !(e.ctrlKey || e.metaKey)) return false;
  const key = e.key.toLowerCase();
  const focus = doc.activeElement;
  const editing = isTextEditing(focus);
  if (key === "enter") {
    if (focus?.tagName === "TEXTAREA" || (focus as HTMLElement | null)?.isContentEditable) return false;
    const id = PRIMARY_ACTION[route.value.name];
    const btn = id ? doc.querySelector<HTMLButtonElement>(`[data-testid="${id}"]`) : null;
    if (!btn || btn.disabled) return false;
    btn.click();
    return true;
  }
  if ((key === "z" || key === "y") && !editing && route.value.name === "prepare") {
    if (key === "y" || e.shiftKey) redo();
    else undo();
    return true;
  }
  return false;
}

export function installShortcuts(target: Window = window): () => void {
  const onKey = (e: KeyboardEvent) => {
    if (handleShortcut(e, target.document)) e.preventDefault();
  };
  target.addEventListener("keydown", onKey);
  return () => target.removeEventListener("keydown", onKey);
}
