/**
 * Open a file anywhere in the app (UI plan U1.5): route it by type to the page that handles it.
 * CSV-like files go to Import, model files to Train. Project files arrive with U2.
 */
import { signal } from "@preact/signals";
import { navigate, type RouteName } from "../router";
import { toast } from "../store/notifications";
import { t } from "../../i18n/translate";
import { isZipBytes } from "../../project/zip";
import { readBytes } from "../download";

export type FileKind = "table" | "model" | "project" | "unknown";

export function kindOfFile(name: string): FileKind {
  const n = name.toLowerCase();
  if (/\.(csv|tsv|tab|txt)$/.test(n)) return "table";
  if (/\.zip$/.test(n)) return "project";
  // .spinoml is a project ZIP or a model JSON: `openFile` sniffs the bytes.
  if (/\.(spinoml|json)$/.test(n)) return "model";
  return "unknown";
}

/** A file waiting for its page to mount, with the `data-testid` of the input that takes it. */
export const pendingFile = signal<{ route: RouteName; inputTestId: string; file: File } | null>(null);

const TARGET: Record<"table" | "model", { route: RouteName; input: string }> = {
  table: { route: "import", input: "csv-file" },
  model: { route: "predict", input: "predict-model-file" },
};

export async function openFile(file: File): Promise<void> {
  let kind = kindOfFile(file.name);
  if (kind === "model" && /\.spinoml$/i.test(file.name)) {
    const head = await readBytes(file.slice(0, 4));
    if (isZipBytes(head)) kind = "project";
  }
  if (kind === "project" || kind === "unknown") {
    toast(t("shell.drop.unsupported", { name: file.name }), "warning");
    return;
  }
  const target = TARGET[kind];
  pendingFile.value = { route: target.route, inputTestId: target.input, file };
  navigate(target.route);
}

/** Called by a page island after it renders: give it the pending file if it is for this page. */
export function deliverPendingFile(route: RouteName, root: HTMLElement): void {
  const p = pendingFile.value;
  if (!p || p.route !== route) return;
  const input = root.querySelector<HTMLInputElement>(`[data-testid="${p.inputTestId}"]`);
  if (!input) return;
  pendingFile.value = null;
  if (typeof DataTransfer === "undefined") {
    toast(t("shell.drop.manual", { name: p.file.name }), "warning");
    return;
  }
  const dt = new DataTransfer();
  dt.items.add(p.file);
  input.files = dt.files;
  input.dispatchEvent(new Event("change", { bubbles: true }));
  toast(t("shell.drop.opened", { name: p.file.name }), "success");
}
