/**
 * The upload button at the top of Preprocessing, Train, Predict and Visualize Data. Every file
 * goes through the same type check: a file of another type is refused with a clear message.
 */
import { imageKind, readChartImage } from "../../../registry/images";
import { isZipBytes } from "../../../project/zip";
import { recognizeFile } from "../../../archive/recognize";
import type { ArchiveElement } from "../../../archive/archive";
import { formatOf, ArtifactTypeError } from "../../../registry/formats";
import type { CanonicalDataset } from "../../../dataset/types";
import { addDatasetsToSession } from "../../store/add-datasets";
import type { ElementType } from "../../../registry/formats";
import { readArtifact, TYPE_LABEL, TYPE_OF_FORMAT, type ArtifactFormat } from "../../../registry/formats";
import type { ImportedItem } from "../../../registry/navigate";
import { readBytes } from "../../download";
import { toast } from "../../store/notifications";
import { t } from "../../../i18n/translate";

export interface ArtifactImportProps {
  accepted: readonly ElementType[];
  /** Label of the file button ("Upload Script (JSON)", "Upload JSON"…). */
  fileLabel: string;
  /** File types offered by the picker. */
  accept?: string;
  onImport(items: ImportedItem[], from: { kind: "file"; name: string }): void | Promise<void>;
  testId?: string;
  /** What the button accepts, in words (default: the accepted types); null: the button alone. */
  note?: string | null;
  /** Add that SpinoML's ZIP downloads are accepted too (default: yes). */
  zipNote?: boolean;
  /**
   * Only these formats, as one JSON file (no ZIP, no image); anything else is refused with
   * `wrongFile`. `accepted` is then not used.
   */
  formats?: readonly ArtifactFormat[];
  wrongFile?: string;
  /** Several files may be chosen: each is opened in turn (one file's error does not stop the others). */
  multiple?: boolean;
}

const isDataset = (v: unknown): v is CanonicalDataset => !!v && typeof v === "object" && Array.isArray((v as CanonicalDataset).columns) && Array.isArray((v as CanonicalDataset).rowIds) && typeof (v as CanonicalDataset).fingerprint === "string";

/** What an entry holds: its importable files and its datasets, its references' too (main elements). */
interface EntryContents {
  items: ImportedItem[];
  datasets: Array<{ name: string; dataset: CanonicalDataset }>;
}

function addSlot(out: EntryContents, name: string, v: unknown): void {
  if (isDataset(v)) out.datasets.push({ name, dataset: v });
  else {
    const f = formatOf(v);
    if (f) out.items.push({ format: f, value: v });
  }
}

/**
 * One entry from a ZIP (or a JSON of elements): the single element no other one references,
 * then the elements it references.
 */
export function entryFromElements(elements: readonly ArchiveElement[], accepted: readonly ElementType[]): EntryContents {
  const referenced = new Set(elements.flatMap((e) => Object.values(e.refs ?? {}).flat()));
  const roots = elements.filter((e) => !referenced.has(e.uid));
  if (roots.length !== 1) throw new Error(t("ai.zipMany", { n: roots.length }));
  const root = roots[0]!;
  if (!accepted.includes(root.type)) throw new ArtifactTypeError(`This file holds a ${TYPE_LABEL[root.type]}, not a ${accepted.map((a) => TYPE_LABEL[a]).join(" or ")}.`);
  const out: EntryContents = { items: [], datasets: [] };
  // The entry's parts this view can show (a prediction run's configuration, not its report), and its datasets.
  for (const e of [root, ...elements.filter((x) => x !== root && (x.type === "dataset" || accepted.includes(x.type)))]) for (const v of Object.values(e.slots)) addSlot(out, e.name ?? e.title, v);
  return out;
}

/** Datasets join the session; the rest goes to the page (nothing to do when there is nothing else). */
async function deliver(c: EntryContents, go: (items: ImportedItem[]) => void | Promise<void>): Promise<void> {
  const added = c.datasets.length ? await addDatasetsToSession(c.datasets) : [];
  if (c.items.length) await go(c.items);
  else if (c.datasets.length) toast(t("ai.datasetsAdded", { n: added.length, skipped: c.datasets.length - added.length }), "success");
  else throw new Error("Nothing to import in this element.");
}

const ALL_TYPES = [...new Set(Object.values(TYPE_OF_FORMAT))];

/** One JSON file of one of these formats, else `wrong`. */
export function onlyFormats(b: Uint8Array, formats: readonly ArtifactFormat[], wrong: string): ImportedItem[] {
  if (isZipBytes(b) || imageKind(b)) throw new Error(wrong);
  let items: ImportedItem[];
  try {
    items = readArtifact(new TextDecoder().decode(b), ALL_TYPES).items;
  } catch {
    throw new Error(wrong);
  }
  const kept = items.filter((x) => formats.includes(x.format as ArtifactFormat));
  if (!kept.length) throw new Error(wrong);
  return kept;
}

export function ArtifactImport({ accepted, fileLabel, accept = ".json,.zip,application/json,application/zip", onImport, testId = "artifact-import", note, zipNote = true, formats, wrongFile, multiple = false }: ArtifactImportProps) {
  const run = (p: Promise<void> | void) => void Promise.resolve(p).catch((err) => toast((err as Error).message, "error"));
  return (
    <span class="artifact-import" data-testid={testId}>
      <label class="header-btn file-btn">
        {fileLabel}
        <input
          type="file"
          accept={accept}
          hidden
          data-testid={`${testId}-file`}
          multiple={multiple}
          onChange={(e) => {
            const input = e.currentTarget as HTMLInputElement;
            const files = [...(input.files ?? [])];
            input.value = "";
            if (multiple && formats && files.length > 1) {
              // One file after another; a bad file says so and the next ones are still opened.
              void (async () => {
                for (const f of files) {
                  try {
                    await onImport(onlyFormats(await readBytes(f), formats, wrongFile ?? t("ai.wrongFile")), { kind: "file", name: f.name });
                  } catch (err) {
                    toast(`${f.name}: ${(err as Error).message}`, "error");
                  }
                }
              })();
              return;
            }
            const f = files[0];
            if (!f) return;
            run(
              readBytes(f).then(async (b) => {
                const from = { kind: "file" as const, name: f.name };
                // Plots also come as images exported by SpinoML (D15–D16).
                if (accepted.includes("plot") && imageKind(b)) return onImport([{ format: "spinoml-chart", value: readChartImage(b) }], from);
                if (formats) return onImport(onlyFormats(b, formats, wrongFile ?? t("ai.wrongFile")), from);
                // One entry: a ZIP, or a JSON of elements.
                const head = new TextDecoder().decode(b.subarray(0, 200));
                if (isZipBytes(b) || head.includes('"spinoml-history')) {
                  const r = await recognizeFile(f.name, b);
                  const els = r.kind === "archive" ? r.contents.elements : r.kind === "elements" ? r.elements : null;
                  if (els && els.length) return deliver(entryFromElements(els, accepted), (items) => onImport(items, from));
                  if (isZipBytes(b)) throw new Error(r.kind === "unknown" ? r.reason : t("ai.zipNotEntry"));
                }
                const r = readArtifact(new TextDecoder().decode(b), accepted);
                return onImport(r.items, from);
              }),
            );
          }}
        />
      </label>
      {note === null ? null : (
        <span class="hint artifact-import-note" data-testid={`${testId}-note`}>
          {note ?? t("ai.accepts", { types: accepted.map((a) => TYPE_LABEL[a]).join(", ") })}
          {zipNote ? ` ${t("ai.zipNote")}` : null}
        </span>
      )}
    </span>
  );
}
