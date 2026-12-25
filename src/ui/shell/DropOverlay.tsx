/**
 * Global drag-and-drop (UI plan U1.5): a file dropped anywhere (outside an element that takes
 * files itself) is routed to its page. The overlay shows while files are dragged over the window.
 */
import { useEffect, useState } from "preact/hooks";
import { openFile } from "./files";
import { t } from "../../i18n/translate";

const OWN_DROP = 'input[type="file"], [data-own-drop]';

export function DropOverlay() {
  const [active, setActive] = useState(false);
  useEffect(() => {
    let depth = 0;
    const hasFiles = (e: DragEvent) => !!e.dataTransfer && Array.from(e.dataTransfer.types).includes("Files");
    const ownTarget = (e: Event) => e.target instanceof Element && !!e.target.closest(OWN_DROP);
    const enter = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      depth++;
      setActive(true);
    };
    const leave = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      depth = Math.max(0, depth - 1);
      if (depth === 0) setActive(false);
    };
    const over = (e: DragEvent) => {
      if (hasFiles(e) && !ownTarget(e)) e.preventDefault();
    };
    const drop = (e: DragEvent) => {
      depth = 0;
      setActive(false);
      if (!hasFiles(e) || ownTarget(e)) return;
      e.preventDefault();
      const file = e.dataTransfer?.files[0];
      if (file) openFile(file);
    };
    window.addEventListener("dragenter", enter);
    window.addEventListener("dragleave", leave);
    window.addEventListener("dragover", over);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragenter", enter);
      window.removeEventListener("dragleave", leave);
      window.removeEventListener("dragover", over);
      window.removeEventListener("drop", drop);
    };
  }, []);
  if (!active) return null;
  return (
    <div class="drop-overlay" data-testid="drop-overlay" aria-hidden="true">
      <p>{t("shell.drop.overlay")}</p>
    </div>
  );
}
