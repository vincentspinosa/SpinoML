/**
 * Start panel under the landing hero (UI plan U1.3): open a file (drop or pick) and the engine
 * status line. Resume / Open project and recent items join with persistence (U2).
 */
import { useRef } from "preact/hooks";
import { openFile } from "./files";
import { wasm } from "../store";
import { engineIdentity } from "../../engine/load";
import { t } from "../../i18n/translate";

export function StartPanel() {
  const input = useRef<HTMLInputElement>(null);
  const w = wasm.value;
  return (
    <section class="start-panel" aria-label={t("start.label")} data-testid="start-panel">
      <div
        class="start-drop"
        data-own-drop
        data-testid="start-drop"
        role="button"
        tabIndex={0}
        onClick={() => input.current?.click()}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            input.current?.click();
          }
        }}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          const f = e.dataTransfer?.files[0];
          if (f) openFile(f);
        }}
      >
        <strong>{t("start.drop.title")}</strong>
        <span>{t("start.drop.body")}</span>
        <input
          ref={input}
          type="file"
          hidden
          accept=".csv,.tsv,.txt,.spinoml,.json,.zip,text/csv,text/plain,application/json,application/zip"
          data-testid="start-file"
          onChange={(e) => {
            const f = (e.currentTarget as HTMLInputElement).files?.[0];
            if (f) openFile(f);
            (e.currentTarget as HTMLInputElement).value = "";
          }}
        />
      </div>
      <p class={`start-engine ${w ? (w.ok ? "status-ok" : "status-err") : "hint"}`} data-testid="start-engine">
        {!w ? t("wasm.initializing") : w.ok ? t("wasm.ok", { identity: engineIdentity(w.exports) }) : t("start.engine.blocked")}
      </p>
    </section>
  );
}
