/**
 * Blocked computation page (audit 1.5): why, in one line, the causes with their known fixes, and
 * Retry (WebAssembly can be enabled, or a policy lifted, without reloading).
 */
import { knownFixForCause } from "../../app/wasm-gate";
import { engineRetrying, retryEngine } from "../store/engine";
import { toast } from "../store/notifications";
import { wasm } from "../store";
import { t } from "../../i18n/translate";

export function EngineGate({ causes }: { causes: string[] }) {
  const first = causes[0] ?? "";
  const fix = first ? knownFixForCause(first) : null;
  return (
    <section class="panel-blocked page" data-testid="wasm-gate">
      <h1 class="status-err">{t("wasm.blocked.title")}</h1>
      <p data-testid="wasm-why">{t("wasm.gate.why", { cause: first || t("wasm.gate.unknown") })}</p>
      {fix ? (
        <p class="hint" data-testid="wasm-fix">
          {t("wasm.fix.label")}: {fix}
        </p>
      ) : null}
      <p>
        <button
          type="button"
          class="primary"
          data-testid="wasm-retry"
          disabled={engineRetrying.value}
          onClick={() =>
            void retryEngine().then(() => {
              const w = wasm.value;
              if (w && w.ok) toast(t("wasm.gate.started"), "success");
              else toast(t("wasm.gate.stillBlocked"), "error");
            })
          }
        >
          {engineRetrying.value ? t("wasm.gate.retrying") : t("wasm.gate.retry")}
        </button>
      </p>
      <p class="hint">{t("wasm.blocked.body")}</p>
      {causes.length > 1 ? (
        <>
          <h2>{t("wasm.blocked.causes")}</h2>
          <ul data-testid="wasm-causes">
            {causes.map((c) => (
              <li key={c} data-testid="wasm-cause">
                {c}
                {knownFixForCause(c) ? <p class="hint">{t("wasm.fix.label")}: {knownFixForCause(c)}</p> : null}
              </li>
            ))}
          </ul>
        </>
      ) : null}
      <p class="hint">{t("wasm.blocked.landingOk")}</p>
    </section>
  );
}
