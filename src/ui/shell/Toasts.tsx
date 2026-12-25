/** Toast region (UI plan U1.6): polite live region, errors stay until closed. */
import { dismissToast, toasts } from "../store/notifications";
import { t } from "../../i18n/translate";

export function Toasts() {
  const list = toasts.value;
  return (
    <div class="toasts" role="status" aria-live="polite" data-testid="toasts">
      {list.map((n) => (
        <div key={n.id} class={`toast toast-${n.kind}`} data-testid={`toast-${n.kind}`}>
          <span class="toast-message">{n.message}</span>
          {n.action ? (
            <button
              type="button"
              class="toast-action"
              onClick={() => {
                n.action!.run();
                dismissToast(n.id);
              }}
            >
              {n.action.label}
            </button>
          ) : null}
          <button type="button" class="toast-close" aria-label={t("shell.toast.close")} onClick={() => dismissToast(n.id)}>
            ×
          </button>
        </div>
      ))}
    </div>
  );
}
