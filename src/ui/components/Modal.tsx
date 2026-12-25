/**
 * Modal dialog: native <dialog> opened with showModal() (focus trap, Esc, inert background).
 * Esc or the close button call `onClose` unless `dismissable` is false (a required choice).
 */
import type { ComponentChildren } from "preact";
import { useLayoutEffect, useRef } from "preact/hooks";
import { t } from "../../i18n/translate";

export interface ModalProps {
  title: string;
  onClose?: () => void;
  dismissable?: boolean;
  testId?: string;
  children: ComponentChildren;
  actions?: ComponentChildren;
}

export function Modal({ title, onClose, dismissable = true, testId, children, actions }: ModalProps) {
  const ref = useRef<HTMLDialogElement>(null);
  // Layout effect: the dialog is modal (focus trapped, Escape closes it) from the moment it appears,
  // not one frame later (useEffect runs after paint).
  useLayoutEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (typeof d.showModal === "function" && !d.open) {
      try {
        d.showModal();
      } catch {
        d.setAttribute("open", "");
      }
    } else d.setAttribute("open", "");
    const onCancel = (e: Event) => {
      e.preventDefault();
      if (dismissable) onClose?.();
    };
    d.addEventListener("cancel", onCancel);
    return () => {
      d.removeEventListener("cancel", onCancel);
      if (d.open && typeof d.close === "function") d.close();
    };
  }, []);
  return (
    <dialog ref={ref} class="modal" aria-labelledby="modal-title" data-testid={testId}>
      <div class="modal-head">
        <h2 id="modal-title">{title}</h2>
        {dismissable && onClose ? (
          <button type="button" class="modal-close" aria-label={t("shell.toast.close")} onClick={onClose}>
            ×
          </button>
        ) : null}
      </div>
      <div class="modal-body">{children}</div>
      {actions ? <div class="modal-actions">{actions}</div> : null}
    </dialog>
  );
}
