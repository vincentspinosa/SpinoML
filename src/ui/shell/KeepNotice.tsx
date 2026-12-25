/**
 * Nothing is kept after the tab closes: one permanent line on the working pages says so (with the
 * number of created elements not downloaded yet), and closing the tab asks for confirmation while
 * some are not downloaded. Browsers show their own text in that dialog, so the app's sentence is
 * the line on the page.
 */
import { notDownloaded } from "../../registry/store";
import { t } from "../../i18n/translate";

export function installCloseWarning(win: Window): () => void {
  const onBeforeUnload = (e: BeforeUnloadEvent) => {
    if (!notDownloaded.value.length) return;
    e.preventDefault();
    e.returnValue = t("keep.closeWarning");
    return t("keep.closeWarning");
  };
  win.addEventListener("beforeunload", onBeforeUnload);
  return () => win.removeEventListener("beforeunload", onBeforeUnload);
}

export function KeepNotice() {
  const n = notDownloaded.value.length;
  return (
    <p class="keep-notice hint" role="note" data-testid="keep-notice">
      {t("keep.notice")}
      {n ? (
        <>
          {" "}
          <strong data-testid="keep-pending">{t("keep.pending", { n })}</strong>
        </>
      ) : null}
    </p>
  );
}
