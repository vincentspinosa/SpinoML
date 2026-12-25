/** "One ZIP or one by one?" — asked each time several files are downloaded at once. */
import { Modal } from "../components/Modal";
import { pendingBundle } from "../download";
import { t } from "../../i18n/translate";

export function DownloadChoice() {
  const q = pendingBundle.value;
  if (!q) return null;
  return (
    <Modal
      title={t("dl.choice.title", { n: q.count })}
      testId="download-choice"
      onClose={() => q.answer(null)}
      actions={
        <>
          <button type="button" class="primary" data-testid="download-choice-zip" onClick={() => q.answer("zip")}>
            {t("dl.choice.zip")}
          </button>
          <button type="button" class="header-btn" data-testid="download-choice-separate" onClick={() => q.answer("separate")}>
            {t("dl.choice.separate", { n: q.count })}
          </button>
        </>
      }
    >
      <p class="hint">{t("dl.choice.help")}</p>
    </Modal>
  );
}
