/**
 * Information banner [D23]: sticky at the bottom of the viewport, no cookies, work kept only on
 * this device. It does not trap focus; the page gets bottom padding while it is shown, so it
 * never covers buttons at the bottom of a page.
 */
import { useEffect } from "preact/hooks";
import { bannerVisible, dismissBanner } from "./banner";
import { hrefOf } from "../router";
import { t } from "../../i18n/translate";

export function InfoBanner() {
  const shown = bannerVisible.value;
  useEffect(() => {
    document.body.classList.toggle("has-info-banner", shown);
    return () => document.body.classList.remove("has-info-banner");
  }, [shown]);
  if (!shown) return null;
  return (
    <div class="info-banner" role="region" aria-label={t("banner.label")} data-testid="info-banner">
      <p>
        {t("banner.text")} <a href={hrefOf("cookies")}>{t("legal.cookies.title")}</a>
      </p>
      <button type="button" class="info-banner-close" aria-label={t("banner.dismiss")} data-testid="info-banner-dismiss" onClick={dismissBanner}>
        ×
      </button>
    </div>
  );
}
