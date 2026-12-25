/**
 * Application shell (UI plan U1): header, current page, footer, information banner, toasts and
 * global drop.
 */
import { useEffect } from "preact/hooks";
import { route } from "../router";
import { Header } from "./Header";
import { Footer } from "./Footer";
import { CurrentPage } from "./Pages";
import { Toasts } from "./Toasts";
import { DropOverlay } from "./DropOverlay";
import { JobsPanel } from "../jobs/JobsPanel";
import { installCloseWarning, KeepNotice } from "./KeepNotice";
import { DownloadChoice } from "./DownloadChoice";
import { t } from "../../i18n/translate";
import { installShortcuts } from "./shortcuts";
import { InfoBanner } from "./InfoBanner";
import { initBanner } from "./banner";

export function App() {
  useEffect(() => initBanner(), []);
  useEffect(() => installShortcuts(window), []);
  useEffect(() => installCloseWarning(window), []);
  const r = route.value;
  return (
    <>
      <a class="skip-link" href="#main-content" onClick={(e) => {
        e.preventDefault();
        document.getElementById("main-content")?.focus();
      }}>
        {t("shell.skip")}
      </a>
      <Header />
      <main id="main-content" tabIndex={-1} class={r.name === "home" ? "main-landing" : "main-page"}>
        {r.notFound ? (
          <p class="hint notice-not-found" data-testid="route-not-found">
            {t("shell.notFound")}
          </p>
        ) : null}
        {!["home", "docs", "privacy", "mentions", "cookies"].includes(r.name) ? <KeepNotice /> : null}
        <CurrentPage />
      </main>
      <Footer />
      <InfoBanner />
      <JobsPanel />
      <Toasts />
      <DownloadChoice />
      <DropOverlay />
    </>
  );
}
