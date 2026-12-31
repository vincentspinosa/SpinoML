/** The website: header, current page, footer and information banner. */
import { useEffect } from "preact/hooks";
import { route } from "../router";
import { Header } from "./Header";
import { Footer } from "./Footer";
import { CurrentPage } from "./Pages";
import { t } from "../i18n";
import { InfoBanner } from "./InfoBanner";
import { initBanner } from "./banner";

export function App() {
  useEffect(() => initBanner(), []);
  const r = route.value;
  return (
    <>
      <a
        class="skip-link"
        href="#main-content"
        onClick={(e) => {
          e.preventDefault();
          document.getElementById("main-content")?.focus();
        }}
      >
        {t("shell.skip")}
      </a>
      <Header />
      <main id="main-content" tabIndex={-1} class={r.name === "home" ? "main-landing" : "main-page"}>
        <CurrentPage />
      </main>
      <Footer />
      <InfoBanner />
    </>
  );
}
