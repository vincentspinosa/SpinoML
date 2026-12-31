/**
 * Site footer: brand and tagline, the contact email, the three legal pages, GitHub and npm, and the version
 * line. One footer for every page. The addresses are in website/legal/site.ts.
 */
import { hrefOf } from "../router";
import { FOOTER_NAV } from "./nav";
import { t } from "../i18n";
import { ENGINE_ID, VERSION } from "../../src/engine/types";
import { SITE } from "../legal/site";

export function Footer() {
  return (
    <footer class="site-footer">
      <div class="site-footer-inner">
        <div class="site-footer-brand">
          <span class="site-footer-name">{t("site.name")}</span>
          <span class="site-footer-tagline">{t("footer.tagline")}</span>
          <a class="site-footer-mail" href={`mailto:${SITE.contactEmail}`} data-testid="footer-contact">
            {SITE.contactEmail}
          </a>
        </div>
        <nav aria-label={t("footer.links")} class="site-footer-links">
          {FOOTER_NAV.map((n) => (
            <a key={n.route} href={hrefOf(n.route)} data-testid={n.testId}>
              {t(n.labelKey)}
            </a>
          ))}
          <a href={SITE.githubUrl} target="_blank" rel="noopener noreferrer" data-testid="footer-github">
            GitHub
          </a>
          <a href={SITE.npmUrl} target="_blank" rel="noopener noreferrer" data-testid="footer-npm">
            npm
          </a>
        </nav>
      </div>
      <p class="site-footer-meta">
        {t("site.version", { version: VERSION })} · {ENGINE_ID}
      </p>
    </footer>
  );
}
