/**
 * Site footer [D24]: brand and tagline, the contact email, the three legal pages, GitHub and npm, and
 * the version line. One footer for the landing page and the app (one document). The site details
 * are in src/legal/site.ts; a detail that is not a valid address shows as text, never as a dead link.
 */
import { hrefOf } from "../router";
import { FOOTER_NAV } from "./nav";
import { t } from "../../i18n/translate";
import { APP_VERSION, ENGINE_ID } from "../../engine/types";
import { SITE, isEmail, isHttpsUrl } from "../../legal/site";

export function Footer() {
  return (
    <footer class="site-footer">
      <div class="site-footer-inner">
        <div class="site-footer-brand">
          <span class="site-footer-name">{t("app.name")}</span>
          <span class="site-footer-tagline">{t("footer.tagline")}</span>
          {isEmail(SITE.contactEmail) ? (
            <a class="site-footer-mail" href={`mailto:${SITE.contactEmail}`} data-testid="footer-contact">
              {SITE.contactEmail}
            </a>
          ) : (
            <span class="site-footer-mail" data-testid="footer-contact">
              {SITE.contactEmail}
            </span>
          )}
        </div>
        <nav aria-label={t("footer.links")} class="site-footer-links">
          {FOOTER_NAV.map((n) => (
            <a key={n.route} href={hrefOf(n.route)} data-testid={n.testId}>
              {t(n.labelKey)}
            </a>
          ))}
          {isHttpsUrl(SITE.githubUrl) ? (
            <a href={SITE.githubUrl} target="_blank" rel="noopener noreferrer" data-testid="footer-github">
              GitHub
            </a>
          ) : (
            <span class="site-footer-placeholder" title={SITE.githubUrl} data-testid="footer-github">
              GitHub
            </span>
          )}
          {isHttpsUrl(SITE.npmUrl) ? (
            <a href={SITE.npmUrl} target="_blank" rel="noopener noreferrer" data-testid="footer-npm">
              npm
            </a>
          ) : (
            <span class="site-footer-placeholder" title={SITE.npmUrl} data-testid="footer-npm">
              npm
            </span>
          )}
        </nav>
      </div>
      <p class="site-footer-meta">
        {t("app.version", { version: APP_VERSION })} · {ENGINE_ID}
      </p>
    </footer>
  );
}
