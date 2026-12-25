/**
 * Landing page (MVP plan M8.5): hero, the start panel, one section per engine, then open source,
 * No-Code and NodeJS (the npm package), feedback, publicly tested computations, privacy, "Export everything. Import it again." [D25], local use and the roadmap.
 * All copy is in the locale files.
 */
import { navigate } from "../../router";
import { StartPanel } from "../../shell/StartPanel";
import { docHref } from "../docs/reference";
import { t } from "../../../i18n/translate";
import { SITE } from "../../../legal/site";

/** The translated text with its first `word` as a link (GitHub → the repository, npm → the package; in a new tab). */
function withLink(text: string, word: string, href: string, testId: string) {
  const i = text.indexOf(word);
  if (i < 0) return text;
  return (
    <>
      {text.slice(0, i)}
      <a href={href} target="_blank" rel="noopener noreferrer" data-testid={testId}>
        {word}
      </a>
      {text.slice(i + word.length)}
    </>
  );
}

const ENGINES = [
  { key: "preprocessing", index: "01", href: docHref("preprocess") },
  { key: "training", index: "02", href: docHref("train") },
  { key: "predictions", index: "03", href: docHref("predict") },
  { key: "visualization", index: "04", href: docHref("visualize") },
] as const;

function Block({ id, extra = "", title, children }: { id: string; extra?: string; title: string; children: preact.ComponentChildren }) {
  return (
    <section class={`landing-block${extra ? ` ${extra}` : ""}`} data-testid={`landing-${id}`}>
      <h2>{title}</h2>
      {children}
    </section>
  );
}

export function LandingPage() {
  return (
    <div class="landing">
      <section class="landing-hero" data-testid="landing-hero">
        <h1>{t("landing.hero.title")}</h1>
        <p class="landing-subtitle" data-testid="landing-subtitle">{withLink(t("landing.hero.subtitle"), "npm", SITE.npmUrl, "landing-npm")}</p>
        <p class="landing-lead">{t("landing.hero.body")}</p>
        <div class="landing-cta">
          <button type="button" class="landing-btn landing-btn-primary" data-testid="landing-prepare" onClick={() => navigate("import")}>
            {t("landing.hero.prepare")}
          </button>
          <button type="button" class="landing-btn landing-btn-secondary" data-testid="landing-build" onClick={() => navigate("model_create")}>
            {t("landing.hero.build")}
          </button>
        </div>
      </section>
      <StartPanel />
      <section class="landing-engines" aria-label={t("landing.engines.label")}>
        {ENGINES.map((e) => (
          <article key={e.key} class="landing-engine" data-testid={`landing-engine-${e.key}`}>
            <span class="landing-engine-index" aria-hidden="true">
              {e.index}
            </span>
            <h3>{t(`landing.engine.${e.key}.title`)}</h3>
            <p>{t(`landing.engine.${e.key}.body`)}</p>
            <a class="landing-btn landing-btn-ghost" href={e.href} data-testid={`landing-learn-${e.key}`}>
              {t("landing.learnMore")}
            </a>
          </article>
        ))}
      </section>
      <Block id="opensource" title={t("landing.opensource.title")}>
        <p>{t("landing.opensource.body")}</p>
      </Block>
      <Block id="paths" extra="landing-paths" title={t("landing.paths.title")}>
        <p>{withLink(t("landing.paths.body"), "npm", SITE.npmUrl, "landing-paths-npm")}</p>
      </Block>
      <Block id="feedback" title={t("landing.feedback.title")}>
        <p>{t("landing.feedback.body")}</p>
        <p data-testid="landing-contact">
          {t("landing.feedback.contact")}{" "}
          <a href={`mailto:${SITE.contactEmail}`} data-testid="landing-contact-mail">
            {SITE.contactEmail}
          </a>
        </p>
      </Block>
      <Block id="tested" extra="landing-tested" title={t("landing.tested.title")}>
        <p>{withLink(t("landing.tested.body"), "GitHub", SITE.githubUrl, "landing-tested-github")}</p>
      </Block>
      <Block id="privacy" extra="landing-privacy" title={t("landing.privacy.title")}>
        <p>{t("landing.privacy.body")}</p>
      </Block>
      <Block id="export" extra="landing-export" title={t("landing.export.title")}>
        <p>{t("landing.export.subtitle")}</p>
      </Block>
      <Block id="offline" extra="landing-offline" title={t("landing.offline.title")}>
        <p>{withLink(t("landing.offline.body"), "GitHub", SITE.githubUrl, "landing-github")}</p>
      </Block>
      <Block id="roadmap" extra="landing-roadmap" title={t("landing.roadmap.title")}>
        <p>{t("landing.roadmap.intro")}</p>
        <ol class="landing-roadmap-list">
          {(["resources", "vision", "more"] as const).map((k) => (
            <li key={k} data-testid={`landing-roadmap-${k}`}>
              <h3>{t(`landing.roadmap.${k}.title`)}</h3>
              <p>{t(`landing.roadmap.${k}.body`)}</p>
            </li>
          ))}
        </ol>
      </Block>
    </div>
  );
}
