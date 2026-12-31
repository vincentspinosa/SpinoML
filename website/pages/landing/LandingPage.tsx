/**
 * Landing page: hero (install command, Documentation, Tutorials), a complete example, one card per engine,
 * integration in an application, then open source, feedback, publicly tested computations, privacy,
 * offline use, files and the roadmap. All copy is in the locale files; the example is the file that a test runs.
 */
import { useState } from "preact/hooks";
import { docHref } from "../docs/reference";
import { tutorialHref } from "../tutorial/TutorialPage";
import { t } from "../../i18n";
import { SITE } from "../../legal/site";
import example from "../../../examples/landing.mjs";
import exampleOutput from "../../../examples/landing.output.json";

export const INSTALL = "npm install spinoml";

function Install() {
  const [copied, setCopied] = useState(false);
  return (
    <p class="landing-install">
      <code data-testid="landing-install">{INSTALL}</code>
      <button type="button" data-testid="landing-copy" aria-live="polite" onClick={() => void navigator.clipboard?.writeText(INSTALL).then(() => setCopied(true))}>
        {t(copied ? "landing.hero.copied" : "landing.hero.copy")}
      </button>
    </p>
  );
}

/** The whole Documentation as one text, beside this page (scripts/build.mjs). */
const LLMS_FILE = "llms.txt";

/** The translated text with its first `word` as a link (an address of another site opens in a new tab, a file is downloaded). */
function withLink(text: string, word: string, href: string, testId: string) {
  const i = text.indexOf(word);
  if (i < 0) return text;
  const other = href.startsWith("#") ? {} : href === LLMS_FILE ? { download: LLMS_FILE } : { target: "_blank", rel: "noopener noreferrer" };
  return (
    <>
      {text.slice(0, i)}
      <a href={href} {...other} data-testid={testId}>
        {word}
      </a>
      {text.slice(i + word.length)}
    </>
  );
}

const ENGINES = [
  { key: "preprocessing", index: "01", href: docHref("preprocessing") },
  { key: "training", index: "02", href: docHref("models/evaluation") },
  { key: "predictions", index: "03", href: docHref("models/predictions") },
  { key: "visualization", index: "04", href: docHref("charts") },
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
          <a class="landing-btn landing-btn-primary" href="#/docs" data-testid="landing-docs">
            {t("landing.hero.docs")}
          </a>
          <a class="landing-btn landing-btn-secondary" href={tutorialHref()} data-testid="landing-tutorial">
            {t("landing.hero.tutorial")}
          </a>
        </div>
        <Install />
      </section>
      <section class="landing-example" data-testid="landing-example">
        <h2>{t("landing.example.title")}</h2>
        <p>{t("landing.example.body")}</p>
        <pre class="docs-code" tabIndex={0} data-testid="landing-example-code">
          <code>{example.trimEnd()}</code>
        </pre>
        <p>{t("landing.example.output")}</p>
        <pre class="docs-code" tabIndex={0} data-testid="landing-example-output">
          <code>{exampleOutput.lines.join("\n")}</code>
        </pre>
        <p>{withLink(t("landing.example.more"), "tutorials", tutorialHref(), "landing-example-more")}</p>
      </section>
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
      <Block id="integrate" extra="landing-integrate" title={t("landing.integrate.title")}>
        <p>{t("landing.integrate.body")}</p>
        <ul>
          {(["json", "schema", "typed", "threads", "bundler"] as const).map((k) => (
            <li key={k}>{t(`landing.integrate.${k}`)}</li>
          ))}
        </ul>
        <a class="landing-btn landing-btn-ghost" href={docHref("integrate")} data-testid="landing-integrate-more">
          {t("landing.integrate.more")}
        </a>
      </Block>
      <Block id="ai" title={t("landing.ai.title")}>
        <p>{withLink(t("landing.ai.body"), "llms.txt", LLMS_FILE, "landing-llms")}</p>
        <p>
          {t("landing.ai.project")} <code data-testid="landing-llms-path">node_modules/spinoml/llms.txt</code>
        </p>
      </Block>
      <Block id="opensource" title={t("landing.opensource.title")}>
        <p>{t("landing.opensource.body")}</p>
      </Block>
      <Block id="feedback" title={t("landing.feedback.title")}>
        <p>{t("landing.feedback.body")}</p>
        <p data-testid="landing-components">{t("landing.feedback.components")}</p>
        <p data-testid="landing-contact">
          {t("landing.feedback.contact")}{" "}
          <a href={`mailto:${SITE.contactEmail}`} data-testid="landing-contact-mail">
            {SITE.contactEmail}
          </a>
        </p>
      </Block>
      <Block id="tested" extra="landing-tested" title={t("landing.tested.title")}>
        <p>{withLink(t("landing.tested.body"), "GitHub", SITE.githubUrl, "landing-tested-github")}</p>
        <a class="landing-btn landing-btn-ghost" href={docHref("accuracy")} data-testid="landing-tested-more">
          {t("landing.tested.more")}
        </a>
      </Block>
      <Block id="privacy" extra="landing-privacy" title={t("landing.privacy.title")}>
        <p>{withLink(t("landing.privacy.body"), "GitHub", SITE.githubUrl, "landing-github")}</p>
      </Block>
      <Block id="offline" extra="landing-offline" title={t("landing.offline.title")}>
        <p>{t("landing.offline.body")}</p>
      </Block>
      <Block id="export" extra="landing-export" title={t("landing.export.title")}>
        <p>{t("landing.export.subtitle")}</p>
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
