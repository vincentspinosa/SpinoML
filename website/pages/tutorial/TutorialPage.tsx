/**
 * The tutorials: `#/tutorials` (the list) and `#/tutorials/<id>` (one). Same layout and components as
 * the Documentation. The code and what it prints come from the files that `npm run test:tutorials` runs.
 */
import { useEffect, useState } from "preact/hooks";
import type { ComponentChildren } from "preact";
import { renderMarkdown } from "../../docs/markdown";
import { partOfScript, TUTORIALS, wholeScript, type Tutorial } from "../../tutorials/tutorials";
import { t } from "../../i18n";
import { route } from "../../router";

export const tutorialHref = (id = "", anchor?: string) => `#/tutorials${id ? `/${encodeURIComponent(id)}` : ""}${anchor ? `#${anchor}` : ""}`;

function Code({ code, testId }: { code: string; testId?: string }) {
  return (
    <pre class="docs-code" data-testid={testId}>
      <code>{code}</code>
    </pre>
  );
}

function CopyScript({ code }: { code: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <>
      <p class="docs-actions">
        <button type="button" class="primary" data-testid="tutorial-copy" onClick={() => void navigator.clipboard?.writeText(code).then(() => setCopied(true))}>
          {t(copied ? "tutorial.copied" : "tutorial.copy")}
        </button>
      </p>
      <Code code={code} testId="tutorial-script" />
    </>
  );
}

const size = (bytes: number) => (bytes < 1e6 ? `${Math.round(bytes / 1000)} kB` : `${(bytes / 1e6).toFixed(1)} MB`);

function DatasetCard({ d }: { d: NonNullable<Tutorial["dataset"]> }) {
  return (
    <ul data-testid="tutorial-dataset">
      <li>
        <strong>{d.name}</strong>: {d.rows}
      </li>
      <li>
        {t("tutorial.file")}:{" "}
        <a href={d.url} target="_blank" rel="noopener noreferrer">
          {d.file}
        </a>{" "}
        ({size(d.bytes)}). {t("tutorial.noAccount")}
      </li>
      <li>
        {t("tutorial.licence")}: {d.licence}
      </li>
      <li>
        {t("tutorial.credit")}: {d.credit}{" "}
        <a href={d.page} target="_blank" rel="noopener noreferrer">
          {t("tutorial.source")}
        </a>
      </li>
    </ul>
  );
}

function directiveOf(tutorial: Tutorial) {
  return (name: string, arg: string): ComponentChildren => {
    const missing = <p class="status-warn">{`Unknown block "${name} ${arg}".`}</p>;
    switch (name) {
      case "code": {
        const code = partOfScript(tutorial, arg);
        return code === null ? missing : <Code code={code} testId="tutorial-code" />;
      }
      case "output": {
        const text = tutorial.output[arg];
        return text ? <Code code={text} testId="tutorial-output" /> : missing;
      }
      case "script":
        return <CopyScript code={wholeScript(tutorial)} />;
      case "dataset":
        return tutorial.dataset ? <DatasetCard d={tutorial.dataset} /> : missing;
      case "file":
        return tutorial.files?.[arg] ? <Code code={tutorial.files[arg].trim()} testId="tutorial-file" /> : missing;
      case "download":
        return !tutorial.dataset ? missing : <Code code={`curl -o ${tutorial.dataset.file} ${tutorial.dataset.url}`} />;
      default:
        return missing;
    }
  };
}

function List() {
  return (
    <>
      <h1>{t("tutorial.title")}</h1>
      <p>{t("tutorial.intro")}</p>
      {TUTORIALS.map((x) => (
        <section key={x.id} data-testid={`tutorial-item-${x.id}`}>
          <h2>
            <a href={tutorialHref(x.id)}>{x.title}</a>
          </h2>
          <p>{x.builds}.</p>
          <ul>
            <li>
              <strong>{t("tutorial.problem")}</strong>: {x.problem}
            </li>
            <li>
              <strong>{t("tutorial.dataset")}</strong>: {x.dataset ? `${x.dataset.name} (${x.dataset.rows})` : x.uses}
            </li>
            <li>
              <strong>{t("tutorial.functions")}</strong>:{" "}
              {x.functions.map((f, i) => (
                <span key={f}>
                  {i ? ", " : ""}
                  <code>{f}</code>
                </span>
              ))}
            </li>
          </ul>
        </section>
      ))}
    </>
  );
}

export function TutorialPage() {
  const { id, anchor } = route.value.params;
  const [drawer, setDrawer] = useState(false);
  const tutorial = TUTORIALS.find((x) => x.id === id);
  useEffect(() => {
    if (anchor) document.getElementById(anchor)?.scrollIntoView?.();
  }, [id, anchor]);
  const link = (key: string, href: string, title: string, current: boolean) => (
    <li key={key}>
      <a href={href} class={current ? "current" : ""} aria-current={current ? "page" : undefined} onClick={() => setDrawer(false)}>
        {title}
      </a>
    </li>
  );
  return (
    <section class={`page docs-page${drawer ? " drawer-open" : ""}`} data-testid="tutorial-page">
      <button type="button" class="header-btn docs-menu-toggle" aria-expanded={drawer} aria-controls="tutorial-menu" onClick={() => setDrawer(!drawer)}>
        {t("docs.menuToggle")}
      </button>
      <div class="docs-layout">
        <aside class="docs-menu" id="tutorial-menu">
          <nav class="docs-menu-nav" aria-label={t("tutorial.menu")}>
            <div class="docs-menu-list">
              <ul>
                {link("all", tutorialHref(), t("tutorial.all"), !tutorial)}
                {TUTORIALS.map((x, i) => link(x.id, tutorialHref(x.id), `${i + 1}. ${x.title}`, x === tutorial))}
              </ul>
            </div>
          </nav>
        </aside>
        <article class="docs-content">
          {tutorial ? (
            <>
              <nav class="docs-crumbs" aria-label={t("tutorial.menu")}>
                <a href={tutorialHref()}>{t("tutorial.title")}</a>
              </nav>
              <h1>{tutorial.title}</h1>
              <div key={tutorial.id}>{renderMarkdown(tutorial.text, { directive: directiveOf(tutorial), images: tutorial.images, anchorHref: (a) => tutorialHref(tutorial.id, a) })}</div>
            </>
          ) : (
            <>
              {id ? <p class="status-warn">{t("tutorial.notFound")}</p> : null}
              <List />
            </>
          )}
        </article>
      </div>
    </section>
  );
}
