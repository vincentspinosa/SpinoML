/**
 * The Documentation's menu and pages, from the tree of `website/docs/reference/tree.ts`.
 *
 * Every page of code starts with its import. Parameters, properties and methods are items: a
 * one-line summary always visible (**name** *kind* — required or optional — `type` — what it is, and
 * what it contains), and a show/hide button (`docs-details`) when there is more, closed by default.
 */
import { useState } from "preact/hooks";
import type { ComponentChildren } from "preact";
import { CHART_PICTURES } from "../../docs/charts";
import { docText } from "../../docs/content";
import { linksOf, typeParts, type Links } from "../../docs/links";
import { inline, renderMarkdown, type Directive } from "../../docs/markdown";
import { containsText, defaultText, findNode, type ApiItem, type ApiPage, type DocNode } from "../../docs/reference/model";
import { t } from "../../i18n";
import { docHref } from "./reference";

interface Ctx {
  links: Links;
}
const md = (text: string, key: string, ctx?: Ctx) => inline(text, ctx ? { links: ctx.links } : {}, key);

/** Code whose types lead to their pages. */
function TypeText({ text, ctx }: { text: string; ctx: Ctx }) {
  const seen = new Set<string>();
  return (
    <>
      {typeParts(text).map((p, i) => {
        const href = p.href && ctx.links.code(p.text) && !seen.has(p.text) ? p.href : null;
        if (href) seen.add(p.text);
        return href ? <a key={i} href={href}>{p.text}</a> : p.text;
      })}
    </>
  );
}

/** The line always visible: **name** *kind* *status* — `type` — what it is. */
function ItemSummary({ item, ctx }: { item: ApiItem; ctx: Ctx }) {
  const req = item.required === undefined ? null : item.required ? t("docs.node.required") : item.default !== undefined ? t("docs.node.optionalDefault", { value: defaultText(item.default) }) : t("docs.node.optional");
  const contains = item.children?.length ? containsText(item.children) : "";
  return (
    <span class="docs-api-line">
      <strong>{item.name}</strong> <em>{item.kind}</em>
      {req ? <> — <em>{req.includes("`") ? md(req, "r") : req}</em></> : null}
      {item.type ? (
        <>
          {" — "}
          <code>
            <TypeText text={item.type} ctx={ctx} />
          </code>
        </>
      ) : null}
      {" — "}
      {md(item.summary, "s", ctx)}
      {contains ? <> — {md(contains, "c")}</> : null}
    </span>
  );
}

function Item({ item, ctx }: { item: ApiItem; ctx: Ctx }) {
  const more = !!(item.detail || item.values?.length || item.children?.length || item.signature || item.href);
  if (!more)
    return (
      <div class="docs-api-item" data-testid="docs-api-item">
        <ItemSummary item={item} ctx={ctx} />
      </div>
    );
  return (
    <details class="docs-details docs-api" data-testid="docs-api-item">
      <summary>
        <ItemSummary item={item} ctx={ctx} />
      </summary>
      <div class="docs-api-body">
        {item.signature ? <Code code={item.signature} ctx={ctx} /> : null}
        {item.detail ? <div>{renderMarkdown(item.detail, { links: ctx.links })}</div> : null}
        {item.values?.length ? (
          <>
            <p>{t("docs.node.values")}:</p>
            <ul class="docs-values">
              {item.values.map((v) => (
                <li key={v.value}>
                  <code>{v.value}</code>: {md(v.doc, "v", ctx)}
                </li>
              ))}
            </ul>
          </>
        ) : null}
        {item.children?.map((c) => <Item key={c.name} item={c} ctx={ctx} />)}
        {item.href ? (
          <p>
            <a href={item.href}>{t("docs.node.fullPage", { name: item.name })}</a>
          </p>
        ) : null}
      </div>
    </details>
  );
}

function Code({ code, testId, ctx }: { code: string; testId?: string; ctx?: Ctx }) {
  return (
    <pre class="docs-code" data-testid={testId}>
      <code>{ctx ? <TypeText text={code} ctx={ctx} /> : code}</code>
    </pre>
  );
}

function Heading({ id, children }: { id: string; children: ComponentChildren }) {
  return <h2 id={id}>{children}</h2>;
}

function Contents({ node, path }: { node: DocNode; path: string[] }) {
  const kids = node.children ?? [];
  const groups = [...new Set(kids.map((k) => k.group ?? ""))];
  const list = (items: DocNode[]) => (
    <ul>
      {items.map((k) => (
        <li key={k.id}>
          <a href={docHref([...path, k.id].join("/"))}>{k.title}</a> — <span class="hint">{md(k.summary, k.id)}</span>
        </li>
      ))}
    </ul>
  );
  return (
    <div data-testid="docs-node-contents">
      {groups.map((g) => (
        <div key={g || "-"}>
          {g ? <h3>{g}</h3> : null}
          {list(kids.filter((k) => (k.group ?? "") === g))}
        </div>
      ))}
    </div>
  );
}

export function DocsNodePage({ node, path, directive }: { node: DocNode; path: string[]; directive: Directive }) {
  const p: ApiPage = node.page();
  const here = path.join("/");
  const ctx: Ctx = { links: linksOf(path) };
  const text = (source: string) => renderMarkdown(source, { anchorHref: (id) => docHref(here, id), links: ctx.links });
  const [first, ...rest] = p.intro.split("\n\n");
  if (p.kind === "page") {
    return <div data-testid={`docs-node-${path[0]}`}>{renderMarkdown(docText(p.file ?? ""), { directive, anchorHref: (id) => docHref(here, id), links: ctx.links })}</div>;
  }
  return (
    <div data-testid="docs-node-page" data-kind={p.kind}>
      <Heading id="import">{t("docs.node.import")}</Heading>
      <Code code={p.importCode} testId="docs-import" />
      {p.image ? (
        <div class="docs-node-intro">
          {text(first!)}
          <img class="docs-img docs-chart" src={CHART_PICTURES[p.image]} alt={t("docs.node.picture", { name: node.title })} loading="lazy" data-testid="docs-chart" />
          {text(rest.join("\n\n"))}
        </div>
      ) : (
        <div class="docs-node-intro">{text(p.intro)}</div>
      )}
      {node.children?.length ? (
        <>
          <Heading id="contents">{t("docs.node.contents")}</Heading>
          <Contents node={node} path={path} />
        </>
      ) : null}
      {p.signature ? (
        <>
          <Heading id="signature">{t("docs.node.signature")}</Heading>
          <Code code={p.signature} testId="docs-signature" ctx={ctx} />
        </>
      ) : null}
      {p.params ? (
        <>
          <Heading id="parameters">{t("docs.node.parameters")}</Heading>
          {p.params.length ? p.params.map((x) => <Item key={x.name} item={x} ctx={ctx} />) : <p class="hint">{t("docs.node.noParameters")}</p>}
        </>
      ) : null}
      {p.returns ? (
        <>
          <Heading id="returns">{t("docs.node.returns")}</Heading>
          <Item item={p.returns} ctx={ctx} />
        </>
      ) : null}
      {p.properties?.length ? (
        <>
          <Heading id="properties">{t("docs.node.properties")}</Heading>
          {p.properties.map((x) => <Item key={x.name} item={x} ctx={ctx} />)}
        </>
      ) : null}
      {p.blocks?.map((b) => (
        <section key={b.id}>
          <Heading id={b.id}>{b.title}</Heading>
          {b.intro ? renderMarkdown(b.intro, { links: ctx.links }) : null}
          {b.items.map((x) => <Item key={x.name} item={x} ctx={ctx} />)}
        </section>
      ))}
      {p.example ? (
        <>
          <Heading id="example">{t("docs.node.example")}</Heading>
          <Code code={p.example} testId="docs-example" />
        </>
      ) : null}
    </div>
  );
}

// ── Menu ──────────────────────────────────────────────────────────────────

/** The nodes whose title matches, with the sections that lead to them. */
function filterTree(nodes: readonly DocNode[], hit: (n: DocNode) => boolean): DocNode[] {
  return nodes.flatMap((n) => {
    const kids = filterTree(n.children ?? [], hit);
    if (hit(n)) return [n];
    return kids.length ? [{ ...n, children: kids }] : [];
  });
}

function MenuLevel({ nodes, base, current, needle, onPick }: { nodes: readonly DocNode[]; base: string[]; current: string; needle: string; onPick(): void }) {
  let group = "";
  return (
    <ul>
      {nodes.flatMap((n) => {
        const path = [...base, n.id];
        const href = docHref(path.join("/"));
        const key = path.join("/");
        const isCurrent = current === key;
        const head = n.group && n.group !== group ? [<li key={`g-${key}`} class="docs-menu-group hint">{n.group}</li>] : [];
        if (n.group) group = n.group;
        const link = (title: string, here: boolean) => (
          <a href={href} class={here ? "current" : ""} aria-current={here ? "page" : undefined} onClick={onPick} data-testid={`docs-menu-node-${key}`}>
            {title}
          </a>
        );
        if (!n.children?.length) return [...head, <li key={key}>{link(n.title, isCurrent)}</li>];
        const open = !!needle || current === key || current.startsWith(`${key}/`);
        return [
          ...head,
          <li key={key}>
            <details open={open}>
              <summary class={open ? "current-branch" : ""}>{n.title}</summary>
              {!needle || n.title.toLowerCase().includes(needle) ? (
                <ul>
                  <li>
                    <a href={href} class={isCurrent ? "current" : ""} aria-current={isCurrent ? "page" : undefined} onClick={onPick} data-testid={`docs-menu-node-${key}`}>
                      {t("docs.node.overview")}
                    </a>
                  </li>
                </ul>
              ) : null}
              <MenuLevel nodes={n.children} base={path} current={current} needle={needle} onPick={onPick} />
            </details>
          </li>,
        ];
      })}
    </ul>
  );
}

export function DocsMenu({ tree, current, onPick }: { tree: readonly DocNode[]; current: string; onPick(): void }) {
  const [q, setQ] = useState("");
  const needle = q.trim().toLowerCase();
  const shown = needle ? filterTree(tree, (n) => n.title.toLowerCase().includes(needle)) : tree;
  return (
    <nav class="docs-menu-nav" aria-label={t("docs.menu")}>
      <input type="search" class="docs-search" placeholder={t("docs.search")} aria-label={t("docs.search")} value={q} data-testid="docs-search" onInput={(e) => setQ((e.currentTarget as HTMLInputElement).value)} />
      {shown.length ? null : <p class="hint">{t("docs.noMatch")}</p>}
      <div class="docs-menu-list">
        <MenuLevel nodes={shown} base={[]} current={current} needle={needle} onPick={onPick} />
      </div>
    </nav>
  );
}

/** The page at `parts` (null when it does not exist). */
export function resolveNode(tree: readonly DocNode[], parts: readonly string[]) {
  return findNode(tree, parts.length ? parts : ["start"]);
}
