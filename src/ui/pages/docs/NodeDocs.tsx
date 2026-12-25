/**
 * The NodeJS Documentation's menu and pages (SDK Implementation, Step 14, B–C): the tree of
 * `src/docs/nodejs/tree.ts`, at `#/docs/nodejs/<module>/<sub>/<view>`.
 *
 * Every page starts with its import. Parameters, properties and methods are items: a one-line
 * summary always visible (**name** *kind* — required or optional — `type` — what it is, and what
 * it contains), and a show/hide button (the Capacity tables' `docs-details`) when there is more,
 * closed by default.
 */
import { useState } from "preact/hooks";
import type { ComponentChildren } from "preact";
import { docText, DOC_IMAGES } from "../../../docs/content";
import { inline, renderMarkdown, type Directive } from "../../../docs/markdown";
import { containsText, findNode, type ApiItem, type ApiPage, type DocNode } from "../../../docs/nodejs/model";
import { getLocale, t } from "../../../i18n/translate";
import { nodeDocHref } from "./reference";

const md = (text: string, key: string) => inline(text, {}, key);

function ItemSummary({ item }: { item: ApiItem }) {
  const req = item.required === undefined ? null : item.required ? t("docs.node.required") : item.default !== undefined ? t("docs.node.optionalDefault", { value: item.default }) : t("docs.node.optional");
  const contains = item.children?.length ? containsText(item.children) : "";
  return (
    <span class="docs-api-line">
      <strong>{item.name}</strong> <em>{item.kind}</em>
      {req ? <> — {req.includes("`") ? md(req, "r") : req}</> : null}
      {item.type ? (
        <>
          {" — "}
          <code>{item.type}</code>
        </>
      ) : null}
      {" — "}
      {md(item.summary, "s")}
      {contains ? <> — {md(contains, "c")}</> : null}
    </span>
  );
}

function Item({ item, depth = 0 }: { item: ApiItem; depth?: number }) {
  const more = !!(item.detail || item.values?.length || item.children?.length || item.signature || item.href);
  if (!more)
    return (
      <div class="docs-api-item" data-testid="docs-api-item">
        <ItemSummary item={item} />
      </div>
    );
  return (
    <details class="docs-details docs-api" data-testid="docs-api-item">
      <summary>
        <ItemSummary item={item} />
      </summary>
      <div class="docs-api-body">
        {item.signature ? (
          <pre class="docs-code">
            <code>{item.signature}</code>
          </pre>
        ) : null}
        {item.detail ? <div>{renderMarkdown(item.detail)}</div> : null}
        {item.values?.length ? (
          <p>
            {t("docs.node.values")}: {item.values.map((v, i) => <span key={i}>{i ? ", " : ""}{md(v, `v${i}`)}</span>)}
          </p>
        ) : null}
        {item.children?.map((c) => <Item key={c.name} item={c} depth={depth + 1} />)}
        {item.href ? (
          <p>
            <a href={item.href}>{t("docs.node.fullPage", { name: item.name })}</a>
          </p>
        ) : null}
      </div>
    </details>
  );
}

function Code({ code, testId }: { code: string; testId: string }) {
  return (
    <pre class="docs-code" data-testid={testId}>
      <code>{code}</code>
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
          <a href={nodeDocHref([...path, k.id].join("/"))}>{k.title}</a> — <span class="hint">{md(k.summary, k.id)}</span>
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

export function NodePage({ node, path, directive }: { node: DocNode; path: string[]; directive: Directive }) {
  const p: ApiPage = node.page();
  const here = path.join("/");
  if (p.kind === "page") {
    return <div data-testid={`docs-node-${path[0]}`}>{renderMarkdown(docText(p.file ?? "", getLocale()), { directive, images: DOC_IMAGES, anchorHref: (id) => nodeDocHref(here, id) })}</div>;
  }
  return (
    <div data-testid="docs-node-page" data-kind={p.kind}>
      <Heading id="import">{p.kind === "command" ? t("docs.node.run") : t("docs.node.import")}</Heading>
      <Code code={p.importCode} testId="docs-import" />
      <div class="docs-node-intro">{renderMarkdown(p.intro, { anchorHref: (id) => nodeDocHref(here, id) })}</div>
      {node.children?.length ? (
        <>
          <Heading id="contents">{t("docs.node.contents")}</Heading>
          <Contents node={node} path={path} />
        </>
      ) : null}
      {p.signature ? (
        <>
          <Heading id="signature">{p.kind === "command" ? t("docs.node.usage") : t("docs.node.signature")}</Heading>
          <Code code={p.signature} testId="docs-signature" />
        </>
      ) : null}
      {p.params ? (
        <>
          <Heading id="parameters">{p.kind === "command" ? t("docs.node.arguments") : t("docs.node.parameters")}</Heading>
          {p.params.length ? p.params.map((x) => <Item key={x.name} item={x} />) : <p class="hint">{t("docs.node.noParameters")}</p>}
        </>
      ) : null}
      {p.returns ? (
        <>
          <Heading id="returns">{t("docs.node.returns")}</Heading>
          <Item item={p.returns} />
        </>
      ) : null}
      {p.properties?.length ? (
        <>
          <Heading id="properties">{t("docs.node.properties")}</Heading>
          {p.properties.map((x) => <Item key={x.name} item={x} />)}
        </>
      ) : null}
      {p.blocks?.map((b) => (
        <section key={b.id}>
          <Heading id={b.id}>{b.title}</Heading>
          {b.intro ? renderMarkdown(b.intro) : null}
          {b.items.map((x) => <Item key={x.name} item={x} />)}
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
        const href = nodeDocHref(path.join("/"));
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

export function NodeMenu({ tree, current, onPick }: { tree: readonly DocNode[]; current: string; onPick(): void }) {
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
