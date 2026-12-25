/**
 * A small, safe Markdown renderer for the Documentation (MVP plan M7.2, D21). It builds Preact
 * elements directly (never HTML strings), so documentation text cannot inject markup or scripts.
 *
 * Blocks: `#`–`####` headings (each gets an id for anchors), paragraphs, `-` / `1.` lists (one
 * nested level by indentation), `|` tables, fenced code, callouts (`> [!NOTE]`, `> [!TIP]`,
 * `> [!WARNING]`, plain `>` quotes) and directives: a line `{{name arg}}` replaced by a generated
 * block (reference tables, buttons…). Inline: `code`, **bold**, *italic*, [links](url "new-tab")
 * and images ![alt](img:name). Links: in-app `#/…`, `https:`, `mailto:` only.
 */
import type { ComponentChildren, VNode } from "preact";

export type Directive = (name: string, arg: string) => ComponentChildren;
export interface RenderOptions {
  directive?: Directive;
  images?: Record<string, string>;
  /** The address of a heading's anchor (the hash router needs the page in it). */
  anchorHref?: (id: string) => string;
}

export function slug(text: string): string {
  return text
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

const SAFE_URL = /^(#|https:\/\/|mailto:)/;

/** Inline markup → children. */
export function inline(text: string, opts: RenderOptions = {}, key = "i"): ComponentChildren[] {
  const out: ComponentChildren[] = [];
  const re = /(`[^`]+`)|(!\[[^\]]*\]\([^)]+\))|(\[[^\]]+\]\([^)]+\))|(\*\*[^*]+\*\*)|(\*[^*\s][^*]*\*)/g;
  let last = 0;
  let n = 0;
  for (let m = re.exec(text); m; m = re.exec(text)) {
    if (m.index > last) out.push(text.slice(last, m.index));
    const tok = m[0];
    const k = `${key}-${n++}`;
    if (m[1]) out.push(<code key={k}>{tok.slice(1, -1)}</code>);
    else if (m[2]) {
      const mm = /^!\[([^\]]*)\]\(([^)\s]+)\)$/.exec(tok)!;
      const name = mm[2]!.startsWith("img:") ? mm[2]!.slice(4) : "";
      const src = opts.images?.[name];
      const alt = mm[1] ?? "";
      out.push(src ? <img key={k} src={src} alt={alt} class="docs-img" loading="lazy" /> : <span key={k} class="docs-img-missing" role="img" aria-label={alt}>{alt}</span>);
    } else if (m[3]) {
      const mm = /^\[([^\]]+)\]\(([^)\s]+)(?:\s+"([^"]*)")?\)$/.exec(tok);
      if (mm && SAFE_URL.test(mm[2]!)) {
        const href = mm[2]!;
        const external = href.startsWith("https://") || href.startsWith("mailto:");
        // https links open in a new tab; mailto links open the mail app in place.
        const newTab = mm[3] === "new-tab" || (external && !href.startsWith("mailto:"));
        out.push(
          newTab ? (
            <a key={k} href={href} target="_blank" rel="noopener noreferrer">
              {inline(mm[1]!, opts, k)}
            </a>
          ) : (
            <a key={k} href={href}>
              {inline(mm[1]!, opts, k)}
            </a>
          ),
        );
      } else out.push(mm ? mm[1] : tok);
    } else if (m[4]) out.push(<strong key={k}>{inline(tok.slice(2, -2), opts, k)}</strong>);
    else if (m[5]) out.push(<em key={k}>{inline(tok.slice(1, -1), opts, k)}</em>);
    last = m.index + tok.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

const HEADING = /^(#{1,4})\s+(.*)$/;
const ITEM = /^(\s*)([-*]|\d+\.)\s+(.*)$/;
const DIRECTIVE = /^\{\{\s*([a-z0-9-]+)(?:\s+(.*?))?\s*\}\}$/;

interface Item {
  text: string;
  children: { ordered: boolean; items: Item[] } | null;
}

/** Markdown text → elements. `ids` collects heading ids (for the menu and anchor tests). */
export function renderMarkdown(src: string, opts: RenderOptions = {}, ids: Array<{ id: string; level: number; text: string }> = []): VNode[] {
  const lines = src.replace(/\r\n?/g, "\n").split("\n");
  const out: VNode[] = [];
  const used = new Map<string, number>();
  let i = 0;
  let k = 0;
  const key = () => `b${k++}`;
  while (i < lines.length) {
    const line = lines[i]!;
    if (!line.trim()) {
      i++;
      continue;
    }
    if (line.startsWith("```")) {
      const body: string[] = [];
      i++;
      while (i < lines.length && !lines[i]!.startsWith("```")) body.push(lines[i++]!);
      i++;
      out.push(
        <pre key={key()} class="docs-code">
          <code>{body.join("\n")}</code>
        </pre>,
      );
      continue;
    }
    const d = DIRECTIVE.exec(line.trim());
    if (d) {
      i++;
      const node = opts.directive?.(d[1]!, d[2] ?? "");
      if (node !== undefined && node !== null) out.push(<div key={key()} class="docs-generated">{node}</div>);
      continue;
    }
    const h = HEADING.exec(line);
    if (h) {
      i++;
      const level = h[1]!.length;
      const text = h[2]!.replace(/\s*\{#([a-z0-9-]+)\}\s*$/, "");
      const explicit = /\{#([a-z0-9-]+)\}\s*$/.exec(h[2]!)?.[1];
      let id = explicit ?? slug(text);
      const seen = used.get(id) ?? 0;
      used.set(id, seen + 1);
      if (seen) id = `${id}-${seen + 1}`;
      ids.push({ id, level, text });
      const Tag = `h${Math.min(Math.max(level, 2), 5)}` as "h2";
      out.push(
        <Tag key={key()} id={id}>
          {inline(text, opts)}
          <a class="docs-anchor" href={opts.anchorHref ? opts.anchorHref(id) : `#${id}`} aria-label={`Link to ${text}`} data-anchor={id}>
            #
          </a>
        </Tag>,
      );
      continue;
    }
    if (line.startsWith(">")) {
      const body: string[] = [];
      while (i < lines.length && lines[i]!.startsWith(">")) body.push(lines[i++]!.replace(/^>\s?/, ""));
      const kind = /^\[!(NOTE|TIP|WARNING)\]\s*$/.exec(body[0] ?? "")?.[1];
      const inner = renderMarkdown((kind ? body.slice(1) : body).join("\n"), opts, ids);
      out.push(
        kind ? (
          <aside key={key()} class={`docs-callout docs-callout-${kind.toLowerCase()}`} role="note">
            <strong class="docs-callout-title">{kind === "NOTE" ? "Note" : kind === "TIP" ? "Tip" : "Warning"}</strong>
            {inner}
          </aside>
        ) : (
          <blockquote key={key()}>{inner}</blockquote>
        ),
      );
      continue;
    }
    if (line.startsWith("|") && (lines[i + 1] ?? "").replace(/[\s|:-]/g, "") === "" && (lines[i + 1] ?? "").includes("-")) {
      const cells = (l: string) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const head = cells(line);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i]!.startsWith("|")) rows.push(cells(lines[i++]!));
      out.push(
        <div key={key()} class="table-scroll">
          <table class="profile-table docs-table">
            <thead>
              <tr>
                {head.map((c, j) => (
                  <th key={j} scope="col">
                    {inline(c, opts)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, ri) => (
                <tr key={ri}>
                  {r.map((c, j) => (
                    <td key={j}>{inline(c, opts)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }
    if (ITEM.test(line)) {
      const first = ITEM.exec(line)!;
      const baseIndent = first[1]!.length;
      const ordered = /\d/.test(first[2]!);
      const items: Item[] = [];
      while (i < lines.length) {
        const l = lines[i]!;
        const m = ITEM.exec(l);
        if (m && m[1]!.length <= baseIndent + 1) {
          if (/\d/.test(m[2]!) !== ordered) break;
          items.push({ text: m[3]!, children: null });
          i++;
        } else if (m && items.length) {
          const last = items[items.length - 1]!;
          if (!last.children) last.children = { ordered: /\d/.test(m[2]!), items: [] };
          last.children.items.push({ text: m[3]!, children: null });
          i++;
        } else if (l.trim() && /^\s{2,}\S/.test(l) && items.length) {
          const last = items[items.length - 1]!;
          if (last.children) last.children.items[last.children.items.length - 1]!.text += ` ${l.trim()}`;
          else last.text += ` ${l.trim()}`;
          i++;
        } else break;
      }
      out.push(list(ordered, items, opts, key()));
      continue;
    }
    const para: string[] = [];
    while (i < lines.length && lines[i]!.trim() && !HEADING.test(lines[i]!) && !ITEM.test(lines[i]!) && !lines[i]!.startsWith(">") && !lines[i]!.startsWith("```") && !lines[i]!.startsWith("|") && !DIRECTIVE.test(lines[i]!.trim())) para.push(lines[i++]!.trim());
    out.push(<p key={key()}>{inline(para.join(" "), opts)}</p>);
  }
  return out;
}

function list(ordered: boolean, items: Item[], opts: RenderOptions, k: string): VNode {
  const lis = items.map((it, j) => (
    <li key={j}>
      {inline(it.text, opts, `${k}-${j}`)}
      {it.children ? list(it.children.ordered, it.children.items, opts, `${k}-${j}c`) : null}
    </li>
  ));
  return ordered ? <ol key={k}>{lis}</ol> : <ul key={k}>{lis}</ul>;
}
