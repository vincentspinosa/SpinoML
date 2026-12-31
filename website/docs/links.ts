/**
 * The links that the Documentation makes by itself, so that none is forgotten: a class, a function, a
 * method, a type, an error, an operation or an algorithm named in a text leads to its page, and so
 * does a method in bold on a page of its class. A few subjects ("cross-validation", "leak"…) lead to
 * the section that explains them. A name is linked once in each paragraph, and never to its own page.
 */
import { docHref } from "../pages/docs/reference";
import { API } from "./reference/generated";
import { docsTree } from "./reference/tree";
import { findNode, walk } from "./reference/model";

let names: Map<string, string> | null = null;

/** Every name that has a page: `Dataset`, `Dataset.load`, `fixData`, `one_hot`, `Role`… */
function table(): Map<string, string> {
  if (names) return names;
  const all = new Map<string, string>();
  const add = (name: string, path: string) => {
    if (!all.has(name)) all.set(name, docHref(path));
  };
  const nodes = walk(docsTree());
  for (const { node, path } of nodes) {
    const at = path.join("/");
    if (path[0] === "integrate" || path[0] === "charts" && path.length > 2 && path[1] !== "Chart") continue;
    if (/^spinoml(\/\w+)*$/.test(node.title)) add(node.title, at);
    else if (path.length === 2 && ["data", "models", "charts", "spinoml"].includes(path[0]!) && /^[A-Za-z_]+$/.test(node.id) && node.title === node.id) add(node.id, at);
    else if (path[0] === "preprocessing" && !node.children) add(node.id, at);
    else if (path[0] === "spinoml" && (path[1] === "types" || path[1] === "errors") && path.length === 3) add(node.id, at);
    else if (path.length === 3 && ["data", "models", "charts", "spinoml"].includes(path[0]!) && node.id === node.title) add(`${path[1]}.${node.id}`, at);
  }
  for (const c of API.categories) for (const op of c.ops) if (all.has(op.fn)) all.set(op.id, all.get(op.fn)!);
  for (const m of API.models) all.set(m.id, docHref(`models/${m.cls}`));
  return (names = all);
}

/** The page of what a piece of code names: `Dataset`, `Dataset.load("a.csv")`, `new KMeans()`. */
export function codeHref(code: string): string | null {
  const name = /^(?:new )?([A-Za-z_][\w.]*)(?:\(.*\))?$/s.exec(code)?.[1];
  return name ? (table().get(name) ?? null) : null;
}

/** A type → its parts, with the page of those that have one. */
export function typeParts(type: string): Array<{ text: string; href: string | null }> {
  return type.split(/("[^"]*"|\b[A-Z]\w+\b)/).filter(Boolean).map((text) => ({ text, href: /^[A-Z]\w+$/.test(text) ? (table().get(text) ?? null) : null }));
}

/** A name in bold, on the page at `path`: a method of the same class, or one that every model shares. */
export function nameHref(name: string, path: readonly string[]): string | null {
  if (!/^\w+$/.test(name)) return null;
  const all = table();
  const cls = path[1];
  return (cls && all.get(`${cls}.${name}`)) || (path[0] === "models" && API.models.some((m) => m.cls === cls) ? (all.get(`Model.${name}`) ?? null) : null);
}

/** Subjects explained in one place. */
const SUBJECTS: Array<[RegExp, string]> = [
  [/\bcross-validations?\b/i, docHref("models/evaluation", "protocols")],
  [/\b(?:data )?leaks?\b|\bleakage\b/i, docHref("data/preparation", "split-first")],
  [/\bworker threads?\b/i, docHref("integrate/performance", "workers")],
  [/\bcheckpoints?\b/i, docHref("models/evaluation", "pause")],
  [/\bJSON Schema\b/, docHref("integrate/validation", "json-schema")],
  [/\bunusual rows?\b/i, docHref("models/predictions", "extrapolation")],
  [/\bpermutation importances?\b/i, docHref("charts/explanation/importances")],
  [/\bROC AUC\b/, docHref("models/metrics", "metric-roc_auc")],
  [/\bpartial dependence\b/i, docHref("charts/explanation/pdp_ice")],
  [/\bconfusion matrix\b/i, docHref("charts/classification/confusion")],
  [/\bcolumn types?\b/i, docHref("spinoml/types/StoredColumnType")],
];

export interface Links {
  code(text: string): string | null;
  name(text: string): string | null;
  /** The first subject of this text: where it starts, its text and its page. */
  subject(text: string, seen: ReadonlySet<string>): { index: number; text: string; href: string } | null;
}

/** A method that only one class has: a page of text can name it without its class. */
function onlyMethod(name: string): string | null {
  const found = [...table()].filter(([k]) => k.endsWith(`.${name}`) && /^[A-Z]/.test(k));
  return found.length === 1 ? found[0]![1] : null;
}

/** The links of the page at `path`. */
export function linksOf(path: readonly string[]): Links {
  const here = docHref(path.join("/"));
  const isText = findNode(docsTree(), path)?.node.page().kind === "page";
  const other = (href: string | null) => (href && href.split("#").slice(0, 2).join("#") !== here ? href : null);
  return {
    code: (text) => other(codeHref(text)),
    name: (text) => other(nameHref(text, path) ?? (isText ? onlyMethod(text) : null)),
    subject(text, seen) {
      let first: { index: number; text: string; href: string } | null = null;
      for (const [re, href] of SUBJECTS) {
        if (seen.has(href) || !other(href)) continue;
        const m = re.exec(text);
        if (m && (!first || m.index < first.index)) first = { index: m.index, text: m[0], href };
      }
      return first;
    },
  };
}
