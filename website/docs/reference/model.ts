/**
 * The Documentation's model: a tree that follows the
 * package's import paths. A node with children is a section (its page is the Overview); a node
 * without children is one view (one function, method, or a class's Instantiate).
 *
 * Every page starts with its import, then the text, then (for functions and methods) the
 * signature, the parameters and what it returns, then an example with no comments.
 * Every parameter, property and method is an `ApiItem`: a one-line summary that is always shown,
 * and, when there is more to say, details shown by its show/hide button.
 */

export type ItemKind =
  | "parameter"
  | "property"
  | "method"
  | "static method"
  | "field"
  | "event"
  | "chart kind"
  | "option";

/** One accepted value, as TypeScript writes it, and what it does. */
export interface ValueDoc {
  value: string;
  doc: string;
}

export interface ApiItem {
  name: string;
  kind: ItemKind;
  /** The TypeScript type (omitted for methods, which show `signature`). */
  type?: string;
  /** Parameters: required (true) or optional (false). */
  required?: boolean;
  /** Shown as "Optional (default: …)". */
  default?: string;
  /** One line, always visible. */
  summary: string;
  /** Markdown shown when the item is open. */
  detail?: string;
  /** Methods: their signature. */
  signature?: string;
  /** Every value accepted, with its meaning (a list, shown when the item is open). */
  values?: ValueDoc[];
  /** The properties, fields and methods it contains (nested, as deep as it goes). */
  children?: ApiItem[];
  /** The item's own page in this Documentation. */
  href?: string;
}

export type PageKind = "chart" | "type" | "page" | "overview" | "instantiate" | "function" | "static method" | "method";

export interface ApiBlock {
  id: string;
  title: string;
  /** Markdown before the items. */
  intro?: string;
  items: ApiItem[];
}

export interface ApiPage {
  kind: PageKind;
  /** The import. Every page starts with it. */
  importCode: string;
  /** Markdown. */
  intro: string;
  /** "chart" kind: its picture (`website/docs/charts/<name>.svg`). */
  image?: string;
  signature?: string;
  params?: ApiItem[];
  returns?: ApiItem;
  /** Instantiate: every property and method of an instance. */
  properties?: ApiItem[];
  /** Other groups of items (the chart kinds, the error classes' details…). */
  blocks?: ApiBlock[];
  /** TypeScript, no comments. */
  example?: string;
  /** "page" kind: the Markdown file (`DOC_FILES` key) shown instead. */
  file?: string;
}

export interface DocNode {
  /** Path segment ("data", "Dataset", "load"). */
  id: string;
  title: string;
  /** One line: shown in the parent's Overview and in search results. */
  summary: string;
  /** Menu group label among its siblings (the model classes by family). */
  group?: string;
  page: () => ApiPage;
  children?: DocNode[];
}

/** `values({ '"auto"': "Detected" })`: the accepted values of an item, with their meaning. */
export const values = (all: Record<string, string>): { values: ValueDoc[] } => ({ values: Object.entries(all).map(([value, doc]) => ({ value, doc })) });

/** A default value in Markdown: code for a value, plain words for a rule ("the marks found in each column"). */
export const defaultText = (d: string): string => (/`/.test(d) || !/^(-?[\d.]+(e-?\d+)?|true|false|null|process\.stdout|"(\\.|[^"\\])*"|\[.*\]|\{.*\})$/.test(d) ? d : `\`${d}\``);

// ── Helpers ───────────────────────────────────────────────────────────────

/** A required parameter. */
export const req = (name: string, type: string, summary: string, more: Partial<ApiItem> = {}): ApiItem => ({ name, kind: "parameter", type, required: true, summary, ...more });
/** An optional parameter. */
export const opt = (name: string, type: string, def: string | undefined, summary: string, more: Partial<ApiItem> = {}): ApiItem => ({ name, kind: "parameter", type, required: false, ...(def !== undefined ? { default: def } : {}), summary, ...more });
/** A property. */
export const prop = (name: string, type: string, summary: string, more: Partial<ApiItem> = {}): ApiItem => ({ name, kind: "property", type, summary, ...more });
/** A field of a returned or given object. */
export const field = (name: string, type: string, summary: string, more: Partial<ApiItem> = {}): ApiItem => ({ name, kind: "field", type, summary, ...more });
/** A method. */
export const method = (name: string, signature: string, summary: string, more: Partial<ApiItem> = {}): ApiItem => ({ name, kind: "method", signature, summary, ...more });
/** A static method. */
export const staticMethod = (name: string, signature: string, summary: string, more: Partial<ApiItem> = {}): ApiItem => ({ name, kind: "static method", signature, summary, ...more });
/** What a function returns. */
export const returns = (type: string, summary: string, more: Partial<ApiItem> = {}): ApiItem => ({ name: "returns", kind: "field", type, summary, ...more });

export const leaf = (id: string, title: string, summary: string, page: () => ApiPage, group?: string): DocNode => ({ id, title, summary, page, ...(group ? { group } : {}) });
/** A page of text (`website/docs/en/<file>.md`). */
export const textPage = (id: string, title: string, summary: string, file: string): DocNode => leaf(id, title, summary, () => ({ kind: "page", importCode: "", intro: "", file }));
export const section = (id: string, title: string, summary: string, page: () => ApiPage, children: DocNode[], group?: string): DocNode => ({ id, title, summary, page, children, ...(group ? { group } : {}) });

/** Find a node by its path ("data/Dataset/load"); null when it does not exist. */
export function findNode(tree: readonly DocNode[], parts: readonly string[]): { node: DocNode; trail: DocNode[] } | null {
  let level: readonly DocNode[] = tree;
  const trail: DocNode[] = [];
  for (const p of parts) {
    const n = level.find((x) => x.id === p);
    if (!n) return null;
    trail.push(n);
    level = n.children ?? [];
  }
  const node = trail[trail.length - 1];
  return node ? { node, trail } : null;
}

/** Every node with its path, depth first (the tree order). */
export function walk(tree: readonly DocNode[], base: string[] = []): Array<{ node: DocNode; path: string[] }> {
  return tree.flatMap((n) => [{ node: n, path: [...base, n.id] }, ...walk(n.children ?? [], [...base, n.id])]);
}

/** "contains the **a**, **b** properties and the **m** method" (the summary of an item with children). */
export function containsText(children: readonly ApiItem[]): string {
  const groups = new Map<string, string[]>();
  for (const c of children) groups.set(c.kind, [...(groups.get(c.kind) ?? []), c.name]);
  const plural: Record<string, string> = { property: "properties", "static method": "static methods", "chart kind": "chart kinds" };
  const parts = [...groups].map(([kind, names]) => {
    const list = names.length > 8 ? [...names.slice(0, 8), `… (${names.length} in all)`] : names;
    return `${list.map((n) => (n.startsWith("…") ? n : `**${n}**`)).join(", ")} ${names.length > 1 ? (plural[kind] ?? `${kind}s`) : kind}`;
  });
  return parts.length ? `contains ${parts.join("; ")}` : "";
}
