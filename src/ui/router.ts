/**
 * Hash router (UI plan U1.1, 2.5): `file://` has no server, so every view is a `#/path`.
 * The current route is a signal; Back / Forward work through `hashchange`.
 */
import { signal } from "@preact/signals";

export type RouteName =
  | "home"
  | "import"
  | "prepare"
  | "fix"
  | "data"
  | "train"
  | "model_create"
  | "train_config"
  | "predict"
  | "visualize"
  | "docs"
  | "privacy"
  | "mentions"
  | "cookies";

export interface Route {
  name: RouteName;
  path: string;
  params: Record<string, string>;
  /** The hash named no known route (shown as the home page with a notice). */
  notFound?: boolean;
  /** An old address that now leads here (MVP M1): the address bar is rewritten. */
  redirectedFrom?: string;
}

/** Final route table (MVP plan, section 1). The three Data views share the "Data" navigation entry. */
const TABLE: ReadonlyArray<{ pattern: string; name: RouteName; fixed?: Record<string, string> }> = [
  { pattern: "/", name: "home" },
  { pattern: "/data/import", name: "import" },
  { pattern: "/data/prepare", name: "prepare" },
  { pattern: "/data/fix", name: "fix" },
  { pattern: "/data/datasets", name: "data" },
  { pattern: "/models", name: "train" },
  { pattern: "/models/create", name: "model_create" },
  { pattern: "/models/configuration", name: "train_config" },
  { pattern: "/predict", name: "predict" },
  { pattern: "/visualize", name: "visualize" },
  // The Documentation has two views (SDK Implementation, Step 14): No-Code and NodeJS.
  { pattern: "/docs/nocode", name: "docs", fixed: { mode: "nocode" } },
  { pattern: "/docs/nocode/:section", name: "docs", fixed: { mode: "nocode" } },
  { pattern: "/docs/nocode/:section/:topic", name: "docs", fixed: { mode: "nocode" } },
  { pattern: "/docs/nodejs", name: "docs", fixed: { mode: "nodejs" } },
  { pattern: "/docs/nodejs/:section", name: "docs", fixed: { mode: "nodejs" } },
  { pattern: "/docs/nodejs/:section/:topic", name: "docs", fixed: { mode: "nodejs" } },
  { pattern: "/docs/nodejs/:section/:topic/:view", name: "docs", fixed: { mode: "nodejs" } },
  { pattern: "/legal/privacy", name: "privacy" },
  { pattern: "/legal/mentions", name: "mentions" },
  { pattern: "/legal/cookies", name: "cookies" },
];

/**
 * Old addresses (bookmarks, links in reports exported before) → new ones. Removed pages
 * (System, Engines, Scientific tests) lead to the start page.
 */
export const REDIRECTS: Readonly<Record<string, string>> = {
  "/import": "/data/import",
  "/train": "/models",
  "/prepare": "/data/prepare",
  "/data": "/data/datasets",
  "/charts": "/visualize",
  "/help": "/docs/nocode",
  "/docs": "/docs/nocode",
  "/privacy": "/legal/privacy",
  "/system": "/",
  "/developer/engines": "/",
  "/developer/tests": "/",
};

/**
 * The Documentation's addresses before its two views: `/docs/<section>[/<topic>]` → the No-Code
 * view (`offline`, the former name of Local Usage, → `local`).
 */
function legacyDocs(path: string): string | undefined {
  const m = /^\/docs\/([^/]+)(\/[^/]+)?$/.exec(path);
  if (!m || m[1] === "nocode" || m[1] === "nodejs") return undefined;
  return `/docs/nocode/${m[1] === "offline" ? "local" : m[1]}${m[2] ?? ""}`;
}

/** Routes shown under the "Data" navigation entry. */
export const DATA_ROUTES: readonly RouteName[] = ["import", "prepare", "fix", "data"];

/** Routes of "Create & Train Models" (Plan MVP Improvement M6). */
export const MODEL_ROUTES: readonly RouteName[] = ["model_create", "train_config", "train"];

/** Path of a route name (first pattern without parameters). */
export function pathOf(name: RouteName, params: Record<string, string> = {}): string {
  const row = TABLE.find((r) => r.name === name);
  if (!row) return "/";
  return row.pattern.replace(/:([A-Za-z]+)/g, (_, k: string) => encodeURIComponent(params[k] ?? ""));
}

export function hrefOf(name: RouteName, params: Record<string, string> = {}): string {
  return `#${pathOf(name, params)}`;
}

function match(pattern: string, path: string): Record<string, string> | null {
  const a = pattern.split("/").filter(Boolean);
  const b = path.split("/").filter(Boolean);
  if (a.length !== b.length) return null;
  const params: Record<string, string> = {};
  for (let i = 0; i < a.length; i++) {
    const p = a[i]!;
    if (p.startsWith(":")) params[p.slice(1)] = decodeURIComponent(b[i]!);
    else if (p !== b[i]) return null;
  }
  return params;
}

/** Parse `location.hash` ("", "#", "#/train", "#/train?x=1"). Old anchors such as "#docs-…" are not routes. */
export function parseHash(hash: string): Route {
  const raw = hash.replace(/^#/, "");
  const noQuery = raw.split("?")[0]!;
  // "#/docs/train#metric-r2": a second "#" is an anchor inside the page.
  const cut = noQuery.indexOf("#");
  const anchor = cut >= 0 ? noQuery.slice(cut + 1) : "";
  const base = cut >= 0 ? noQuery.slice(0, cut) : noQuery;
  let path = raw === "" ? "/" : base.replace(/\/+$/, "") || "/";
  if (!path.startsWith("/")) return { name: "home", path: "/", params: {}, notFound: raw !== "" };
  let redirectedFrom: string | undefined;
  const to = REDIRECTS[path] ?? (path.startsWith("/developer/") ? "/" : legacyDocs(path));
  if (to !== undefined) {
    redirectedFrom = path;
    path = to;
  }
  for (const r of TABLE) {
    const params = match(r.pattern, path);
    if (params) {
      const all = { ...(r.fixed ?? {}), ...params };
      return { name: r.name, path, params: anchor ? { ...all, anchor } : all, ...(redirectedFrom ? { redirectedFrom } : {}) };
    }
  }
  return { name: "home", path: "/", params: {}, notFound: true };
}

export const route = signal<Route>(parseHash(typeof location === "undefined" ? "" : location.hash));

export function navigate(name: RouteName, params: Record<string, string> = {}): void {
  const target = hrefOf(name, params);
  if (location.hash === target) {
    route.value = parseHash(target);
    return;
  }
  location.hash = target;
}

/** The address of a route, its anchor kept ("#/docs/nocode/train#metric-r2"). */
function addressOf(r: Route): string {
  return `#${r.path}${r.params.anchor ? `#${r.params.anchor}` : ""}`;
}

/** Start listening to hash changes; returns the stop function. */
export function startRouter(win: Window = window): () => void {
  const onChange = () => {
    const h = win.location.hash;
    // In-page anchors ("#docs-…") are not routes: keep the current page.
    if (h !== "" && h !== "#" && !h.startsWith("#/")) return;
    const r = parseHash(h);
    // An old address: show the new one (Back still works, nothing is added to the history).
    if (r.redirectedFrom) win.history?.replaceState?.(null, "", addressOf(r));
    route.value = r;
    win.scrollTo?.(0, 0);
  };
  win.addEventListener("hashchange", onChange);
  route.value = parseHash(win.location.hash);
  if (route.value.redirectedFrom) win.history?.replaceState?.(null, "", addressOf(route.value));
  return () => win.removeEventListener("hashchange", onChange);
}

/** The page name the pre-shell pages expect (`isComputationPage`, gate). */
export function legacyPageOf(name: RouteName): string {
  return name === "prepare" ? "preprocess" : MODEL_ROUTES.includes(name) ? "train" : name;
}
