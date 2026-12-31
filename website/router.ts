/**
 * Hash router: every page is a `#/path`, so the website is one file that needs no server.
 * The current route is a signal; Back / Forward work through `hashchange`.
 */
import { signal } from "@preact/signals";

export type RouteName =
  | "home"
  | "docs"
  | "tutorial"
  | "privacy"
  | "mentions"
  | "cookies";

export interface Route {
  name: RouteName;
  path: string;
  params: Record<string, string>;
}

/** The addresses of the website. */
const TABLE: ReadonlyArray<{ pattern: string; name: RouteName }> = [
  { pattern: "/", name: "home" },
  { pattern: "/docs", name: "docs" },
  { pattern: "/docs/:section", name: "docs" },
  { pattern: "/docs/:section/:topic", name: "docs" },
  { pattern: "/docs/:section/:topic/:view", name: "docs" },
  { pattern: "/tutorials", name: "tutorial" },
  { pattern: "/tutorials/:id", name: "tutorial" },
  { pattern: "/legal/privacy", name: "privacy" },
  { pattern: "/legal/mentions", name: "mentions" },
  { pattern: "/legal/cookies", name: "cookies" },
];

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

/** Parse `location.hash` ("", "#", "#/docs", "#/docs?x=1"). An unknown address opens the landing page. */
export function parseHash(hash: string): Route {
  const noQuery = hash.replace(/^#/, "").split("?")[0]!;
  // "#/docs/models/metrics#metric-r2": a second "#" is an anchor inside the page.
  const cut = noQuery.indexOf("#");
  const anchor = cut >= 0 ? noQuery.slice(cut + 1) : "";
  const path = (cut >= 0 ? noQuery.slice(0, cut) : noQuery).replace(/\/+$/, "") || "/";
  if (path.startsWith("/")) {
    for (const r of TABLE) {
      const params = match(r.pattern, path);
      if (params) return { name: r.name, path, params: anchor ? { ...params, anchor } : params };
    }
    // An unknown page of the Documentation: the Documentation says so, with its menu.
    if (path.startsWith("/docs/")) return { name: "docs", path, params: { section: path.slice("/docs/".length) } };
  }
  return { name: "home", path: "/", params: {} };
}

export const route = signal<Route>(parseHash(typeof location === "undefined" ? "" : location.hash));

/** Start listening to hash changes; returns the stop function. */
export function startRouter(win: Window = window): () => void {
  const onChange = () => {
    const h = win.location.hash;
    // In-page anchors ("#docs-…") are not routes: keep the current page.
    if (h !== "" && h !== "#" && !h.startsWith("#/")) return;
    route.value = parseHash(h);
    win.scrollTo?.(0, 0);
  };
  win.addEventListener("hashchange", onChange);
  route.value = parseHash(win.location.hash);
  return () => win.removeEventListener("hashchange", onChange);
}
