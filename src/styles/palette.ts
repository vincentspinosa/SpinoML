/** The colours of the charts and of the website: the variables of palette.css. */
export const PALETTE_VAR_NAMES = [
  "--color-blue",
  "--color-black",
  "--color-white",
  "--color-red",
  "--color-green",
  "--color-amber",
  "--color-emerald",
  "--color-violet",
  "--color-rose",
  "--color-div-neg",
  "--color-div-mid",
  "--color-div-pos",
] as const;

export type PaletteVarName = (typeof PALETTE_VAR_NAMES)[number];

export type PaletteMap = Record<PaletteVarName, string>;
const VAR_DECL_RE =
  /(--color-[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{3,8}|rgba?\([^)]*\))\s*;/g;

/** Given in Node.js, from the text of palette.css. */
let injected: PaletteMap | null = null;

/** Parse `:root` custom properties from palette.css text. */
export function parsePaletteCss(cssText: string): PaletteMap {
  const map = {} as Partial<PaletteMap>;
  let m: RegExpExecArray | null;
  const re = new RegExp(VAR_DECL_RE.source, "g");
  // Only the :root blocks: the dark colours of the website (on body) never reach the charts.
  const rootText = [...cssText.matchAll(/:root\s*\{([^}]*)\}/g)].map((b) => b[1]).join("\n");
  while ((m = re.exec(rootText)) !== null) {
    const name = m[1] as PaletteVarName;
    const value = m[2]!.trim();
    if ((PALETTE_VAR_NAMES as readonly string[]).includes(name)) {
      map[name] = value;
    }
  }
  for (const name of PALETTE_VAR_NAMES) {
    if (!map[name]) {
      throw new Error(`palette.css missing ${name}`);
    }
  }
  return map as PaletteMap;
}

/** The palette from the text of palette.css (Node.js). */
export function setPaletteFromCssText(cssText: string): PaletteMap {
  injected = parsePaletteCss(cssText);
  return injected;
}

function fromDom(root: CSSStyleDeclaration): PaletteMap | null {
  const fromDomMap = {} as Partial<PaletteMap>;
  for (const name of PALETTE_VAR_NAMES) {
    const v = root.getPropertyValue(name).trim();
    if (!v) return null;
    fromDomMap[name] = v;
  }
  return fromDomMap as PaletteMap;
}

/**
 * Prefer live CSS variables when a document is available; else injected CSS text.
 */
export function resolvePalette(
  root?: CSSStyleDeclaration | null,
): PaletteMap {
  if (root) {
    const dom = fromDom(root);
    if (dom) return dom;
  }
  if (
    typeof document !== "undefined" &&
    typeof getComputedStyle === "function"
  ) {
    const dom = fromDom(getComputedStyle(document.documentElement));
    if (dom) return dom;
  }
  if (injected) return injected;
  throw new Error(
    "Chart palette unavailable: inject palette.css via setPaletteFromCssText or load CSS variables on :root",
  );
}

export interface ChartPalette {
  blue: string;
  black: string;
  white: string;
  red: string;
  green: string;
  /** Ordered multi-series colors (as many as defined in palette.css). */
  series: string[];
  /** Heatmap visualMap low → mid → high */
  heatmap: [string, string, string];
  /** Symmetric diverging scale (negative → zero → positive), colour-blind safe. */
  diverging: [string, string, string];
}

export function chartPalette(
  root?: CSSStyleDeclaration | null,
): ChartPalette {
  const p = resolvePalette(root);
  return {
    blue: p["--color-blue"],
    black: p["--color-black"],
    white: p["--color-white"],
    red: p["--color-red"],
    green: p["--color-green"],
    series: [
      p["--color-blue"],
      p["--color-amber"],
      p["--color-emerald"],
      p["--color-violet"],
      p["--color-rose"],
    ],
    heatmap: [p["--color-black"], p["--color-white"], p["--color-blue"]],
    diverging: [p["--color-div-neg"], p["--color-div-mid"], p["--color-div-pos"]],
  };
}
