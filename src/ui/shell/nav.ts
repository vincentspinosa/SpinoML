/** Navigation entries (UI plan U1.2). Pages join the main navigation as they are rebuilt. */
import type { RouteName } from "../router";

export interface NavEntry {
  route: RouteName;
  labelKey: string;
  testId: string;
}

/** Main navigation, in workflow order (MVP plan, section 1). "Data" covers Import, Preprocessing and Datasets. */
export const MAIN_NAV: readonly NavEntry[] = [
  { route: "import", labelKey: "nav.data", testId: "nav-data" },
  { route: "train", labelKey: "nav.train", testId: "nav-train" },
  { route: "predict", labelKey: "nav.predict", testId: "nav-predict" },
  { route: "visualize", labelKey: "nav.visualize", testId: "nav-visualize" },
];

/** Header links after the workflow [D24]: Documentation. */
export const HEADER_LINKS: readonly NavEntry[] = [
  { route: "docs", labelKey: "nav.docs", testId: "nav-docs" },
];

/** The four views of the Data page (tabs). */
export const DATA_TABS: readonly NavEntry[] = [
  { route: "import", labelKey: "nav.import", testId: "data-tab-import" },
  { route: "prepare", labelKey: "nav.preprocess", testId: "data-tab-prepare" },
  { route: "fix", labelKey: "nav.fix", testId: "data-tab-fix" },
  { route: "data", labelKey: "nav.datasets", testId: "data-tab-datasets" },
];

/** Footer links (the legal pages and contacts arrive in M8). */
/** Footer [D24]: the three legal pages (GitHub and the contact email are added by the footer). */
export const FOOTER_NAV: readonly NavEntry[] = [
  { route: "mentions", labelKey: "legal.mentions.title", testId: "footer-mentions" },
  { route: "privacy", labelKey: "legal.privacy.title", testId: "footer-privacy" },
  { route: "cookies", labelKey: "legal.cookies.title", testId: "footer-cookies" },
];
