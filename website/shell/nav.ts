/** Navigation entries of the header and the footer. */
import type { RouteName } from "../router";
import { SITE } from "../legal/site";

export interface NavEntry {
  route: RouteName;
  labelKey: string;
  testId: string;
}

/** The header's pages. */
export const MAIN_NAV: readonly NavEntry[] = [
  { route: "docs", labelKey: "nav.docs", testId: "nav-docs" },
  { route: "tutorial", labelKey: "nav.tutorial", testId: "nav-tutorial" },
];

/** The header's links to other sites, after the pages. */
export const HEADER_LINKS = [
  { label: "GitHub", href: SITE.githubUrl, testId: "nav-github" },
  { label: "npm", href: SITE.npmUrl, testId: "nav-npm" },
] as const;

/** Footer: the three legal pages (GitHub and the contact email are added by the footer). */
export const FOOTER_NAV: readonly NavEntry[] = [
  { route: "mentions", labelKey: "legal.mentions.title", testId: "footer-mentions" },
  { route: "privacy", labelKey: "legal.privacy.title", testId: "footer-privacy" },
  { route: "cookies", labelKey: "legal.cookies.title", testId: "footer-cookies" },
];
