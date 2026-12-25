/** Legal pages (MVP plan M8, D22): Markdown per locale, English fallback; rendered by the docs renderer. */
import mentions from "./en/mentions.md";
import privacy from "./en/privacy.md";
import cookies from "./en/cookies.md";

export type LegalPageId = "mentions" | "privacy" | "cookies";
const FILES: Record<string, Record<LegalPageId, string>> = { en: { mentions, privacy, cookies } };

export function legalText(id: LegalPageId, locale = "en"): string {
  return FILES[locale]?.[id] ?? FILES.en![id];
}
