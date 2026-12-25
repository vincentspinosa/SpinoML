import en from "../locales/en.json";

export type LocaleCatalog = Record<string, string>;

const catalogs: Record<string, LocaleCatalog> = {
  en: en as LocaleCatalog,
};

let activeLocale = "en";

export function setLocale(locale: string): void {
  activeLocale = catalogs[locale] ? locale : "en";
}

export function getLocale(): string {
  return activeLocale;
}

export function t(
  key: string,
  vars?: Record<string, string | number>,
): string {
  const catalog = catalogs[activeLocale] ?? catalogs.en!;
  const fallback = catalogs.en!;
  let text = catalog[key] ?? fallback[key];
  if (text === undefined) {
    if (typeof process !== "undefined" && process.env.NODE_ENV !== "production") {
      console.warn(`[i18n] missing key: ${key}`);
    }
    return key;
  }
  if (vars) {
    for (const [k, v] of Object.entries(vars)) {
      text = text.replaceAll(`{${k}}`, String(v));
    }
  }
  return text;
}

export function assertCatalogComplete(catalog: LocaleCatalog): string[] {
  const errors: string[] = [];
  const keys = Object.keys(catalog);
  const seen = new Set<string>();
  for (const key of keys) {
    if (seen.has(key)) errors.push(`duplicate key: ${key}`);
    seen.add(key);
    const value = catalog[key];
    if (value === undefined || value.length === 0) {
      errors.push(`empty value: ${key}`);
    }
    const opens = (value?.match(/\{/g) ?? []).length;
    const closes = (value?.match(/\}/g) ?? []).length;
    if (opens !== closes) errors.push(`bad interpolation: ${key}`);
  }
  return errors;
}
