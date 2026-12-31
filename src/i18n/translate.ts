/** The texts of the package: messages, names of the steps and of their categories. */
import en from "./en.json";

export type Texts = Readonly<Record<string, string>>;
export type Translate = (key: string, vars?: Record<string, string | number>) => string;

/** Gives the text of a key, its {variables} filled; a key without a text is given as it is. */
export const translator =
  (texts: Texts): Translate =>
  (key, vars = {}) =>
    Object.entries(vars).reduce((text, [name, value]) => text.replaceAll(`{${name}}`, String(value)), texts[key] ?? key);

export const t = translator(en);
