/** The chart palette, a CSS text (see engine.ts). */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const paletteCss = (): string => fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), "../../../src/styles/palette.css"), "utf8");
