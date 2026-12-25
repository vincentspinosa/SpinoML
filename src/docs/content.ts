/**
 * Documentation content (MVP plan M7.2, D21): hand-written Markdown under `docs/<locale>/`,
 * bundled at build time. A page missing in a locale falls back to English.
 */
import start from "./en/start.md";
import data from "./en/data.md";
import preprocessIntro from "./en/preprocess/intro.md";
import preprocessTopic from "./en/preprocess/topic.md";
import modelsIntro from "./en/models/intro.md";
import modelsTopic from "./en/models/topic.md";
import train from "./en/train.md";
import predict from "./en/predict.md";
import visualizeIntro from "./en/visualize/intro.md";
import visualizeTopic from "./en/visualize/topic.md";
import local from "./en/local.md";
import cloud from "./en/cloud.md";
import info from "./en/info.md";
import accounts from "./en/accounts.md";
import accuracy from "./en/accuracy.md";
import nodeStart from "./en/nodejs/start.md";
import nodeInstall from "./en/nodejs/install.md";
import nodeInfo from "./en/nodejs/info.md";
import { SCREENSHOTS } from "./screenshots";

export const DOC_FILES: Record<string, Record<string, string>> = {
  en: {
    start,
    data,
    "preprocess/intro": preprocessIntro,
    "preprocess/topic": preprocessTopic,
    "models/intro": modelsIntro,
    "models/topic": modelsTopic,
    train,
    predict,
    "visualize/intro": visualizeIntro,
    "visualize/topic": visualizeTopic,
    local,
    cloud,
    info,
    accounts,
    accuracy,
    // The NodeJS Documentation (SDK Implementation, Step 14): its pages that are Markdown.
    "nodejs/start": nodeStart,
    "nodejs/install": nodeInstall,
    "nodejs/info": nodeInfo,
  },
};

/** The Markdown of a page in this locale, else in English ("" when it does not exist). */
export function docText(path: string, locale = "en"): string {
  return DOC_FILES[locale]?.[path] ?? DOC_FILES.en![path] ?? "";
}

/** Images referenced as `img:<name>` in the Markdown. */
export const DOC_IMAGES: Record<string, string> = SCREENSHOTS;
