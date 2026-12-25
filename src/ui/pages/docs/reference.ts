/**
 * Documentation addresses (MVP plan M1 / M7; two views since SDK Implementation, Step 14): every "?"
 * in the app links to its No-Code topic here. `#/docs/nocode/preprocess/<opId>`,
 * `#/docs/nocode/models/<algorithmId>`, `#/docs/nocode/visualize/<chartKind>`,
 * `#/docs/nocode/train#metric-<id>`; the NodeJS view is `#/docs/nodejs/<module>/<sub>/<view>`.
 */
export const DOC_SECTIONS = ["start", "data", "preprocess", "models", "train", "predict", "visualize", "accounts", "local", "cloud", "accuracy", "info"] as const;
export type DocSection = (typeof DOC_SECTIONS)[number];

/** A page of the No-Code Documentation. */
export function docHref(section: DocSection, topic?: string, anchor?: string): string {
  return `#/docs/nocode/${section}${topic ? `/${encodeURIComponent(topic)}` : ""}${anchor ? `#${anchor}` : ""}`;
}

/** A page of the NodeJS Documentation: its path in the tree ("data", "data/Dataset", "data/Dataset/load"). */
export function nodeDocHref(pagePath = "", anchor?: string): string {
  const parts = pagePath.split("/").filter(Boolean).map(encodeURIComponent);
  return `#/docs/nodejs${parts.length ? `/${parts.join("/")}` : ""}${anchor ? `#${anchor}` : ""}`;
}

export const opDocHref = (opId: string) => docHref("preprocess", opId);
export const modelDocHref = (algorithmId: string) => docHref("models", algorithmId);
export const chartDocHref = (kind: string) => docHref("visualize", kind);
export const metricDocHref = (metricId: string) => docHref("train", undefined, `metric-${metricId}`);
