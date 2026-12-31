/** Documentation addresses: a page's path in the tree ("data", "data/Dataset", "data/Dataset/load") and an anchor in it. */
export function docHref(pagePath = "", anchor?: string): string {
  const parts = pagePath.split("/").filter(Boolean).map(encodeURIComponent);
  return `#/docs${parts.length ? `/${parts.join("/")}` : ""}${anchor ? `#${anchor}` : ""}`;
}
