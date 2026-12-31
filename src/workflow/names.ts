

/** File-name part: letters of any language, digits, spaces, `. _ -` only (other characters dropped). */
export function safeNamePart(s: string): string {
  return s
    .normalize("NFC")
    .replace(/[^\p{L}\p{N} ._-]+/gu, "_")
    .replace(/_+/g, "_")
    .replace(/^[ ._]+|[ ._]+$/g, "")
    .slice(0, 80) || "file";
}

