/**
 * P-02 character encodings for CSV import.
 * Never silently tries a second encoding after a replacement-character decode.
 */

export const IMPORT_ENCODINGS = [
  "utf-8",
  "utf-8-bom",
  "utf-16le",
  "utf-16be",
  "iso-8859-1",
  "windows-1252",
] as const;

export type ImportEncoding = (typeof IMPORT_ENCODINGS)[number];

export const FACTORY_IMPORT_ENCODING: ImportEncoding = "utf-8";

export interface DecodeSuccess {
  ok: true;
  text: string;
  encoding: ImportEncoding;
  /** True when a BOM was present and consumed for the chosen encoding. */
  bomConsumed: boolean;
}

export interface DecodeFailure {
  ok: false;
  encoding: ImportEncoding;
  /**
   * User must choose an encoding. Never auto-retry another encoding (P-02).
   */
  reason: string;
  /** Hint from BOM bytes only — not applied automatically. */
  bomHint: ImportEncoding | null;
}

export type DecodeResult = DecodeSuccess | DecodeFailure;

function sniffBom(bytes: Uint8Array): ImportEncoding | null {
  if (bytes.length >= 3 && bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf) {
    return "utf-8-bom";
  }
  if (bytes.length >= 2 && bytes[0] === 0xff && bytes[1] === 0xfe) {
    return "utf-16le";
  }
  if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) {
    return "utf-16be";
  }
  return null;
}

function decoderLabel(encoding: ImportEncoding): string {
  switch (encoding) {
    case "utf-8":
    case "utf-8-bom":
      return "utf-8";
    case "utf-16le":
      return "utf-16le";
    case "utf-16be":
      return "utf-16be";
    case "iso-8859-1":
      return "iso-8859-1";
    case "windows-1252":
      return "windows-1252";
  }
}

function stripBomForEncoding(
  bytes: Uint8Array,
  encoding: ImportEncoding,
): { bytes: Uint8Array; bomConsumed: boolean } {
  if (encoding === "utf-8-bom") {
    if (
      bytes.length >= 3 &&
      bytes[0] === 0xef &&
      bytes[1] === 0xbb &&
      bytes[2] === 0xbf
    ) {
      return { bytes: bytes.subarray(3), bomConsumed: true };
    }
    // User selected utf-8-bom but no BOM — still decode as UTF-8 (BOM optional strip).
    return { bytes, bomConsumed: false };
  }
  if (encoding === "utf-16le") {
    if (bytes.length >= 2 && bytes[0] === 0xff && bytes[1] === 0xfe) {
      return { bytes: bytes.subarray(2), bomConsumed: true };
    }
    return { bytes, bomConsumed: false };
  }
  if (encoding === "utf-16be") {
    if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) {
      return { bytes: bytes.subarray(2), bomConsumed: true };
    }
    return { bytes, bomConsumed: false };
  }
  // Plain utf-8: if BOM present, strip it so first header cell is clean.
  if (
    encoding === "utf-8" &&
    bytes.length >= 3 &&
    bytes[0] === 0xef &&
    bytes[1] === 0xbb &&
    bytes[2] === 0xbf
  ) {
    return { bytes: bytes.subarray(3), bomConsumed: true };
  }
  return { bytes, bomConsumed: false };
}

/**
 * Decode CSV bytes with an explicit encoding. On replacement-character failure
 * for UTF family, return failure and do not try another encoding.
 */
export function decodeCsvBytes(
  bytes: Uint8Array,
  encoding: ImportEncoding = FACTORY_IMPORT_ENCODING,
): DecodeResult {
  const bomHint = sniffBom(bytes);
  const prepared = stripBomForEncoding(bytes, encoding);
  const label = decoderLabel(encoding);

  // Prefer fatal UTF decode so invalid sequences do not silently replace.
  const useFatal =
    encoding === "utf-8" ||
    encoding === "utf-8-bom" ||
    encoding === "utf-16le" ||
    encoding === "utf-16be";

  try {
    const decoder = new TextDecoder(label, { fatal: useFatal });
    const text = decoder.decode(prepared.bytes);
    if (!useFatal && text.includes("\uFFFD")) {
      return {
        ok: false,
        encoding,
        reason:
          `Decode of ${encoding} produced replacement characters (U+FFFD). ` +
          `Choose another encoding explicitly — SpinoML will not guess a second encoding (P-02).`,
        bomHint,
      };
    }
    return {
      ok: true,
      text,
      encoding,
      bomConsumed: prepared.bomConsumed,
    };
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    return {
      ok: false,
      encoding,
      reason:
        `Failed to decode as ${encoding}: ${msg}. ` +
        `Choose another encoding explicitly — SpinoML will not guess a second encoding (P-02).`,
      bomHint,
    };
  }
}

/** BOM hint for UI only — never applied as a silent second decode. */
export function bomEncodingHint(bytes: Uint8Array): ImportEncoding | null {
  return sniffBom(bytes);
}

/**
 * Encoding for the "auto" setting, with evidence (Phase 4). One decision,
 * shown to the user — the file is then decoded once with it (P-02: no silent
 * second attempt after a failed decode).
 * - BOM → that encoding (certain).
 * - Valid UTF-8 → "utf-8" (pure ASCII is also valid UTF-8).
 * - Otherwise "windows-1252" (superset of ISO-8859-1 for printable text),
 *   low confidence: the user should check accented characters in the preview.
 */
export function detectEncoding(bytes: Uint8Array): {
  value: ImportEncoding;
  confidence: number;
  evidence: string;
} {
  const bom = sniffBom(bytes);
  if (bom) {
    return { value: bom, confidence: 1, evidence: `The file starts with a ${bom} byte-order mark.` };
  }
  const sample = bytes.subarray(0, 1 << 20);
  // UTF-16 without a byte-order mark: ASCII text has a zero byte in every other position.
  const probe = sample.subarray(0, Math.min(sample.length, 4096) & ~1);
  if (probe.length >= 8) {
    let zeroEven = 0;
    let zeroOdd = 0;
    for (let i = 0; i < probe.length; i += 2) {
      if (probe[i] === 0) zeroEven++;
      if (probe[i + 1] === 0) zeroOdd++;
    }
    const half = probe.length / 2;
    if (zeroOdd / half > 0.4 && zeroEven / half < 0.05) {
      return { value: "utf-16le", confidence: 0.9, evidence: `No byte-order mark, but ${Math.round((100 * zeroOdd) / half)}% of the odd bytes are zero: UTF-16 little-endian.` };
    }
    if (zeroEven / half > 0.4 && zeroOdd / half < 0.05) {
      return { value: "utf-16be", confidence: 0.9, evidence: `No byte-order mark, but ${Math.round((100 * zeroEven) / half)}% of the even bytes are zero: UTF-16 big-endian.` };
    }
  }
  try {
    new TextDecoder("utf-8", { fatal: true }).decode(sample);
    const ascii = sample.every((b) => b < 0x80);
    return {
      value: "utf-8",
      confidence: ascii ? 1 : 0.95,
      evidence: ascii
        ? "Only ASCII characters: UTF-8 and single-byte encodings read it identically."
        : "The bytes form valid UTF-8 (multi-byte characters decode without error).",
    };
  } catch {
    let offset = 0;
    // Locate the first invalid sequence for the evidence text.
    for (let lo = 0, hi = sample.length; lo < hi; ) {
      const mid = (lo + hi) >> 1;
      try {
        new TextDecoder("utf-8", { fatal: true }).decode(sample.subarray(0, mid));
        lo = mid + 1;
        offset = mid;
      } catch {
        hi = mid;
      }
    }
    return {
      value: "windows-1252",
      confidence: 0.6,
      evidence: `Not valid UTF-8 (first invalid byte near offset ${offset}); Windows-1252 assumed — check accented characters in the preview, or pick ISO-8859-1.`,
    };
  }
}
