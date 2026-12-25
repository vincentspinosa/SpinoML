/**
 * Chart image files that carry their chart document (MVP plan M5.3, D15 / D16): a PNG with a
 * `tEXt` chunk "spinoml-chart", and a one-page PDF with the chart as a JPEG image and the document
 * in the Info dictionary (/SpinoMLChart). Reading them back gives the document (re-import).
 * Byte layout only; no rendering here (the image comes from `svgToPng` / a canvas).
 */
import { crc32 } from "../project/zip";

const KEY = "spinoml-chart";
const enc = new TextEncoder();
const dec = new TextDecoder();

function u32(n: number): Uint8Array {
  return new Uint8Array([(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255]);
}

function concat(parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

/**
 * Non-ASCII characters as JSON \uXXXX escapes: the text is a JSON document, where they only occur
 * inside strings, so the escaped text is the same JSON (read back as is, no decoding).
 */
function asciiJson(text: string): string {
  return text.replace(/[^\x20-\x7e\n\r\t]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);
}

/** PNG with a tEXt chunk (the chart document, ASCII JSON) right after IHDR. */
export function embedPngText(png: Uint8Array, text: string, keyword = KEY): Uint8Array {
  if (png.length < 33 || png[12] !== 0x49 || png[13] !== 0x48 || png[14] !== 0x44 || png[15] !== 0x52) throw new Error("Not a PNG file.");
  const ascii = asciiJson(text);
  const body = concat([enc.encode("tEXt"), enc.encode(keyword), new Uint8Array([0]), enc.encode(ascii)]);
  const chunk = concat([u32(body.length - 4), body, u32(crc32(body))]);
  const ihdrEnd = 8 + 4 + 4 + 13 + 4;
  return concat([png.subarray(0, ihdrEnd), chunk, png.subarray(ihdrEnd)]);
}

/** The text of a PNG tEXt chunk with this keyword, or null. */
export function readPngText(png: Uint8Array, keyword = KEY): string | null {
  let o = 8;
  while (o + 8 <= png.length) {
    const len = ((png[o]! << 24) | (png[o + 1]! << 16) | (png[o + 2]! << 8) | png[o + 3]!) >>> 0;
    const type = dec.decode(png.subarray(o + 4, o + 8));
    if (type === "tEXt") {
      const data = png.subarray(o + 8, o + 8 + len);
      const z = data.indexOf(0);
      if (z > 0 && dec.decode(data.subarray(0, z)) === keyword) {
        return dec.decode(data.subarray(z + 1));
      }
    }
    if (type === "IEND") break;
    o += 12 + len;
  }
  return null;
}

function pdfString(s: string): string {
  // Literal string, ASCII only (the JSON with non-ASCII as \uXXXX), with ( ) \ escaped.
  const ascii = asciiJson(s);
  return `(${ascii.replace(/\\/g, "\\\\").replace(/\(/g, "\\(").replace(/\)/g, "\\)")})`;
}

/**
 * One-page PDF (page = the image size in mm) showing a JPEG; the chart document goes in the Info
 * dictionary. `jpeg` must be a baseline JPEG (canvas.toBlob("image/jpeg")).
 */
export function chartPdf(jpeg: Uint8Array, pixelWidth: number, pixelHeight: number, widthMm: number, heightMm: number, documentText?: string): Uint8Array {
  const wPt = (widthMm / 25.4) * 72;
  const hPt = (heightMm / 25.4) * 72;
  const f = (x: number) => x.toFixed(2);
  const content = `q ${f(wPt)} 0 0 ${f(hPt)} 0 0 cm /Im0 Do Q`;
  const objs: Uint8Array[] = [];
  const text = (s: string) => enc.encode(s);
  objs.push(text("<< /Type /Catalog /Pages 2 0 R >>"));
  objs.push(text("<< /Type /Pages /Kids [3 0 R] /Count 1 >>"));
  objs.push(text(`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${f(wPt)} ${f(hPt)}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>`));
  objs.push(concat([text(`<< /Type /XObject /Subtype /Image /Width ${pixelWidth} /Height ${pixelHeight} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${jpeg.length} >>\nstream\n`), jpeg, text("\nendstream")]));
  objs.push(text(`<< /Length ${content.length} >>\nstream\n${content}\nendstream`));
  objs.push(text(`<< /Producer (SpinoML)${documentText ? ` /SpinoMLChart ${pdfString(documentText)}` : ""} >>`));
  const parts: Uint8Array[] = [text("%PDF-1.4\n%\xE2\xE3\xCF\xD3\n")];
  const offsets: number[] = [];
  let pos = parts[0]!.length;
  objs.forEach((o, i) => {
    offsets.push(pos);
    const p = concat([text(`${i + 1} 0 obj\n`), o, text("\nendobj\n")]);
    parts.push(p);
    pos += p.length;
  });
  const xref = `xref\n0 ${objs.length + 1}\n0000000000 65535 f \n${offsets.map((o) => `${String(o).padStart(10, "0")} 00000 n \n`).join("")}`;
  parts.push(text(`${xref}trailer\n<< /Size ${objs.length + 1} /Root 1 0 R /Info ${objs.length} 0 R >>\nstartxref\n${pos}\n%%EOF\n`));
  return concat(parts);
}

/** The chart document of a PDF written by `chartPdf`, or null. */
export function readPdfChart(pdf: Uint8Array): string | null {
  const s = new TextDecoder("latin1").decode(pdf);
  const i = s.indexOf("/SpinoMLChart (");
  if (i < 0) return null;
  let j = i + "/SpinoMLChart (".length;
  let out = "";
  for (; j < s.length; j++) {
    const c = s[j]!;
    if (c === "\\") {
      out += s[++j] ?? "";
      continue;
    }
    if (c === ")") break;
    out += c;
  }
  return out;
}
