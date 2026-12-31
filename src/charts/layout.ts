/**
 * Places the parts of a chart so that none covers another, for the size it is drawn at: axis names
 * along their axes, room for a title of several lines, for a legend and for slanted names, every
 * category named when it fits, the colour scale beside the plot. The same for a file and for a page.
 */
import type { EChartsOption } from "echarts";

type Obj = Record<string, unknown>;
export const arr = (v: unknown): Obj[] => (v === undefined || v === null ? [] : Array.isArray(v) ? (v as Obj[]) : [v as Obj]);
const num = (v: unknown, otherwise: number) => (typeof v === "number" ? v : otherwise);

/** The width of a text in pixels, on average (no font is measured: the same result in Node.js and in a page). */
const textWidth = (s: string, fontSize: number) => s.length * fontSize * 0.58;

/** How many lines `text` takes in `width` pixels, cut between words. */
function linesOf(text: string, fontSize: number, width: number): number {
  let lines = 1;
  let used = 0;
  for (const word of text.split(" ")) {
    const w = textWidth(`${word} `, fontSize);
    if (used && used + w > width) {
      lines++;
      used = 0;
    }
    used += w;
    if (used > width) {
      lines += Math.floor(used / width);
      used %= width;
    }
  }
  return lines;
}

/** An axis limit taken from the data, such as 546468.42: its label says nothing and covers its neighbours. */
const isRaw = (v: unknown) => typeof v === "number" && String(Math.abs(v)).replace(/^0\.0*|\./g, "").replace(/0+$/, "").length > 3;

/** The names of a horizontal axis: side by side when they fit, else slanted, else some of them. `room`: their height. */
function namesUnder(names: string[], fontSize: number, plotWidth: number): { label: Obj; room: number } {
  const each = plotWidth / Math.max(1, names.length);
  const longest = Math.max(0, ...names.map((n) => textWidth(n, fontSize)));
  if (longest + 6 <= each) return { label: { interval: 0, rotate: 0, hideOverlap: false }, room: fontSize + 8 };
  // On two or three lines, when each word fits.
  if (names.every((n) => n.split(" ").every((w) => textWidth(w, fontSize) + 8 <= each))) {
    const lines = Math.max(...names.map((n) => linesOf(n, fontSize, each - 8)));
    if (lines <= 3) return { label: { interval: 0, rotate: 0, hideOverlap: false, width: Math.floor(each - 8), overflow: "break", lineHeight: fontSize + 3 }, room: lines * (fontSize + 3) + 8 };
  }
  const width = Math.min(longest + 4, fontSize * 11);
  const room = Math.round(width * 0.71 + fontSize + 6);
  if (fontSize * 1.5 <= each) return { label: { interval: 0, rotate: 45, hideOverlap: false, width, overflow: "truncate", ellipsis: "…" }, room };
  return { label: { rotate: 45, width, overflow: "truncate", ellipsis: "…", hideOverlap: true }, room };
}

/** The option with its parts placed for a drawing of `width` × `height` pixels, with texts of `fontSize`. */
export function layoutOption(option: EChartsOption, size: { width: number; height: number; fontSize: number }): EChartsOption {
  const { width, height, fontSize: fs } = size;
  // A line's mark in the legend has the colour of the line.
  const series = arr(option.series).map((s) => {
    const color = s.type === "line" ? (s.lineStyle as Obj | undefined)?.color : undefined;
    return color && !(s.itemStyle as Obj | undefined)?.color ? { ...s, itemStyle: { ...((s.itemStyle as Obj | undefined) ?? {}), color } } : s;
  });

  const titles = arr(option.title).map((t, i): Obj => ({ ...t, textStyle: { ...((t.textStyle as Obj) ?? {}), fontSize: i ? fs : fs + 2, lineHeight: Math.round((fs + 2) * 1.25), width: width - 40, overflow: "break" }, top: 2, padding: 5 }));
  const titleLines = titles[0]?.text ? linesOf(String(titles[0].text), fs + 2, width - 40) : 0;
  const top = titleLines ? 7 + titleLines * Math.round((fs + 2) * 1.25) + fs : fs;

  const notes = arr(option.graphic).filter((g) => g.type === "text" && g.bottom !== undefined);
  const noteLines = notes[0] ? linesOf(String((notes[0].style as Obj | undefined)?.text ?? ""), fs - 1, width - 16) : 0;
  const noteRoom = noteLines ? noteLines * (fs + 3) + 4 : 0;
  const graphic = arr(option.graphic).map((g) => (g.type === "text" ? { ...g, ...(g.bottom !== undefined ? { bottom: 2 } : {}), style: { ...(g.style as Obj), width: width - 16, overflow: "break", textAlign: "center", fontSize: fs - 1 } } : g));

  // The legend, below everything but a note: on one or two lines, else with arrows to turn its pages.
  const names = [...new Set(series.map((s) => s.name).filter((n): n is string => typeof n === "string" && n !== ""))];
  let legendRoom = 0;
  const legends = arr(option.legend).map((l) => {
    if (l.show === false || l.bottom === undefined) return l;
    const shown = Array.isArray(l.data) ? (l.data as unknown[]).map((d) => (typeof d === "string" ? d : String((d as Obj).name))) : names;
    let rows = 1;
    let used = 0;
    for (const n of shown) {
      const w = textWidth(n, fs) + 14 + 5 + 10;
      if (used && used + w > width - 20) {
        rows++;
        used = 0;
      }
      used += w;
    }
    const pages = rows > 3;
    legendRoom = (pages ? 1 : rows) * (fs + 9) + 4;
    return { ...l, bottom: noteRoom, itemWidth: 14, itemHeight: 8, itemGap: 10, ...(pages ? { type: "scroll" } : {}) };
  });

  const xs = arr(option.xAxis);
  const ys = arr(option.yAxis);
  const grids = arr(option.grid);
  const scales = arr(option.visualMap).filter((v) => v.show !== false);
  const right = Math.max(num(grids[0]?.right, 24), scales.length ? Math.round(fs * 5.5) : 0, 16);
  const visualMap = arr(option.visualMap).map((v) => (v.show === false ? v : { ...v, orient: "vertical", left: undefined, bottom: undefined, right: 4, top: "middle", itemWidth: 10, itemHeight: Math.min(140, Math.round(height * 0.3)) }));
  // The line of an axis stays at the edge of the plot, also when 0 is inside.
  const edge = (a: Obj, other: Obj | undefined): Obj => (a.type !== "category" && other?.type !== "category" ? { axisLine: { ...((a.axisLine as Obj) ?? {}), onZero: false } } : {});
  const value = (a: Obj): Obj => ({ hideOverlap: true, ...(isRaw(a.min) ? { showMinLabel: false } : {}), ...(isRaw(a.max) ? { showMaxLabel: false } : {}) });
  const out: Obj = {
    ...option,
    ...(series.length ? { series } : {}),
    ...(titles.length ? { title: titles } : {}),
    ...(graphic.length ? { graphic } : {}),
    ...(legends.length ? { legend: legends } : {}),
    ...(visualMap.length ? { visualMap } : {}),
  };
  if (!xs.length || !ys.length) return out as EChartsOption;

  // Several plots (one above the other): only the first top and the last bottom move.
  if (grids.length > 1) {
    const labels = fs + 10;
    out.grid = grids.map((g, i) => ({
      ...g,
      left: Math.max(num(g.left, 0), Math.round(fs * 5)),
      ...(typeof g.top === "number" ? { top: Math.max(g.top, top) } : {}),
      ...(i === grids.length - 1 && typeof g.bottom === "number" ? { bottom: noteRoom + legendRoom + labels + fs + 10 } : {}),
    }));
    const place = (gap: number) => (a: Obj) => ({ ...a, ...(a.name ? { nameLocation: "middle", nameGap: gap } : {}), axisLabel: { ...value(a), ...((a.axisLabel as Obj) ?? {}) } });
    out.xAxis = xs.map(place(labels + 4));
    out.yAxis = ys.map(place(Math.round(fs * 3.4)));
    return out as EChartsOption;
  }

  // One plot, with one or two vertical axes.
  const hidden = (a: Obj | undefined) => !a || a.show === false;
  let left = 16;
  const yAxis = ys.map((a, i) => {
    if (hidden(a)) return a;
    if (a.type !== "category") {
      if (i === 0) left = Math.round(fs * (a.name ? 5.6 : 4.2));
      return { ...a, ...(a.name ? { nameLocation: "middle", nameGap: Math.round(fs * (i ? 3.2 : 4)) } : {}), ...edge(a, xs[0]), axisLabel: { ...value(a), ...((a.axisLabel as Obj) ?? {}) } };
    }
    const all = (Array.isArray(a.data) ? a.data : []).map(String);
    const longest = Math.min(Math.max(fs, ...all.map((n) => textWidth(n, fs))) + 4, width * 0.38);
    left = Math.round(longest + 12 + (a.name ? fs + 10 : 0));
    return { ...a, ...(a.name ? { nameLocation: "middle", nameGap: Math.round(longest + 12) } : {}), axisLabel: { interval: all.length * fs * 1.2 <= height - top - 60 ? 0 : "auto", width: Math.round(longest), overflow: "truncate", ellipsis: "…", ...((a.axisLabel as Obj) ?? {}) } };
  });
  const rightRoom = ys.length > 1 && !hidden(ys[1]) ? Math.round(fs * 5) : right;
  let labelRoom = fs + 8;
  const xAxis = xs.map((a, i) => {
    if (hidden(a)) return a;
    if (a.type !== "category") return { ...a, ...(a.name ? { nameLocation: "middle", nameGap: fs + 14 } : {}), ...edge(a, ys[0]), axisLabel: { ...value(a), ...((a.axisLabel as Obj) ?? {}) } };
    const { label, room } = namesUnder((Array.isArray(a.data) ? a.data : []).map(String), fs, width - left - rightRoom);
    if (i === 0) labelRoom = room;
    return { ...a, ...(a.name ? { nameLocation: "middle", nameGap: room + 6 } : {}), axisLabel: { ...((a.axisLabel as Obj) ?? {}), ...label } };
  });
  const named = xs.some((a) => !hidden(a) && a.name);
  // On a small drawing, the plot keeps a third of the height, whatever is written around it.
  const bottom = Math.min(noteRoom + legendRoom + (hidden(xs[0]) ? 8 : labelRoom) + (named ? fs + 10 : 4), Math.round(height * 0.67 - top));
  // A name longer than its axis is cut.
  const cut = (a: Obj, room: number): Obj => (a.name ? { ...a, nameTruncate: { maxWidth: Math.round(room), ellipsis: "…" } } : a);
  out.xAxis = xAxis.map((a) => cut(a, width - 16));
  out.yAxis = yAxis.map((a) => cut(a, height - top - bottom + 30));
  out.grid = { ...(grids[0] ?? {}), left, right: rightRoom, top, bottom, width: undefined, height: undefined };
  return out as EChartsOption;
}
