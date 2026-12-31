

/** sklearn `compute_class_weight` for dict / balanced → parallel to sorted `classes`. */
export function computeClassWeightMultipliers(
  classes: number[],
  y: number[],
  classWeight: Record<number, number> | "balanced" | undefined,
): number[] {
  const k = classes.length;
  const out = new Array<number>(k).fill(1);
  if (classWeight == null) return out;
  if (classWeight === "balanced") {
    const counts = new Array<number>(k).fill(0);
    for (let i = 0; i < y.length; i++) {
      const yi = y[i]!;
      const ix = classes.indexOf(yi);
      if (ix < 0) throw new Error(`classWeight: unknown label ${yi}`);
      counts[ix]!++;
    }
    const n = y.length;
    for (let c = 0; c < k; c++) {
      const nC = counts[c]!;
      if (nC < 1) throw new Error("classWeight balanced: empty class");
      out[c] = n / (k * nC);
    }
    return out;
  }
  for (let c = 0; c < k; c++) {
    const lab = classes[c]!;
    if (!Object.prototype.hasOwnProperty.call(classWeight, lab)) {
      throw new Error(`classWeight missing label ${lab}`);
    }
    const w = classWeight[lab]!;
    if (!(w > 0) || !Number.isFinite(w)) {
      throw new Error(`classWeight[${lab}] must be finite > 0`);
    }
    out[c] = w;
  }
  return out;
}
