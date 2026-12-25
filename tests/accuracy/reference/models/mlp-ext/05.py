
import json, math
def wr(ep, T0=3, Tm=2, base=0.1, eta=0.001):
    if ep >= T0:
        n = int(math.log((ep / T0 * (Tm - 1) + 1), Tm)); Tc = ep - T0 * (Tm ** n - 1) / (Tm - 1); Ti = T0 * Tm ** n
    else:
        Tc, Ti = ep, T0
    return eta + (base - eta) * (1 + math.cos(math.pi * Tc / Ti)) / 2
def ann(s, e, p): return e + (s - e) / 2.0 * (math.cos(math.pi * p) + 1)
def oc(step, total=37, mx=0.05, pct=0.25, div=20, fdiv=1e3, bm=0.8, xm=0.95):
    init = mx / div; mn = init / fdiv
    e1 = float(pct * total) - 1; e2 = float(total) - 1
    if step <= e1:
        p = step / e1; return [ann(init, mx, p), ann(xm, bm, p)]
    p = (step - e1) / (e2 - e1); return [ann(mx, mn, p), ann(bm, xm, p)]
print(json.dumps({"wr": [wr(e) for e in range(46)], "lin": [0.1 * (1 + (0.2 - 1) * min(e, 8) / 8) for e in range(12)], "oc": [oc(s) for s in range(37)]}))
