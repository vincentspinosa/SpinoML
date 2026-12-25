
import json, sys
from scipy import stats, special
c = json.loads(sys.stdin.read())
out = {
 "gp": [float(special.gammainc(a, x)) for a, x in c["gam"]],
 "gq": [float(special.gammaincc(a, x)) for a, x in c["gam"]],
 "bi": [float(special.betainc(a, b, x)) for a, b, x in c["beta"]],
 "nc": [float(stats.norm.cdf(z)) for z in c["z"]],
 "ns": [float(stats.norm.sf(z)) for z in c["z"]],
 "tc": [float(stats.t.cdf(t, d)) for t, d in c["t"]],
 "ts": [float(stats.t.sf(t, d)) for t, d in c["t"]],
 "fc": [float(stats.f.cdf(f, a, b)) for f, a, b in c["f"]],
 "fs": [float(stats.f.sf(f, a, b)) for f, a, b in c["f"]],
 "cc": [float(stats.chi2.cdf(x, k)) for x, k in c["chi"]],
 "cs": [float(stats.chi2.sf(x, k)) for x, k in c["chi"]],
 "tq": [float(stats.t.ppf(p, d)) for p, d in c["tq"]],
}
print(json.dumps(out))
