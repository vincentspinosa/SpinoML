
import json, sys
from scipy import special
p = json.loads(sys.stdin.read())
print(json.dumps({
  "erf": [float(special.erf(x)) for x in p["xs"]],
  "ppf": [float(special.ndtri(v)) for v in p["ps"]],
  "erfinv": [float(special.erfinv(v)) for v in p["ys"]],
}))
