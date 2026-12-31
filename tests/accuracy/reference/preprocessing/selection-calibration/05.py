import json, sys, numpy as np
print(json.dumps([float(np.std(r)) for r in json.loads(sys.stdin.read())]))
