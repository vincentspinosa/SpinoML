import json, sys
from sklearn.metrics import accuracy_score
d = json.loads(sys.stdin.read())
print(json.dumps([accuracy_score([y for y, g in zip(d["y"], d["g"]) if g == G], [p for p, g in zip(d["p"], d["g"]) if g == G]) for G in ["north", "south", "west"]]))
