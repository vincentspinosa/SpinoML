
import json, math
xs = json.loads('''{{v0}}''')
print(json.dumps([math.lgamma(x) for x in xs]))
