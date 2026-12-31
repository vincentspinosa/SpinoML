import json
from sklearn.model_selection import ParameterGrid
print(json.dumps(list(ParameterGrid({"b": [1, 2], "a": ["x", "y", "z"]}))))
