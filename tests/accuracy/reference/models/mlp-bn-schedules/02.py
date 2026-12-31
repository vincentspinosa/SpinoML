
import json, sys, torch, torch.nn as nn
p = json.loads(sys.stdin.read())
bn = nn.BatchNorm1d(p["C"], eps=p["eps"], momentum=0.1, dtype=torch.float64)
with torch.no_grad():
  bn.weight.copy_(torch.tensor(p["gamma"], dtype=torch.float64))
  bn.bias.copy_(torch.tensor(p["beta"], dtype=torch.float64))
  bn.running_mean.copy_(torch.tensor(p["rm"], dtype=torch.float64))
  bn.running_var.copy_(torch.tensor(p["rv"], dtype=torch.float64))
bn.eval()
x = torch.tensor(p["x"], dtype=torch.float64)
y = bn(x)
print(json.dumps({"y": y.detach().tolist()}))
