
import json, sys, torch, torch.nn as nn
p = json.loads(sys.stdin.read())
bn = nn.BatchNorm1d(p["C"], eps=p["eps"], momentum=p["momentum"], dtype=torch.float64)
with torch.no_grad():
  bn.weight.copy_(torch.tensor(p["gamma"], dtype=torch.float64))
  bn.bias.copy_(torch.tensor(p["beta"], dtype=torch.float64))
x = torch.tensor(p["x"], dtype=torch.float64, requires_grad=True)
y = bn(x)
loss = (y * torch.tensor(p["dout"], dtype=torch.float64)).sum()
loss.backward()
print(json.dumps({
  "y": y.detach().tolist(),
  "rm": bn.running_mean.tolist(),
  "rv": bn.running_var.tolist(),
  "gx": x.grad.tolist(),
  "gw": bn.weight.grad.tolist(),
  "gb": bn.bias.grad.tolist(),
}))
