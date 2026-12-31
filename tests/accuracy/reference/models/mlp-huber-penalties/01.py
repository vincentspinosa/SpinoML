
import json, sys, torch, torch.nn.functional as F
p = json.loads(sys.stdin.read())
pred = torch.tensor(p["pred"], dtype=torch.float64, requires_grad=True)
tgt = torch.tensor(p["tgt"], dtype=torch.float64)
kind = p["kind"]
if kind == "mse":
  per = (pred - tgt) ** 2
elif kind == "mae":
  per = F.l1_loss(pred, tgt, reduction="none")
elif kind == "huber":
  per = F.huber_loss(pred, tgt, delta=p["delta"], reduction="none")
else:
  raise SystemExit("bad kind")
per.sum().backward()
print(json.dumps({"loss": per.detach().tolist(), "grad": pred.grad.tolist()}))
