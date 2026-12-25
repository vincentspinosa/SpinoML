
import json, sys, torch
p = json.loads(sys.stdin.read())
pred = torch.tensor(p["pred"], dtype=torch.float64, requires_grad=True)
tgt = torch.tensor(p["tgt"], dtype=torch.float64)
loss = torch.nn.functional.mse_loss(pred, tgt, reduction="mean")
loss.backward()
print(json.dumps({"loss": float(loss), "grad": pred.grad.tolist()}))
