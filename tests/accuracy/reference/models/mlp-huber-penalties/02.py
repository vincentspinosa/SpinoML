
import json, sys, torch
p = json.loads(sys.stdin.read())
t = torch.tensor(p["g"], dtype=torch.float64, requires_grad=True)
t.grad = torch.tensor(p["g"], dtype=torch.float64)
torch.nn.utils.clip_grad_norm_([t], max_norm=p["max_norm"])
print(json.dumps({"g": t.grad.tolist()}))
