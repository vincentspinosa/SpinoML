
import json, sys
import torch
p = json.loads(sys.stdin.read())
theta = torch.tensor(p["theta"], dtype=torch.float64, requires_grad=False)
grads = [torch.tensor(g, dtype=torch.float64) for g in p["grads"]]
name = p["opt"]
kw = dict(lr=p["lr"])
if name == "AdamW":
  kw.update(betas=tuple(p["betas"]), eps=p["eps"], weight_decay=p["weight_decay"], amsgrad=bool(p.get("amsgrad", False)))
  opt = torch.optim.AdamW([theta], **kw)
elif name == "RMSprop":
  kw.update(alpha=p["alpha"], eps=p["eps"], weight_decay=p["weight_decay"], momentum=p.get("momentum", 0.0), centered=bool(p.get("centered", False)))
  opt = torch.optim.RMSprop([theta], **kw)
elif name == "Adagrad":
  kw.update(eps=p["eps"], weight_decay=p["weight_decay"], lr_decay=p.get("lr_decay", 0.0))
  opt = torch.optim.Adagrad([theta], **kw)
elif name == "Adadelta":
  kw.update(rho=p["rho"], eps=p["eps"], weight_decay=p["weight_decay"])
  opt = torch.optim.Adadelta([theta], **kw)
elif name == "Adam":
  kw.update(betas=tuple(p["betas"]), eps=p["eps"], weight_decay=p["weight_decay"])
  opt = torch.optim.Adam([theta], **kw)
else:
  raise SystemExit("unknown opt")
for g in grads:
  opt.zero_grad(set_to_none=False)
  theta.grad = g.clone()
  opt.step()
print(json.dumps({"params": theta.detach().tolist(), "torch": torch.__version__}))
