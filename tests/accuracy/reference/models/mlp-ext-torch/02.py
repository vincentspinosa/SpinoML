
v, gs = [], []
for k in range(6, 14):
    x = torch.tensor(d["xs"], requires_grad=True); y = ACT[k](x); y.sum().backward()
    v.append(y.detach().tolist()); gs.append(x.grad.tolist())
print(json.dumps({"v": v, "g": gs}))
