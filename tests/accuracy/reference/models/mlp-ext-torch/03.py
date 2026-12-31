
th = torch.tensor(d["theta"])
opt = getattr(torch.optim, d["name"])([th], lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=d["wd"])
for gr in d["grads"]:
    th.grad = torch.tensor(gr); opt.step()
print(json.dumps(th.tolist()))
