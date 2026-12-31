
p, _ = net(d["p0"], d["w"], [4], d["X"])
p = torch.tensor(d["p0"], requires_grad=True)
opt = torch.optim.LBFGS([p], lr=1, max_iter=25, history_size=5)
y = torch.tensor(d["y"])
def closure():
    opt.zero_grad()
    off = 0; h = torch.tensor(d["X"])
    W = p[0:12].reshape(4, 3); b = p[12:16]; h = torch.tanh(h @ W.T + b)
    W2 = p[16:20].reshape(1, 4); b2 = p[20:21]; z = (h @ W2.T + b2)[:, 0]
    loss = ((z - y) ** 2).mean(); loss.backward(); return loss
opt.step(closure)
print(json.dumps(p.detach().tolist()))
