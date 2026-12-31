
import json, sys, math
import torch
torch.set_default_dtype(torch.float64)
F = torch.nn.functional
d = json.loads(sys.stdin.read())
ACT = {0: lambda x: x, 1: F.relu, 4: torch.tanh, 6: F.gelu, 7: F.selu, 8: F.silu, 9: F.mish, 10: F.softplus, 11: F.hardswish, 12: F.hardtanh, 13: F.softsign}
def net(params, widths, acts, X):
    off = 0; h = torch.tensor(X); ws = []
    p = torch.tensor(params, requires_grad=True)
    for L in range(len(widths) - 1):
        fi, fo = widths[L], widths[L + 1]
        W = p[off:off + fi * fo].reshape(fo, fi); off += fi * fo
        b = p[off:off + fo]; off += fo
        h = h @ W.T + b
        if L < len(widths) - 2: h = ACT[acts[L]](h)
    return p, h
