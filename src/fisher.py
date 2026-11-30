import torch
from torch.func import functional_call, jvp, vjp

def fisher_matvec(model, X):
    """Retorna mv(v) = F v, com F = (1/N) Σ Jᵀ (diag(p) - p pᵀ) J (Gauss-Newton)."""
    names = [n for n, _ in model.named_parameters()]
    params = {n: p.detach() for n, p in model.named_parameters()}
    f = lambda p: functional_call(model, p, (X,))
    logits, vjp_fn = vjp(f, params)
    prob = torch.softmax(logits, dim=1)
    N = X.shape[0]

    def mv(v):
        _, Jv = jvp(f, (params,), (dict(zip(names, v)),))
        AJv = (prob * Jv - prob * (prob * Jv).sum(1, keepdim=True)) / N
        out = vjp_fn(AJv)[0]
        return [out[n] for n in names]

    return mv

def power_iteration(mv, like, iters=20, v=None):
    """Iteração de potências para um produto matriz-vetor genérico."""
    if v is None:
        v = [torch.randn_like(p) for p in like]
    n = sum((x**2).sum() for x in v).sqrt()
    v = [x / n for x in v]
    lam = 0.0
    for _ in range(iters):
        Fv = mv(v)
        lam = sum((a * b).sum() for a, b in zip(Fv, v)).item()
        n = sum((h**2).sum() for h in Fv).sqrt()
        v = [h / n for h in Fv]
    return lam, v

def lambda_max_fisher(model, X, iters=20, v=None):
    like = [p.detach() for p in model.parameters()]
    return power_iteration(fisher_matvec(model, X), like, iters, v)