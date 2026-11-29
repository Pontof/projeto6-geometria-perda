import torch

def hvp(loss_fn, params, v):
    """Produto Hessiana-vetor sem formar H (Prop. 10.1)."""
    g = torch.autograd.grad(loss_fn(), params, create_graph=True)
    gv = sum((gi * vi).sum() for gi, vi in zip(g, v))
    return torch.autograd.grad(gv, params)

def lambda_max(loss_fn, params, iters=20, v=None):
    """Iteração de potências (Prop. 10.3). Retorna (λ, vetor)."""
    if v is None:
        v = [torch.randn_like(p) for p in params]
    n = sum((x**2).sum() for x in v).sqrt()
    v = [x / n for x in v]
    lam = 0.0
    for _ in range(iters):
        Hv = hvp(loss_fn, params, v)
        lam = sum((a * b).sum() for a, b in zip(Hv, v)).item()  # vᵀHv
        n = sum((h**2).sum() for h in Hv).sqrt()
        v = [h / n for h in Hv]
    return lam, v