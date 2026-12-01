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
        if len(v) != len(names) or any(a.shape != params[n].shape for n, a in zip(names, v)):
            raise ValueError("v deve corresponder aos parâmetros do modelo.")
        _, Jv = jvp(f, (params,), (dict(zip(names, v)),))
        AJv = (prob * Jv - prob * (prob * Jv).sum(1, keepdim=True)) / N
        out = vjp_fn(AJv)[0]
        return [out[n] for n in names]

    return mv

def power_iteration(mv, like, iters=20, v=None):
    """Iteração de potências para operadores semidefinidos positivos."""
    if iters <= 0:
        raise ValueError("iters deve ser positivo.")
    if not like:
        raise ValueError("like não pode ser vazio.")
    if v is None:
        v = [torch.randn_like(p) for p in like]
    if len(v) != len(like) or any(a.shape != p.shape for a, p in zip(v, like)):
        raise ValueError("v deve ter a mesma estrutura e dimensões de like.")
    n = sum((x**2).sum() for x in v).sqrt()
    if not torch.isfinite(n) or n.item() == 0:
        raise ValueError("Vetor inicial v deve ser finito e não nulo.")
    v = [x / n for x in v]
    lam = 0.0
    for _ in range(iters):
        Fv = mv(v)
        lam = sum((a * b).sum() for a, b in zip(Fv, v)).item()
        n = sum((h**2).sum() for h in Fv).sqrt()
        if not torch.isfinite(n):
            raise FloatingPointError("Produto Fisher-vetor não finito.")
        if n.item() == 0:
            return 0.0, v
        v = [h / n for h in Fv]
    Fv = mv(v)
    lam = sum((a * b).sum() for a, b in zip(Fv, v)).item()
    return lam, v

def lambda_max_fisher(model, X, iters=20, v=None):
    like = [p.detach() for p in model.parameters()]
    return power_iteration(fisher_matvec(model, X), like, iters, v)
