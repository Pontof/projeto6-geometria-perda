import torch

def hvp(loss_fn, params, v):
    """Produto Hessiana-vetor sem formar H (Prop. 10.1)."""
    g = torch.autograd.grad(loss_fn(), params, create_graph=True)
    gv = sum((gi * vi).sum() for gi, vi in zip(g, v))
    return torch.autograd.grad(gv, params)


def directional_second_derivative(loss_fn, params, v):
    """Segunda derivada direcional D_v^2 L = v^T H v (Prop. 10.2)."""
    Hv = hvp(loss_fn, params, v)
    return sum((vi * hvi).sum() for vi, hvi in zip(v, Hv)).item()


def lambda_max(loss_fn, params, iters=20, v=None, shift=0.0):
    """Iteração de potências sobre H - shift*I (Prop. 10.3). Retorna (λ_H, vetor)."""
    if v is None:
        v = [torch.randn_like(p) for p in params]
    n = sum((x**2).sum() for x in v).sqrt()
    if n == 0:
        raise ValueError("Vetor inicial v não pode ser nulo.")
    v = [x / n for x in v]
    lam = 0.0
    for _ in range(iters):
        Hv = hvp(loss_fn, params, v)
        if shift != 0.0:
            Hv_eff = [h - shift * vi for h, vi in zip(Hv, v)]
        else:
            Hv_eff = Hv
        lam = sum((a * b).sum() for a, b in zip(Hv, v)).item()  # vᵀHv
        n = sum((h**2).sum() for h in Hv_eff).sqrt()
        if n == 0:
            break
        v = [h / n for h in Hv_eff]
    return lam, v


def grad_norm_and_trace(loss_fn, params, num_vectors=10, generator=None):
    """Calcula ||∇l_i||_2 e tr(∇²l_i) na mesma passada de grafo."""
    if num_vectors <= 0:
        raise ValueError("num_vectors deve ser positivo.")
    g = torch.autograd.grad(loss_fn(), params, create_graph=True)
    gnorm = sum((gi.detach() ** 2).sum() for gi in g).sqrt().item()
    total = 0.0
    for k in range(num_vectors):
        z = [
            torch.empty_like(p).bernoulli_(0.5, generator=generator).mul_(2.0).sub_(1.0)
            for p in params
        ]
        gz = sum((gi * zi).sum() for gi, zi in zip(g, z))
        Hz = torch.autograd.grad(gz, params, retain_graph=(k < num_vectors - 1))
        total += sum((zi * hzi).sum() for zi, hzi in zip(z, Hz)).item()
    return gnorm, total / num_vectors

def hutchinson_trace(loss_fn, params, num_vectors=10, generator=None):
    """Estimador de traço de Hutchinson com vetores ±1 (Prop. 10.4)."""
    _, trace = grad_norm_and_trace(loss_fn, params, num_vectors=num_vectors, generator=generator)
    return trace
