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


def vetor_espectral(params, seed, salt=0):
    """Vetor inicial do espectro, fixado pela semente do experimento.

    Não usa o gerador global: a inicialização do modelo pode consumir números
    aleatórios sem mudar este vetor. `salt` 0 é a Hessiana e 1 é a Fisher.
    """
    gerador = torch.Generator(device="cpu")
    gerador.manual_seed((int(seed) + 1) * 1_000_003 + int(salt))
    return [
        torch.randn(tuple(p.shape), dtype=p.dtype, device="cpu", generator=gerador).to(p.device)
        for p in params
    ]


def lambda_max(loss_fn, params, iters=20, v=None, shift=0.0, tol=1e-7):
    """Maior autovalor algébrico via Lanczos matrix-free.

    Requer Hessiana simétrica (como a Hessiana de uma perda C²). `shift` apenas
    desloca o operador durante Lanczos e é compensado no autovalor retornado.
    Ao contrário da iteração de potências simples, isso não confunde o maior
    autovalor positivo com o autovalor de maior magnitude.
    """
    if iters <= 0:
        raise ValueError("iters deve ser positivo.")
    if not params:
        raise ValueError("params não pode ser vazio.")
    if v is None:
        v = [torch.randn_like(p) for p in params]
    if len(v) != len(params) or any(a.shape != p.shape for a, p in zip(v, params)):
        raise ValueError("v deve ter a mesma estrutura e dimensões de params.")

    norm = sum((x.detach() ** 2).sum() for x in v).sqrt()
    if not torch.isfinite(norm) or norm.item() == 0:
        raise ValueError("Vetor inicial v deve ser finito e não nulo.")
    q = [x.detach() / norm for x in v]
    basis, alphas, betas = [], [], []
    q_prev = [torch.zeros_like(x) for x in q]
    beta_prev = 0.0

    for _ in range(iters):
        basis.append(q)
        Hq = hvp(loss_fn, params, q)
        z = [h - shift * qi - beta_prev * pi for h, qi, pi in zip(Hq, q, q_prev)]
        alpha = sum((qi * zi).sum() for qi, zi in zip(q, z))
        alphas.append(alpha.detach())
        z = [zi - alpha * qi for zi, qi in zip(z, q)]

        # Reortogonalização completa evita perda de ortogonalidade em espectros
        # mal condicionados e autovalores dominantes repetidos.
        for qi in basis:
            coeff = sum((a * b).sum() for a, b in zip(qi, z))
            z = [zi - coeff * ai for zi, ai in zip(z, qi)]

        beta = sum((zi ** 2).sum() for zi in z).sqrt()
        if beta.item() <= tol:
            break
        betas.append(beta.detach())
        q_prev, beta_prev = q, beta
        q = [zi / beta for zi in z]

    T = torch.diag(torch.stack(alphas))
    if len(alphas) > 1:
        off = torch.stack(betas[:len(alphas) - 1])
        T = T + torch.diag(off, diagonal=1) + torch.diag(off, diagonal=-1)
    eigvals, eigvecs = torch.linalg.eigh(T)
    coeffs = eigvecs[:, -1]
    ritz = [torch.zeros_like(x) for x in basis[0]]
    for coeff, qi in zip(coeffs, basis):
        ritz = [ri + coeff * xi for ri, xi in zip(ritz, qi)]
    lam = eigvals[-1].item() + shift
    return lam, ritz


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
