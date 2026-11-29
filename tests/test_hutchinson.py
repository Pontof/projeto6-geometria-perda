import math
import torch
from src.hvp import grad_norm_and_trace, hutchinson_trace


def test_hutchinson_bate_com_traco_exato():
    torch.manual_seed(0)
    X = torch.randn(40, 5, dtype=torch.float64)
    y = torch.randint(0, 3, (40,))
    w = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)

    loss_fn = lambda: torch.nn.functional.cross_entropy(X @ w, y)

    # 1. Estimativa de Hutchinson com 2000 vetores Rademacher (±1)
    num_vectors = 2000
    gen = torch.Generator().manual_seed(42)
    tr_est = hutchinson_trace(loss_fn, [w], num_vectors=num_vectors, generator=gen)

    # 2. Gabarito: Hessiana completa 15x15 e seu traço exato
    H = torch.autograd.functional.hessian(
        lambda wf: torch.nn.functional.cross_entropy(X @ wf.view(5, 3), y),
        w.detach().flatten(),
    )
    tr_exato = torch.trace(H).item()

    # Tolerância de 3 erros-padrão usando a variância exata da Prop. 10.4
    off_diag_sq = torch.sum(H ** 2).item() - torch.sum(torch.diag(H) ** 2).item()
    std_err = math.sqrt((2.0 * off_diag_sq) / num_vectors)

    assert abs(tr_est - tr_exato) < 3.0 * std_err
