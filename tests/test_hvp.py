import torch
from src.hvp import lambda_max

def test_lambda_max_bate_com_hessiana_exata():
    torch.manual_seed(0)
    X = torch.randn(50, 4)
    y = torch.randint(0, 2, (50,))
    w = torch.randn(4, 2, requires_grad=True)   # regressão logística

    def loss_fn():
        return torch.nn.functional.cross_entropy(X @ w, y)

    lam, _ = lambda_max(loss_fn, [w], iters=200)

    f = lambda wf: torch.nn.functional.cross_entropy(X @ wf.view(4, 2), y)
    H = torch.autograd.functional.hessian(f, w.detach().flatten())
    lam_exato = torch.linalg.eigvalsh(H).max().item()

    assert abs(lam - lam_exato) < 1e-3