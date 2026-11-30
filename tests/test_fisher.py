import torch
from src.fisher import lambda_max_fisher

def test_fisher_igual_hessiana_no_modelo_linear():
    torch.manual_seed(0)
    N, D, C = 60, 4, 3
    X = torch.randn(N, D, dtype=torch.float64)
    y = torch.randint(0, C, (N,))
    model = torch.nn.Linear(D, C, bias=False).double()

    lam_F, _ = lambda_max_fisher(model, X, iters=300)

    w0 = model.weight.detach().flatten()
    f = lambda w: torch.nn.functional.cross_entropy(X @ w.view(C, D).T, y)
    H = torch.autograd.functional.hessian(f, w0)
    lam_H = torch.linalg.eigvalsh(H).max().item()

    assert abs(lam_F - lam_H) < 1e-6