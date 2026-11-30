import torch
from src.optimizers_6b import (
    logistic_loss_grad_hess_fisher,
    SimpleMLP,
    compute_empirical_fisher_and_gn,
)


def test_prop_10_7_hessian_equals_fisher_logistic():
    torch.manual_seed(42)
    N, D = 50, 5
    X = torch.randn(N, D, dtype=torch.float64)
    theta = torch.randn(D, dtype=torch.float64)

    y1 = torch.randint(0, 2, (N,), dtype=torch.float64) * 2 - 1
    y2 = -y1

    _, _, H1, F1 = logistic_loss_grad_hess_fisher(X, y1, theta)
    _, _, H2, F2 = logistic_loss_grad_hess_fisher(X, y2, theta)

    assert torch.allclose(H1, F1, atol=1e-12)
    assert torch.allclose(H1, H2, atol=1e-12)


def test_prop_10_8_gauss_newton_decomposition():
    torch.manual_seed(42)
    model = SimpleMLP(input_dim=4, hidden_dim=3, num_classes=2).double()
    X = torch.randn(10, 4, dtype=torch.float64)
    y = torch.randint(0, 2, (10,))

    _, G_gn = compute_empirical_fisher_and_gn(model, X, y)

    eigvals_gn = torch.linalg.eigvalsh(G_gn)
    assert torch.all(eigvals_gn >= -1e-10)

    params_tuple = tuple(model.parameters())

    def loss_fn(*params):
        h = torch.tanh(X @ params[0].T + params[1])
        logits = h @ params[2].T + params[3]
        return torch.nn.functional.cross_entropy(logits, y)

    H_blocks = torch.autograd.functional.hessian(loss_fn, params_tuple)
    rows = []
    for i in range(len(params_tuple)):
        row_blocks = []
        for j in range(len(params_tuple)):
            ni = params_tuple[i].numel()
            nj = params_tuple[j].numel()
            row_blocks.append(H_blocks[i][j].reshape(ni, nj))
        rows.append(torch.cat(row_blocks, dim=1))
    H_exact = torch.cat(rows, dim=0)

    residual = H_exact - G_gn
    assert torch.norm(residual) > 1e-5


def test_prop_10_9_linear_reparameterization_invariance():
    torch.manual_seed(42)
    N, D = 40, 4
    X = torch.randn(N, D, dtype=torch.float64)
    y = torch.randint(0, 2, (N,), dtype=torch.float64) * 2 - 1

    A = torch.diag(torch.tensor([1.0, 10.0, 0.1, 5.0], dtype=torch.float64))

    phi = torch.randn(D, dtype=torch.float64)
    theta = A @ phi

    _, grad_theta, H_theta, F_theta = logistic_loss_grad_hess_fisher(X, y, theta)

    X_tilde = X @ A
    _, grad_phi, H_phi, F_phi = logistic_loss_grad_hess_fisher(X_tilde, y, phi)

    assert torch.allclose(grad_phi, A.T @ grad_theta, atol=1e-11)
    assert torch.allclose(H_phi, A.T @ H_theta @ A, atol=1e-11)

    lr = 0.5
    theta_gd = theta - lr * grad_theta
    phi_gd = phi - lr * grad_phi
    assert not torch.allclose(A @ phi_gd, theta_gd, atol=1e-4)

    theta_newton = theta - torch.linalg.solve(H_theta, grad_theta)
    phi_newton = phi - torch.linalg.solve(H_phi, grad_phi)
    assert torch.allclose(A @ phi_newton, theta_newton, atol=1e-10)

    theta_nat = theta - lr * torch.linalg.solve(F_theta, grad_theta)
    phi_nat = phi - lr * torch.linalg.solve(F_phi, grad_phi)
    assert torch.allclose(A @ phi_nat, theta_nat, atol=1e-10)