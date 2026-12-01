import torch
from src.hvp import directional_second_derivative, hvp, lambda_max


def test_hvp_bate_com_hessiana_e_diferenca_central():
    """Valida Prop. 10.1: HVP via AD vs. Hessiana exata e diferença central O(h²)."""
    torch.manual_seed(0)
    X = torch.randn(30, 4, dtype=torch.float64)
    y = torch.randint(0, 2, (30,))
    w = torch.randn(4, 2, dtype=torch.float64, requires_grad=True)
    v = torch.randn_like(w)

    def loss_fn():
        return torch.nn.functional.cross_entropy(X @ w, y)

    (hv_ad,) = hvp(loss_fn, [w], [v])

    f = lambda wf: torch.nn.functional.cross_entropy(X @ wf.view(4, 2), y)
    H = torch.autograd.functional.hessian(f, w.detach().flatten())
    hv_exact = (H @ v.flatten()).view_as(w)
    assert torch.allclose(hv_ad, hv_exact, atol=1e-10, rtol=1e-10)

    # Aproximação central [∇L(θ+hv) - ∇L(θ-hv)] / (2h)
    h = 1e-5
    g_plus = torch.autograd.functional.jacobian(f, (w.detach() + h * v).flatten())
    g_minus = torch.autograd.functional.jacobian(f, (w.detach() - h * v).flatten())
    hv_central = ((g_plus - g_minus) / (2.0 * h)).view_as(w)
    assert torch.allclose(hv_ad, hv_central, atol=1e-7, rtol=1e-7)


def test_directional_second_derivative_taylor():
    """Valida Prop. 10.2: D_v^2 L = v^T H v pela expansão de Taylor de 2ª ordem."""
    torch.manual_seed(1)
    A = torch.randn(6, 6, dtype=torch.float64)
    H_true = 0.5 * (A + A.T)
    b = torch.randn(6, dtype=torch.float64)
    theta = torch.randn(6, dtype=torch.float64, requires_grad=True)
    v = torch.randn(6, dtype=torch.float64)

    def loss_fn():
        return 0.5 * (theta @ (H_true @ theta)) + torch.dot(b, theta)

    d2_v = directional_second_derivative(loss_fn, [theta], [v])
    expected = (v @ (H_true @ v)).item()
    assert abs(d2_v - expected) < 1e-10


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


def test_lambda_max_com_deslocamento_em_matriz_indefinida():
    """Valida Prop. 10.3: deslocamento H - cI para obter o maior autovalor algébrico."""
    # Autovalores {-10, 1, 3}: sem deslocamento, |λ| dominante é -10; com c=-10, H-cI tem {0, 11, 13}.
    eigs = torch.tensor([-10.0, 1.0, 3.0], dtype=torch.float64)
    theta = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    v0 = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)

    def loss_fn():
        return 0.5 * torch.sum(eigs * (theta ** 2))

    lam_alg, _ = lambda_max(loss_fn, [theta], iters=50, v=[v0], shift=-10.0)
    assert abs(lam_alg - 3.0) < 1e-6


def test_vetor_espectral_depende_so_da_semente():
    from src.hvp import vetor_espectral

    params = [torch.zeros(4, dtype=torch.float64), torch.zeros(2, 3, dtype=torch.float64)]
    torch.manual_seed(123)
    primeiro = vetor_espectral(params, seed=7, salt=0)
    torch.manual_seed(999)
    de_novo = vetor_espectral(params, seed=7, salt=0)
    outro = vetor_espectral(params, seed=7, salt=1)
    assert all(torch.equal(a, b) for a, b in zip(primeiro, de_novo))
    assert not torch.equal(primeiro[0], outro[0])
