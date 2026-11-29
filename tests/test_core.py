import torch


def logistic_loss_and_closed_form(x: torch.Tensor, y: float, theta: torch.Tensor):
    """Calcula perda, margem, gradiente, Hessiana e traco pela Proposicao 10.5."""
    m = y * torch.dot(x, theta)
    loss = torch.log1p(torch.exp(-m))
    sig_m = torch.sigmoid(m)
    sig_neg_m = torch.sigmoid(-m)
    grad = -sig_neg_m * y * x
    hess = sig_m * sig_neg_m * torch.outer(x, x)
    trace = sig_m * sig_neg_m * torch.dot(x, x)
    return loss, m, grad, hess, trace


def autograd_logistic_loss(x: torch.Tensor, y: float, theta: torch.Tensor):
    """Calcula perda, gradiente, Hessiana e traco via autograd."""
    theta_req = theta.detach().clone().requires_grad_(True)
    m = y * torch.dot(x, theta_req)
    loss = torch.log1p(torch.exp(-m))
    grad = torch.autograd.grad(loss, theta_req, create_graph=True)[0]
    hess_rows = []
    for i in range(grad.numel()):
        row = torch.autograd.grad(grad[i], theta_req, retain_graph=True)[0]
        hess_rows.append(row)
    hess = torch.stack(hess_rows)
    trace = torch.trace(hess)
    return loss.detach(), grad.detach(), hess.detach(), trace.detach()


def softmax_loss_and_closed_form(logits: torch.Tensor, target_idx: int):
    """Calcula perda de entropia cruzada, gradiente e Hessiana nos logits (Prop. 10.6)."""
    probs = torch.softmax(logits, dim=0)
    loss = -torch.log(probs[target_idx])
    one_hot = torch.zeros_like(probs)
    one_hot[target_idx] = 1.0
    grad = probs - one_hot
    hess = torch.diag(probs) - torch.outer(probs, probs)
    trace = 1.0 - torch.dot(probs, probs)
    return loss, grad, hess, trace


def autograd_softmax_loss(logits: torch.Tensor, target_idx: int):
    """Calcula perda, gradiente, Hessiana e traco da softmax via autograd."""
    z = logits.detach().clone().requires_grad_(True)
    probs = torch.softmax(z, dim=0)
    loss = -torch.log(probs[target_idx])
    grad = torch.autograd.grad(loss, z, create_graph=True)[0]
    hess_rows = []
    for i in range(grad.numel()):
        row = torch.autograd.grad(grad[i], z, retain_graph=True)[0]
        hess_rows.append(row)
    hess = torch.stack(hess_rows)
    trace = torch.trace(hess)
    return loss.detach(), grad.detach(), hess.detach(), trace.detach()


def test_logistic_standard_and_negative_label():
    """Confere gradiente, Hessiana e traco para y = +1 e y = -1."""
    x = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    theta = torch.tensor([0.3, -0.4, 0.2], dtype=torch.float64)

    for y in (1.0, -1.0):
        _, _, grad_cf, hess_cf, trace_cf = logistic_loss_and_closed_form(x, y, theta)
        _, grad_ag, hess_ag, trace_ag = autograd_logistic_loss(x, y, theta)

        assert torch.allclose(grad_cf, grad_ag, atol=1e-10, rtol=1e-10)
        assert torch.allclose(hess_cf, hess_ag, atol=1e-10, rtol=1e-10)
        assert torch.allclose(trace_cf, trace_ag, atol=1e-10, rtol=1e-10)


def test_logistic_extreme_margins():
    """Testa estabilidade numerica em margens extremas m = +20 e m = -20."""
    x = torch.tensor([2.0, -1.0], dtype=torch.float64)
    y = 1.0

    for target_m in (20.0, -20.0):
        scale = target_m / torch.dot(x, torch.ones_like(x))
        theta = torch.ones_like(x) * scale

        loss_cf, m, grad_cf, hess_cf, trace_cf = logistic_loss_and_closed_form(x, y, theta)
        loss_ag, grad_ag, hess_ag, trace_ag = autograd_logistic_loss(x, y, theta)

        assert torch.allclose(m, torch.tensor(target_m, dtype=torch.float64), atol=1e-10)
        assert torch.isfinite(loss_cf) and torch.isfinite(loss_ag)
        assert torch.allclose(loss_cf, loss_ag, atol=1e-10, rtol=1e-10)
        assert torch.allclose(grad_cf, grad_ag, atol=1e-10, rtol=1e-10)
        assert torch.allclose(hess_cf, hess_ag, atol=1e-10, rtol=1e-10)
        assert torch.allclose(trace_cf, trace_ag, atol=1e-10, rtol=1e-10)


def test_softmax_closed_form_and_nullspace():
    """Confere Hessiana da softmax, traco (1 - ||p||^2) e vetor de uns no nucleo."""
    logits = torch.tensor([1.5, -0.7, 0.4, -1.2], dtype=torch.float64)
    target_idx = 2

    _, grad_cf, hess_cf, trace_cf = softmax_loss_and_closed_form(logits, target_idx)
    _, grad_ag, hess_ag, trace_ag = autograd_softmax_loss(logits, target_idx)
    probs = torch.softmax(logits, dim=0)
    expected_trace = 1.0 - torch.dot(probs, probs)
    ones = torch.ones_like(logits)

    assert torch.allclose(grad_cf, grad_ag, atol=1e-10, rtol=1e-10)
    assert torch.allclose(hess_cf, hess_ag, atol=1e-10, rtol=1e-10)
    assert torch.allclose(trace_cf, trace_ag, atol=1e-10, rtol=1e-10)
    assert torch.allclose(trace_cf, expected_trace, atol=1e-10, rtol=1e-10)
    assert torch.allclose(hess_ag @ ones, torch.zeros_like(logits), atol=1e-10)
