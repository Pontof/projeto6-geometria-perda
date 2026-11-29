import torch

# 1 exemplo inventado (3 features), rótulo y em {-1, +1} e pesos theta
x = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
y = torch.tensor(1.0, dtype=torch.float64)
theta = torch.tensor([0.3, -0.4, 0.2], dtype=torch.float64, requires_grad=True)

# --- 1) Via PyTorch (autograd) ---
m_auto = y * (x @ theta)
loss_auto = torch.log1p(torch.exp(-m_auto))

grad_auto = torch.autograd.grad(loss_auto, theta, create_graph=True)[0]
hess_auto = torch.stack([
    torch.autograd.grad(grad_auto[i], theta, retain_graph=True)[0]
    for i in range(theta.numel())
])
trace_auto = torch.trace(hess_auto)

# --- 2) Via fórmula da Proposição 10.5 ---
with torch.no_grad():
    m = (y * (x @ theta)).item()
    sig_m = 1.0 / (1.0 + torch.exp(torch.tensor(-m)).item())
    sig_neg_m = 1.0 / (1.0 + torch.exp(torch.tensor(m)).item())

    grad_formula = -sig_neg_m * y.item() * x
    hess_formula = (sig_m * sig_neg_m) * torch.outer(x, x)
    trace_formula = (sig_m * sig_neg_m) * (x @ x).item()

# --- 3) Comparação ---
print("Erro máx gradiente:", (grad_auto - grad_formula).abs().max().item())
print("Erro máx Hessiana: ", (hess_auto - hess_formula).abs().max().item())
print("Erro traço:        ", abs(trace_auto.item() - trace_formula))