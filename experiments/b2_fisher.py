import warnings
import numpy as np
import torch, torch.nn as nn
import matplotlib.pyplot as plt
from src.hvp import lambda_max
from src.fisher import lambda_max_fisher

N, D, C = 500, 20, 3
RUIDO = 0.2
EPOCAS = 1500
MEDIR_A_CADA = 10
SEMENTES = [0, 1, 2, 3, 4]
ETAS = [1.0, 2.0, 3.0]
EPS = list(range(0, EPOCAS, MEDIR_A_CADA))
todos = {}

def run(eta, seed):
    torch.manual_seed(seed)
    X = torch.randn(N, D, dtype=torch.float64)
    y = (X @ torch.randn(D, C, dtype=torch.float64)).argmax(dim=1)
    flip = torch.rand(N) < RUIDO
    y[flip] = torch.randint(0, C, (int(flip.sum()),))

    model = nn.Sequential(nn.Linear(D, 32), nn.Tanh(), nn.Linear(32, C)).double()
    params = list(model.parameters())
    loss_fn = lambda: nn.functional.cross_entropy(model(X), y)

    lH, lF, perda, vH, vF = [], [], [], None, None
    for ep in range(EPOCAS):
        g = torch.autograd.grad(loss_fn(), params)
        with torch.no_grad():
            for p, gi in zip(params, g):
                p -= eta * gi
        if ep % MEDIR_A_CADA == 0:
            h, vH = lambda_max(loss_fn, params, iters=20, v=vH)
            f, vF = lambda_max_fisher(model, X, iters=20, v=vF)
            lH.append(h); lF.append(f); perda.append(loss_fn().item())
    return np.array(lH), np.array(lF), np.array(perda)


if __name__ == "__main__":
    fig, axes = plt.subplots(2, len(ETAS), figsize=(14, 7), sharex=True)
    for j, eta in enumerate(ETAS):
        res = [run(eta, s) for s in SEMENTES]
        todos[eta] = res
        H = np.array([r[0] for r in res]); F = np.array([r[1] for r in res])
        rel = np.abs(H - F) / np.abs(H)

        ax = axes[0, j]
        ax.plot(EPS, H.mean(0), label="λmax(H)")
        ax.plot(EPS, F.mean(0), "--", label="λmax(F)")
        ax.set_title(f"η = {eta}")

        ax2 = axes[1, j]
        ax2.plot(EPS, rel.mean(0), color="tab:purple")
        ax2.fill_between(EPS, rel.min(0), rel.max(0), alpha=0.25, color="tab:purple")
        ax2.set_yscale("log"); ax2.set_xlabel("época")

        print(f"η={eta}: dif. relativa média no início={rel[:, :5].mean():.3f}, "
              f"no fim={rel[:, -5:].mean():.4f}")

    axes[0, 0].set_ylabel("autovalor dominante"); axes[0, 0].legend()
    axes[1, 0].set_ylabel("|λH − λF| / λH")
    plt.tight_layout()
    plt.savefig("figures/b2_h105_hessiana_fisher.png", dpi=150)

    fig2, axs = plt.subplots(1, len(ETAS), figsize=(14, 3.8), sharey=True)
for ax, eta in zip(axs, ETAS):
    for H, F, P in todos[eta]:
        ax.loglog(P, np.abs(H - F) / np.abs(H), alpha=0.4)
    ax.invert_xaxis()
    ax.set_title(f"η = {eta}")
    ax.set_xlabel("perda de treino (diminui →)")
axs[0].set_ylabel("|λH − λF| / λH")
plt.tight_layout()
plt.savefig("figures/b2_h105_dif_vs_perda.png", dpi=150)