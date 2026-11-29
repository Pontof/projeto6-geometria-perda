import warnings
import numpy as np
import torch, torch.nn as nn
import matplotlib.pyplot as plt
from src.hvp import lambda_max

# ---- Configuração do experimento ----
N, D, C = 500, 20, 3          # exemplos, entradas, classes
RUIDO = 0.2                   # fração de rótulos trocados ao acaso
EPOCAS = 1500
SEMENTES = [0, 1, 2, 3, 4]
ETAS = [1.0, 2.0, 3.0, 5.0]   # 2/η = 2, 1, 0.67, 0.4

# mede a cada 2 épocas no início (onde fica o pico) e a cada 10 depois
EP_MEDIDAS = [e for e in range(EPOCAS) if (e < 200 and e % 2 == 0) or e % 10 == 0]


def run(eta, seed):
    torch.manual_seed(seed)
    X = torch.randn(N, D, dtype=torch.float64)
    y = (X @ torch.randn(D, C, dtype=torch.float64)).argmax(dim=1)
    flip = torch.rand(N) < RUIDO
    y[flip] = torch.randint(0, C, (int(flip.sum()),))

    model = nn.Sequential(nn.Linear(D, 32), nn.Tanh(), nn.Linear(32, C)).double()
    params = list(model.parameters())
    loss_fn = lambda: nn.functional.cross_entropy(model(X), y)

    medidas = set(EP_MEDIDAS)
    lams, losses, v, divergiu = [], [], None, False
    for ep in range(EPOCAS):
        g = torch.autograd.grad(loss_fn(), params)
        with torch.no_grad():
            for p, gi in zip(params, g):
                p -= eta * gi            # gradiente descendente, lote completo
        if ep in medidas:
            L = loss_fn().item()
            if not np.isfinite(L) or L > 1e6:
                divergiu = True
                break
            lam, v = lambda_max(loss_fn, params, iters=20, v=v)
            lams.append(lam)
            losses.append(L)

    pad = len(EP_MEDIDAS) - len(lams)    # completa com nan se divergiu
    lams += [np.nan] * pad
    losses += [np.nan] * pad
    return np.array(lams), np.array(losses), divergiu


if __name__ == "__main__":
    fig, axes = plt.subplots(2, len(ETAS), figsize=(16, 7), sharex=True)
    for j, eta in enumerate(ETAS):
        resultados = [run(eta, s) for s in SEMENTES]
        L = np.array([r[0] for r in resultados])   # λmax: sementes x medidas
        P = np.array([r[1] for r in resultados])   # perda
        n_div = sum(r[2] for r in resultados)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            L_med, L_min, L_max = np.nanmean(L, 0), np.nanmin(L, 0), np.nanmax(L, 0)
            P_med = np.nanmean(P, 0)
            pico = np.nanmean(np.nanmax(L, axis=1))

        ax = axes[0, j]
        ax.plot(EP_MEDIDAS, L_med, label="λmax(H) média")
        ax.fill_between(EP_MEDIDAS, L_min, L_max, alpha=0.25)
        ax.axhline(2 / eta, color="r", ls="--", label="2/η")
        ax.set_title(f"η = {eta}  (divergiu em {n_div}/{len(SEMENTES)})")
        ax.set_xscale("symlog", linthresh=50)

        ax2 = axes[1, j]
        ax2.plot(EP_MEDIDAS, P_med, color="tab:green")
        ax2.set_yscale("log")
        ax2.set_xlabel("época")

        print(f"η={eta}: λmax pico médio={pico:.3f}, 2/η={2/eta:.3f}, "
              f"perda final média={np.nanmean(P[:, -1]):.4f}, divergências={n_div}")

    axes[0, 0].set_ylabel("λmax(H)"); axes[0, 0].legend()
    axes[1, 0].set_ylabel("perda de treino")
    plt.tight_layout()
    plt.savefig("figures/b2_h104_lambda_max.png", dpi=150)