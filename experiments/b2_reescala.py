"""H10.6: sensibilidade à reescala de uma variável de entrada.

Regressão logística binária (y em {-1, +1}) com N exemplos e D variáveis.
A primeira coluna de X é multiplicada por um fator (1, 10, 100). O problema
é o mesmo, só reparametrizado (Prop. 10.9 com A = diag(1/fator, 1, ..., 1)).

Compara iterações até a tolerância (L(θ) - L* < TOL) para:
  - gradiente descendente com passo η = 1/L_lip (L_lip = λmax(XᵀX/N)/4);
  - passo de Newton amortecido, que na regressão logística coincide com o
    gradiente natural amortecido, pois F = H (Prop. 10.7).

Substituir `newton_amortecido` pela função do B1, se ele tiver a própria.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import expit

N, D = 500, 5
RUIDO = 0.1                 # 10% dos rótulos trocados (dados não separáveis)
FATORES = [1, 10, 100]
SEMENTES = [0, 1, 2, 3, 4]
TOL = 1e-6                  # tolerância em L(θ) - L*
MAX_IT = 300_000            # teto de iterações do gradiente descendente
CHECA_A_CADA = 10           # o critério de parada do GD é checado a cada 10 passos
AMORT = 1e-8                # amortecimento do passo de Newton


def dados(seed, fator):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, D))
    theta_verd = rng.standard_normal(D)
    y = np.where(X @ theta_verd >= 0, 1.0, -1.0)
    y[rng.random(N) < RUIDO] *= -1          # ruído nos rótulos
    X[:, 0] *= fator                         # reescala de UMA variável
    return X, y


def perda(theta, X, y):
    return np.mean(np.logaddexp(0.0, -y * (X @ theta)))


def grad(theta, X, y):
    m = y * (X @ theta)
    return -(X.T @ (expit(-m) * y)) / len(y)


def hess(theta, X, y):
    m = y * (X @ theta)
    w = expit(m) * expit(-m)
    return (X.T * w) @ X / len(y)


def newton_amortecido(X, y, L_star=None, tol=TOL, max_it=200):
    """Newton com amortecimento e busca de passo. Retorna (iterações, θ)."""
    theta = np.zeros(X.shape[1])
    for k in range(max_it + 1):
        L = perda(theta, X, y)
        if L_star is not None and L - L_star < tol:
            return k, theta
        g, H = grad(theta, X, y), hess(theta, X, y)
        passo = np.linalg.solve(H + AMORT * np.eye(X.shape[1]), g)
        t = 1.0
        while perda(theta - t * passo, X, y) > L and t > 1e-12:
            t /= 2
        theta = theta - t * passo
    return max_it, theta


def gd(X, y, L_star, tol=TOL, max_it=MAX_IT):
    """Gradiente descendente com passo fixo η = 1/L_lip. Retorna (iterações, convergiu)."""
    lip = 0.25 * np.linalg.eigvalsh(X.T @ X / len(y)).max()
    eta = 1.0 / lip
    theta = np.zeros(X.shape[1])
    for k in range(0, max_it + 1):
        if k % CHECA_A_CADA == 0 and perda(theta, X, y) - L_star < tol:
            return k, True
        theta = theta - eta * grad(theta, X, y)
    return max_it, False


def run(seed, fator):
    X, y = dados(seed, fator)
    _, th_star = newton_amortecido(X, y, L_star=None, max_it=60)   # solução precisa
    L_star = perda(th_star, X, y)
    ev = np.linalg.eigvalsh(X.T @ X / N)
    kappa = ev.max() / ev.min()
    it_gd, conv = gd(X, y, L_star)
    it_nw, _ = newton_amortecido(X, y, L_star=L_star)
    return kappa, it_gd, conv, it_nw


if __name__ == "__main__":
    res = {f: [run(s, f) for s in SEMENTES] for f in FATORES}

    print(f"{'fator':>6} {'κ(XᵀX/N)':>11} {'GD (iter)':>22} {'GD conv.':>9} {'Newton (iter)':>14}")
    for f in FATORES:
        k = np.array([r[0] for r in res[f]])
        g = np.array([r[1] for r in res[f]])
        c = sum(r[2] for r in res[f])
        n = np.array([r[3] for r in res[f]])
        print(f"{f:>6} {k.mean():>11.1f} {g.mean():>12.0f} [{g.min()}-{g.max()}] "
              f"{c}/{len(SEMENTES)} {n.mean():>10.1f} [{n.min()}-{n.max()}]")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for rot, idx, cor in [("gradiente descendente", 1, "tab:blue"),
                          ("Newton amortecido (≈ grad. natural)", 3, "tab:orange")]:
        med = np.array([np.mean([r[idx] for r in res[f]]) for f in FATORES])
        mn = np.array([np.min([r[idx] for r in res[f]]) for f in FATORES])
        mx = np.array([np.max([r[idx] for r in res[f]]) for f in FATORES])
        ax.plot(FATORES, med, "o-", color=cor, label=rot)
        ax.fill_between(FATORES, mn, mx, color=cor, alpha=0.2)
    base = np.mean([r[1] for r in res[FATORES[0]]])
    ax.plot(FATORES, [base * f**2 for f in FATORES], "k:", label="∝ fator² (∝ κ)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("fator de reescala de uma variável")
    ax.set_ylabel(f"iterações até L - L* < {TOL:g}")
    ax.legend(); plt.tight_layout()
    plt.savefig("figures/b2_h106_reescala.png", dpi=150)