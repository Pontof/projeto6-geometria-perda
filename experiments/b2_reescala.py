"""H10.6: sensibilidade à reescala de uma variável de entrada.

Regressão logística binária (y em {-1, +1}) com N exemplos e D variáveis.
A primeira coluna de X é multiplicada por um fator (1, 10, 100). O problema
é o mesmo, só reparametrizado (Prop. 10.9 com A = diag(1/fator, 1, ..., 1)).

Compara iterações até a tolerância (L(θ) - L* < TOL) para:
  - gradiente descendente com passo η = 1/L_lip (L_lip = λmax(XᵀX/N)/4);
  - Newton/IRLS;
  - gradiente natural amortecido (F + λI), com busca de passo Armijo.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import expit
import time

N, D = 500, 5
RUIDO = 0.1                 # 10% dos rótulos trocados (dados não separáveis)
FATORES = [1, 10, 100]
SEMENTES = [0, 1, 2, 3, 4]
TOL = 1e-6                  # tolerância em L(θ) - L*
MAX_IT = 300_000            # teto de iterações do gradiente descendente
CHECA_A_CADA = 10           # o critério de parada do GD é checado a cada 10 passos
DAMPING = 1e-3


def dados(seed, fator):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, D))
    theta_verd = rng.standard_normal(D)
    y = np.where(X @ theta_verd >= 0, 1.0, -1.0)
    idx = rng.choice(N, size=round(N * RUIDO), replace=False)
    y[idx] *= -1                            # taxa efetiva de corrupção controlada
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


def newton(X, y, L_star=None, tol=TOL, max_it=200, return_status=False):
    """Newton com busca de passo. Retorna iterações e, opcionalmente, convergência.

    Sem amortecimento, o passo coincide com o gradiente natural na regressão
    logística (F = H), preservando a invariância linear da Proposição 10.9.
    """
    theta = np.zeros(X.shape[1])
    for k in range(max_it + 1):
        L = perda(theta, X, y)
        if L_star is not None and L - L_star < tol:
            result = (k, theta, True)
            return result if return_status else result[:2]
        g, H = grad(theta, X, y), hess(theta, X, y)
        if L_star is None and np.linalg.norm(g) < tol:
            result = (k, theta, True)
            return result if return_status else result[:2]
        if k == max_it:
            break
        try:
            passo = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            result = (k, theta, False)
            return result if return_status else result[:2]
        if not np.all(np.isfinite(passo)) or np.dot(g, passo) <= 0:
            result = (k, theta, False)
            return result if return_status else result[:2]
        t = 1.0
        while perda(theta - t * passo, X, y) > L - 1e-4 * t * np.dot(g, passo) and t > 1e-12:
            t /= 2
        if t <= 1e-12:
            result = (k, theta, False)
            return result if return_status else result[:2]
        theta = theta - t * passo
    result = (max_it, theta, False)
    return result if return_status else result[:2]


def newton_amortecido(X, y, L_star=None, tol=TOL, max_it=200, return_status=False):
    """Gradiente natural amortecido para logística, em que F_modelo = H.

    Resolve (F + λI) d = g e usa busca Armijo. O amortecimento identidade
    é o método especificado, embora não seja exatamente invariante à escala.
    """
    theta = np.zeros(X.shape[1])
    for k in range(max_it + 1):
        L = perda(theta, X, y)
        if L_star is not None and L - L_star < tol:
            result = (k, theta, True)
            return result if return_status else result[:2]
        g, F = grad(theta, X, y), hess(theta, X, y)
        if k == max_it:
            break
        try:
            direction = np.linalg.solve(F + DAMPING * np.eye(X.shape[1]), g)
        except np.linalg.LinAlgError:
            result = (k, theta, False)
            return result if return_status else result[:2]
        if not np.all(np.isfinite(direction)) or np.dot(g, direction) <= 0:
            result = (k, theta, False)
            return result if return_status else result[:2]
        rate = 1.0
        while (perda(theta - rate * direction, X, y) >
               L - 1e-4 * rate * np.dot(g, direction) and rate > 1e-12):
            rate /= 2
        if rate <= 1e-12:
            result = (k, theta, False)
            return result if return_status else result[:2]
        theta -= rate * direction
    result = (max_it, theta, False)
    return result if return_status else result[:2]


def gd(X, y, L_star, tol=TOL, max_it=MAX_IT):
    """Gradiente descendente com passo fixo η = 1/L_lip. Retorna (iterações, convergiu)."""
    lip = 0.25 * np.linalg.eigvalsh(X.T @ X / len(y)).max()
    eta = 1.0 / lip
    theta = np.zeros(X.shape[1])
    for k in range(0, max_it + 1):
        if k % CHECA_A_CADA == 0 and perda(theta, X, y) - L_star < tol:
            return k, True
        if k == max_it:
            break
        theta = theta - eta * grad(theta, X, y)
    return max_it, False


def run(seed, fator):
    X, y = dados(seed, fator)
    _, th_star, ok_ref = newton(
        X, y, L_star=None, tol=1e-10, max_it=200, return_status=True
    )
    if not ok_ref:
        raise RuntimeError(f"Newton não convergiu para a referência (seed={seed}, fator={fator}).")
    L_star = perda(th_star, X, y)
    ev = np.linalg.eigvalsh(X.T @ X / N)
    kappa = ev.max() / ev.min()
    start = time.perf_counter()
    it_gd, conv = gd(X, y, L_star)
    gd_seconds = time.perf_counter() - start
    start = time.perf_counter()
    it_nw, _, conv_nw = newton(X, y, L_star=L_star, return_status=True)
    newton_seconds = time.perf_counter() - start
    start = time.perf_counter()
    it_ng, _, conv_ng = newton_amortecido(
        X, y, L_star=L_star, return_status=True
    )
    ng_seconds = time.perf_counter() - start
    return (kappa, it_gd, conv, it_nw, conv_nw, it_ng, conv_ng,
            gd_seconds, newton_seconds, ng_seconds)


if __name__ == "__main__":
    from pathlib import Path
    from experiments.checkpoint import atomic_pickle, atomic_savez, load_pickle
    Path("figures").mkdir(exist_ok=True)
    Path("experiments/results").mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path("experiments/results/checkpoints/b2_reescala")

    def executar(seed, fator):
        caminho = checkpoint_dir / f"fator{fator}_seed{seed}.pkl"
        salvo = load_pickle(caminho)
        if salvo and salvo.get("complete"):
            return tuple(salvo["result"])
        resultado = run(seed, fator)
        atomic_pickle(caminho, {"complete": True, "result": resultado})
        return resultado

    res = {f: [executar(s, f) for s in SEMENTES] for f in FATORES}
    atomic_savez(
        "experiments/results/b2_reescala.npz",
        factors=np.array(FATORES), seeds=np.array(SEMENTES),
        damping=np.array(DAMPING), tolerance=np.array(TOL),
        result_columns=np.array([
            "condition_number", "gd_iterations", "gd_converged",
            "newton_iterations", "newton_converged",
            "damped_ng_iterations", "damped_ng_converged",
            "gd_seconds", "newton_seconds", "damped_ng_seconds",
        ]),
        results=np.array([[run_result for run_result in res[f]] for f in FATORES]),
    )

    print(f"{'fator':>6} {'κ(XᵀX/N)':>11} {'GD (iter)':>22} {'Newton':>14} {'NG amort.':>14}")
    for f in FATORES:
        k = np.array([r[0] for r in res[f]])
        g = np.array([r[1] for r in res[f]])
        c = sum(r[2] for r in res[f])
        n = np.array([r[3] for r in res[f]])
        ng = np.array([r[5] for r in res[f]])
        print(f"{f:>6} {k.mean():>11.1f} {g.mean():>12.0f} [{g.min()}-{g.max()}] "
              f"{c}/{len(SEMENTES)} {n.mean():>10.1f} [{n.min()}-{n.max()}] "
              f"{ng.mean():>10.1f} [{ng.min()}-{ng.max()}]")
        print(f"       convergência Newton={sum(r[4] for r in res[f])}/{len(SEMENTES)}; "
              f"convergência NG={sum(r[6] for r in res[f])}/{len(SEMENTES)}; "
              f"tempo/iteração GD={np.mean([r[7]/max(r[1], 1) for r in res[f]])*1e3:.3f} ms; "
              f"Newton={np.mean([r[8]/max(r[3], 1) for r in res[f]])*1e3:.3f} ms; "
              f"NG={np.mean([r[9]/max(r[5], 1) for r in res[f]])*1e3:.3f} ms")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for rot, idx, cor in [("gradiente descendente", 1, "tab:blue"),
                          ("Newton/IRLS", 3, "tab:orange"),
                          ("gradiente natural amortecido", 5, "tab:green")]:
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
    try:
        plt.savefig("figures/b2_h106_reescala.png", dpi=150)
    except Exception as exc:
        print(f"figura não gravada ({exc}); os números estão em experiments/results/b2_reescala.npz",
              flush=True)
