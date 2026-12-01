import time
import warnings
import argparse
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, NullFormatter
from src.hvp import lambda_max, vetor_espectral
from src.fisher import lambda_max_fisher
from experiments.checkpoint import (
    AgregadoProtegido,
    atomic_pickle,
    load_complete_trajectories,
    load_pickle,
    trajectory_path,
    write_eta_seed_grid,
)
from experiments.data_6b import load_data_6b

RUIDO = 0.2
EPOCAS = 1500
MEDIR_A_CADA = 1  # uma estimativa de λmax(H) e λmax(F) por época, conforme o plano
POWER_ITERS = 2
POWER_ITERS_INICIAL = 20
SEMENTES = [0, 1, 2, 3, 4]
ETAS = [0.5, 1.0, 2.0, 4.0]  # quatro níveis logarítmicos
EPS = list(range(MEDIR_A_CADA, EPOCAS + 1, MEDIR_A_CADA))
todos = {}

def _clonar_vetor(vetor):
    if vetor is None:
        return None
    return [tensor.detach().cpu().clone() for tensor in vetor]


def salvar_dif_vs_perda(todos, etas, caminho):
    """Diferença relativa contra a perda. Só as décadas do eixo x são rotuladas:
    em faixas estreitas o formatador logarítmico também rotula 2×, 3× e 6×, e
    esses textos se sobrepõem no painel de η = 4."""
    fig, axs = plt.subplots(1, len(etas), figsize=(14, 3.8), sharey=True, squeeze=False)
    for ax, eta in zip(axs[0], etas):
        for H, F, P, *_ in todos[eta]:
            rel = np.abs(H - F) / np.maximum(np.abs(H), np.finfo(float).eps)
            valid = np.isfinite(P) & (P > 0) & np.isfinite(rel) & (rel > 0)
            ax.loglog(P[valid], rel[valid], alpha=0.4)
        ax.invert_xaxis()
        ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"η = {eta}")
        ax.set_xlabel("perda de treino (diminui →)")
    axs[0, 0].set_ylabel("|λH − λF| / |λH|")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def _resultado(lH, lF, perda, divergiu, t_step, t_spectrum):
    pad = len(EPS) - len(lH)
    lH = lH + [np.nan] * pad
    lF = lF + [np.nan] * pad
    perda = perda + [np.nan] * pad
    t_spectrum = t_spectrum + [np.nan] * (len(EPS) - len(t_spectrum))
    return (np.array(lH), np.array(lF), np.array(perda), divergiu,
            float(np.mean(t_step)), float(np.nanmean(t_spectrum)))


def run(eta, seed, dataset="synthetic", checkpoint_path=None):
    salvo = load_pickle(checkpoint_path) if checkpoint_path else None
    if salvo and salvo.get("complete"):
        print(f"checkpoint completo: η={eta}, semente={seed}", flush=True)
        return tuple(salvo["result"])

    X, y = load_data_6b(dataset, seed, RUIDO)
    torch.manual_seed(seed)
    num_classes = 3 if dataset == "synthetic" else 10
    model = nn.Sequential(nn.Linear(X.shape[1], 32), nn.Tanh(),
                          nn.Linear(32, num_classes)).double()
    if salvo:
        model.load_state_dict(salvo["model"])
        lH, lF, perda = list(salvo["hessian"]), list(salvo["fisher"]), list(salvo["loss"])
        vH, vF = salvo["vH"], salvo["vF"]
        vH0, vF0 = salvo.get("vH0"), salvo.get("vF0")
        divergiu = salvo["diverged"]
        t_step, t_spectrum = list(salvo["step_times"]), list(salvo["spectrum_times"])
        inicio = salvo["epoch_done"]
        print(f"retomando η={eta}, semente={seed} da época {inicio}", flush=True)
    else:
        lH, lF, perda, vH, vF = [], [], [], None, None
        vH0, vF0 = None, None
        t_step, t_spectrum = [], []
        divergiu = False
        inicio = 0
    params = list(model.parameters())
    loss_fn = lambda: nn.functional.cross_entropy(model(X), y)

    def persistir(epoca_feita, completo, resultado=None):
        if checkpoint_path is None:
            return
        atomic_pickle(checkpoint_path, {
            "eta": float(eta), "seed": int(seed), "dataset": dataset,
            "epoch_done": int(epoca_feita), "epochs_planned": int(EPOCAS),
            "complete": completo, "diverged": bool(divergiu),
            "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "vH": _clonar_vetor(vH), "vF": _clonar_vetor(vF),
            "vH0": _clonar_vetor(vH0), "vF0": _clonar_vetor(vF0),
            "hessian": [float(x) for x in lH],
            "fisher": [float(x) for x in lF],
            "loss": [float(x) for x in perda],
            "step_times": [float(x) for x in t_step],
            "spectrum_times": [float(x) for x in t_spectrum],
            "result": resultado,
        })

    for ep in range(inicio, EPOCAS):
        if divergiu:
            break
        start = time.perf_counter()
        g = torch.autograd.grad(loss_fn(), params)
        with torch.no_grad():
            for p, gi in zip(params, g):
                p -= eta * gi
        t_step.append(time.perf_counter() - start)
        if (ep + 1) % MEDIR_A_CADA == 0:
            start = time.perf_counter()
            current_loss = loss_fn().item()
            if not np.isfinite(current_loss) or current_loss > 1e6:
                divergiu = True
                persistir(ep + 1, False)
                break
            if vH is None:
                vH0 = vetor_espectral(params, seed, salt=0)
                vH = vH0
            if vF is None:
                vF0 = vetor_espectral(params, seed, salt=1)
                vF = vF0
            h_iters = POWER_ITERS_INICIAL if vH is vH0 else POWER_ITERS
            f_iters = POWER_ITERS_INICIAL if vF is vF0 else POWER_ITERS
            h, vH = lambda_max(loss_fn, params, iters=h_iters, v=vH)
            f, vF = lambda_max_fisher(model, X, iters=f_iters, v=vF)
            lH.append(h); lF.append(f); perda.append(current_loss)
            t_spectrum.append(time.perf_counter() - start)
            persistir(ep + 1, False)
    resultado = _resultado(lH, lF, perda, divergiu, t_step, t_spectrum)
    persistir(EPOCAS if not divergiu else len(lH), True, resultado)
    return resultado


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experimento H10.5 do Projeto 6B")
    parser.add_argument("--dataset", choices=("synthetic", "mnist"), default="synthetic")
    parser.add_argument("--epochs", type=int, default=EPOCAS)
    parser.add_argument("--measure-every", type=int, default=MEDIR_A_CADA)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEMENTES)
    parser.add_argument("--etas", type=float, nargs="+", default=ETAS)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--spectral-iters", type=int, default=POWER_ITERS,
                        help="iterações quentes por época (20 na inicialização de H e F)")
    args = parser.parse_args()
    if args.epochs <= 0 or args.measure_every <= 0 or args.threads <= 0 or args.spectral_iters <= 0:
        parser.error("--epochs, --measure-every, --threads e --spectral-iters devem ser positivos")
    EPOCAS, MEDIR_A_CADA = args.epochs, args.measure_every
    POWER_ITERS = args.spectral_iters
    SEMENTES, ETAS = args.seeds, args.etas
    torch.set_num_threads(args.threads)
    EPS = list(range(MEDIR_A_CADA, EPOCAS + 1, MEDIR_A_CADA))
    Path("figures").mkdir(exist_ok=True)
    Path("experiments/results").mkdir(parents=True, exist_ok=True)
    suffix = ("" if args.dataset == "synthetic" and args.epochs == 1500
              else f"_{args.dataset}_{args.epochs}ep")
    npz_path = f"experiments/results/b2_fisher{suffix}.npz"

    def gravar_agregado():
        cells = {}
        for salvo in load_complete_trajectories("b2_fisher", args.dataset, args.epochs):
            resultado = salvo["result"]
            if len(resultado[0]) != len(EPS):
                print(
                    f"checkpoint η={salvo['eta']} semente={salvo['seed']} tem "
                    f"{len(resultado[0])} medidas e esta execução espera {len(EPS)}; "
                    "fica fora deste agregado",
                    flush=True,
                )
                continue
            cells[(float(salvo["eta"]), int(salvo["seed"]))] = {
                "hessian": np.asarray(resultado[0], dtype=float),
                "fisher": np.asarray(resultado[1], dtype=float),
                "loss": np.asarray(resultado[2], dtype=float),
                "diverged": bool(resultado[3]),
                "mean_step_seconds": float(resultado[4]),
                "mean_spectrum_seconds": float(resultado[5]),
            }
        try:
            write_eta_seed_grid(
                npz_path, ETAS, SEMENTES, cells,
                vector_fields=("hessian", "fisher", "loss"),
                scalar_fields=("diverged", "mean_step_seconds", "mean_spectrum_seconds"),
                epochs=np.array(EPS),
                metadata={
                    "dataset": args.dataset,
                    "epochs_per_run": args.epochs,
                    "spectral_iters": np.array([POWER_ITERS_INICIAL, POWER_ITERS]),
                },
            )
        except AgregadoProtegido as exc:
            print(f"agregado não substituído ({exc})", flush=True)

    fig, axes = plt.subplots(2, len(ETAS), figsize=(14, 7), sharex=True, squeeze=False)
    for j, eta in enumerate(ETAS):
        res = []
        for idx, seed in enumerate(SEMENTES, start=1):
            caminho = trajectory_path("b2_fisher", args.dataset, args.epochs, eta, seed)
            res.append(run(eta, seed, args.dataset, caminho))
            gravar_agregado()
            print(f"concluído H10.5: dataset={args.dataset}, η={eta}, "
                  f"semente={seed} ({idx}/{len(SEMENTES)}), "
                  f"épocas={args.epochs}; checkpoint={caminho}", flush=True)
        todos[eta] = res
        H = np.array([r[0] for r in res]); F = np.array([r[1] for r in res])
        rel = np.abs(H - F) / np.maximum(np.abs(H), np.finfo(float).eps)

        ax = axes[0, j]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            h_mean, f_mean = np.nanmean(H, axis=0), np.nanmean(F, axis=0)
            rel_mean = np.nanmean(rel, axis=0)
            rel_min, rel_max = np.nanmin(rel, axis=0), np.nanmax(rel, axis=0)
        ax.plot(EPS, h_mean, label="λmax(H)")
        ax.plot(EPS, f_mean, "--", label="λmax(F)")
        ax.set_title(f"η = {eta}")

        ax2 = axes[1, j]
        ax2.plot(EPS, rel_mean, color="tab:purple")
        ax2.fill_between(EPS, rel_min, rel_max, alpha=0.25, color="tab:purple")
        ax2.set_yscale("log"); ax2.set_xlabel("época")

        print(f"η={eta}: dif. relativa média no início={np.nanmean(rel[:, :5]):.3f}, "
              f"no fim={np.nanmean(rel[:, -5:]):.4f}; "
              f"divergências={sum(r[3] for r in res)}/{len(res)}; "
              f"GD={np.mean([r[4] for r in res])*1e3:.2f} ms/it; "
              f"espectro={np.nanmean([r[5] for r in res]):.2f} s/medida")

    gravar_agregado()
    try:
        axes[0, 0].set_ylabel("autovalor dominante"); axes[0, 0].legend()
        axes[1, 0].set_ylabel("|λH − λF| / |λH|")
        plt.tight_layout()
        plt.savefig(f"figures/b2_h105_hessiana_fisher{suffix}.png", dpi=150)

        salvar_dif_vs_perda(todos, ETAS, f"figures/b2_h105_dif_vs_perda{suffix}.png")
    except Exception as exc:
        print(f"figura não gravada ({exc}); os números estão em {npz_path}", flush=True)
