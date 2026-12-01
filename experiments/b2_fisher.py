import time
import warnings
import argparse
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
import matplotlib.pyplot as plt
from src.hvp import lambda_max
from src.fisher import lambda_max_fisher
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

def run(eta, seed, dataset="synthetic"):
    X, y = load_data_6b(dataset, seed, RUIDO)
    torch.manual_seed(seed)
    num_classes = 3 if dataset == "synthetic" else 10
    model = nn.Sequential(nn.Linear(X.shape[1], 32), nn.Tanh(),
                          nn.Linear(32, num_classes)).double()
    params = list(model.parameters())
    loss_fn = lambda: nn.functional.cross_entropy(model(X), y)

    lH, lF, perda, vH, vF = [], [], [], None, None
    t_step, t_spectrum = [], []
    divergiu = False
    for ep in range(EPOCAS):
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
                break
            h_iters = POWER_ITERS_INICIAL if vH is None else POWER_ITERS
            f_iters = POWER_ITERS_INICIAL if vF is None else POWER_ITERS
            h, vH = lambda_max(loss_fn, params, iters=h_iters, v=vH)
            f, vF = lambda_max_fisher(model, X, iters=f_iters, v=vF)
            lH.append(h); lF.append(f); perda.append(current_loss)
            t_spectrum.append(time.perf_counter() - start)
    pad = len(EPS) - len(lH)
    lH += [np.nan] * pad; lF += [np.nan] * pad; perda += [np.nan] * pad
    t_spectrum += [np.nan] * (len(EPS) - len(t_spectrum))
    return (np.array(lH), np.array(lF), np.array(perda), divergiu,
            np.mean(t_step), np.nanmean(t_spectrum))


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
    fig, axes = plt.subplots(2, len(ETAS), figsize=(14, 7), sharex=True, squeeze=False)
    for j, eta in enumerate(ETAS):
        res = []
        for idx, seed in enumerate(SEMENTES, start=1):
            res.append(run(eta, seed, args.dataset))
            print(f"concluído H10.5: dataset={args.dataset}, η={eta}, "
                  f"semente={seed} ({idx}/{len(SEMENTES)}), "
                  f"épocas={args.epochs}", flush=True)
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

    axes[0, 0].set_ylabel("autovalor dominante"); axes[0, 0].legend()
    axes[1, 0].set_ylabel("|λH − λF| / |λH|")
    plt.tight_layout()
    suffix = ("" if args.dataset == "synthetic" and args.epochs == 1500
              else f"_{args.dataset}_{args.epochs}ep")
    plt.savefig(f"figures/b2_h105_hessiana_fisher{suffix}.png", dpi=150)

    fig2, axs = plt.subplots(1, len(ETAS), figsize=(14, 3.8), sharey=True, squeeze=False)
    for ax, eta in zip(axs[0], ETAS):
        for H, F, P, *_ in todos[eta]:
            rel = np.abs(H - F) / np.maximum(np.abs(H), np.finfo(float).eps)
            valid = np.isfinite(P) & (P > 0) & np.isfinite(rel)
            ax.loglog(P[valid], rel[valid], alpha=0.4)
        ax.invert_xaxis()
        ax.set_title(f"η = {eta}")
        ax.set_xlabel("perda de treino (diminui →)")
    axs[0].set_ylabel("|λH − λF| / |λH|")
    plt.tight_layout()
    plt.savefig(f"figures/b2_h105_dif_vs_perda{suffix}.png", dpi=150)

    np.savez_compressed(
        f"experiments/results/b2_fisher{suffix}.npz", dataset=args.dataset,
        epochs_per_run=args.epochs,
        etas=np.array(ETAS), seeds=np.array(SEMENTES),
        epochs=np.array(EPS),
        spectral_iters=np.array([POWER_ITERS_INICIAL, POWER_ITERS]),
        hessian=np.array([[r[0] for r in todos[e]] for e in ETAS]),
        fisher=np.array([[r[1] for r in todos[e]] for e in ETAS]),
        loss=np.array([[r[2] for r in todos[e]] for e in ETAS]),
        diverged=np.array([[r[3] for r in todos[e]] for e in ETAS]),
        mean_step_seconds=np.array([[r[4] for r in todos[e]] for e in ETAS]),
        mean_spectrum_seconds=np.array([[r[5] for r in todos[e]] for e in ETAS]),
    )
