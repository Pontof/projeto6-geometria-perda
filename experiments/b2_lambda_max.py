import warnings
import time
import argparse
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
import matplotlib.pyplot as plt
from src.hvp import lambda_max
from experiments.data_6b import load_data_6b

# ---- Configuração do experimento ----
RUIDO = 0.2                   # fração efetiva de rótulos corrompidos
EPOCAS = 1500
SEMENTES = [0, 1, 2, 3, 4]
ETAS = [0.5, 1.0, 2.0, 4.0]   # quatro níveis logarítmicos
LANCZOS_ITERS = 2             # atualização do subespaço de Ritz a cada época
LANCZOS_ITERS_INICIAL = 20    # convergência inicial do vetor de Ritz

# O plano experimental solicita uma estimativa espectral em cada época.
EP_MEDIDAS = list(range(1, EPOCAS + 1))


def run(eta, seed, dataset="synthetic"):
    X, y = load_data_6b(dataset, seed, RUIDO)
    torch.manual_seed(seed)
    num_classes = 3 if dataset == "synthetic" else 10
    model = nn.Sequential(nn.Linear(X.shape[1], 32), nn.Tanh(),
                          nn.Linear(32, num_classes)).double()
    params = list(model.parameters())
    loss_fn = lambda: nn.functional.cross_entropy(model(X), y)

    medidas = set(EP_MEDIDAS)
    lams, losses, v, divergiu = [], [], None, False
    step_times, spectrum_times = [], []
    for ep in range(EPOCAS):
        start = time.perf_counter()
        g = torch.autograd.grad(loss_fn(), params)
        with torch.no_grad():
            for p, gi in zip(params, g):
                p -= eta * gi            # gradiente descendente, lote completo
        step_times.append(time.perf_counter() - start)
        if ep + 1 in medidas:
            L = loss_fn().item()
            if not np.isfinite(L) or L > 1e6:
                divergiu = True
                break
            start = time.perf_counter()
            iters = LANCZOS_ITERS_INICIAL if v is None else LANCZOS_ITERS
            lam, v = lambda_max(loss_fn, params, iters=iters, v=v)
            spectrum_times.append(time.perf_counter() - start)
            lams.append(lam)
            losses.append(L)

    pad = len(EP_MEDIDAS) - len(lams)    # completa com nan se divergiu
    lams += [np.nan] * pad
    losses += [np.nan] * pad
    spectrum_times += [np.nan] * (len(EP_MEDIDAS) - len(spectrum_times))
    return (np.array(lams), np.array(losses), divergiu,
            np.mean(step_times), np.nanmean(spectrum_times))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experimento H10.4 do Projeto 6B")
    parser.add_argument("--dataset", choices=("synthetic", "mnist"), default="synthetic")
    parser.add_argument("--epochs", type=int, default=EPOCAS)
    parser.add_argument("--measure-epochs", type=int, nargs="+", default=None,
                        help="épocas específicas para medir λmax(H)")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEMENTES)
    parser.add_argument("--etas", type=float, nargs="+", default=ETAS)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--spectral-iters", type=int, default=LANCZOS_ITERS,
                        help="iterações de Lanczos quentes por época (20 na inicialização)")
    args = parser.parse_args()
    if args.epochs <= 0 or args.threads <= 0 or args.spectral_iters <= 0:
        parser.error("--epochs, --threads e --spectral-iters devem ser positivos")
    EPOCAS, SEMENTES, ETAS = args.epochs, args.seeds, args.etas
    LANCZOS_ITERS = args.spectral_iters
    torch.set_num_threads(args.threads)
    if args.measure_epochs is not None:
        if any(e <= 0 or e > EPOCAS for e in args.measure_epochs):
            parser.error("cada época em --measure-epochs deve estar entre 1 e --epochs")
        EP_MEDIDAS = sorted(set(args.measure_epochs))
    else:
        EP_MEDIDAS = list(range(1, EPOCAS + 1))
    Path("figures").mkdir(exist_ok=True)
    Path("experiments/results").mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, len(ETAS), figsize=(16, 7), sharex=True, squeeze=False)
    all_results = {}
    for j, eta in enumerate(ETAS):
        resultados = []
        for idx, seed in enumerate(SEMENTES, start=1):
            resultados.append(run(eta, seed, args.dataset))
            print(f"concluído H10.4: dataset={args.dataset}, η={eta}, "
                  f"semente={seed} ({idx}/{len(SEMENTES)}), "
                  f"épocas={args.epochs}", flush=True)
        all_results[eta] = resultados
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
              f"perda final média={np.nanmean(P[:, -1]):.4f}, divergências={n_div}; "
              f"GD={np.mean([r[3] for r in resultados])*1e3:.2f} ms/it; "
              f"espectro={np.nanmean([r[4] for r in resultados]):.2f} s/medida")

    axes[0, 0].set_ylabel("λmax(H)"); axes[0, 0].legend()
    axes[1, 0].set_ylabel("perda de treino")
    plt.tight_layout()
    suffix = ("" if args.dataset == "synthetic" and args.epochs == 1500
              else f"_{args.dataset}_{args.epochs}ep")
    plt.savefig(f"figures/b2_h104_lambda_max{suffix}.png", dpi=150)
    np.savez_compressed(
        f"experiments/results/b2_lambda_max{suffix}.npz", dataset=args.dataset,
        epochs_per_run=args.epochs,
        etas=np.array(ETAS), seeds=np.array(SEMENTES),
        epochs=np.array(EP_MEDIDAS),
        spectral_iters=np.array([LANCZOS_ITERS_INICIAL, LANCZOS_ITERS]),
        hessian=np.array([[r[0] for r in all_results[e]] for e in ETAS]),
        loss=np.array([[r[1] for r in all_results[e]] for e in ETAS]),
        diverged=np.array([[r[2] for r in all_results[e]] for e in ETAS]),
        mean_step_seconds=np.array([[r[3] for r in all_results[e]] for e in ETAS]),
        mean_spectrum_seconds=np.array([[r[4] for r in all_results[e]] for e in ETAS]),
    )
