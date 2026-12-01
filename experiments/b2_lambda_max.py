import warnings
import time
import argparse
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
import matplotlib.pyplot as plt
from src.hvp import lambda_max, vetor_espectral
from experiments.checkpoint import (
    AgregadoProtegido,
    atomic_pickle,
    load_complete_trajectories,
    load_pickle,
    trajectory_path,
    write_eta_seed_grid,
)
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


def medidas_h104_sinteticas(epocas: int = EPOCAS) -> list[int]:
    """Grade das 250 medições gravadas em ``b2_lambda_max.npz``.

    Até a época 199, épocas ímpares e múltiplos de 10; da 200 em diante, de
    dez em dez. Sem ``--measure-schedule h104-sintetico`` o script mede toda
    época e não reproduz esse arquivo.
    """
    if epocas <= 0:
        raise ValueError("epocas deve ser positivo.")
    early = [epoca for epoca in range(1, min(epocas, 199) + 1) if epoca % 2 == 1 or epoca % 10 == 0]
    late = list(range(200, epocas + 1, 10))
    return early + late


def _resultado(lams, losses, divergiu, step_times, spectrum_times):
    faltam = len(EP_MEDIDAS) - len(lams)
    lams = lams + [np.nan] * faltam
    losses = losses + [np.nan] * faltam
    spectrum_times = spectrum_times + [np.nan] * (len(EP_MEDIDAS) - len(spectrum_times))
    return (np.array(lams), np.array(losses), divergiu,
            float(np.mean(step_times)), float(np.nanmean(spectrum_times)))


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
        lams, losses = list(salvo["hessian"]), list(salvo["loss"])
        v = salvo["v"]
        v0 = salvo.get("v0")
        divergiu = salvo["diverged"]
        step_times = list(salvo["step_times"])
        spectrum_times = list(salvo["spectrum_times"])
        inicio = salvo["epoch_done"]
        print(f"retomando η={eta}, semente={seed} da época {inicio}", flush=True)
    else:
        lams, losses, v, v0, divergiu = [], [], None, None, False
        step_times, spectrum_times = [], []
        inicio = 0
    params = list(model.parameters())
    loss_fn = lambda: nn.functional.cross_entropy(model(X), y)
    medidas = set(EP_MEDIDAS)

    def persistir(epoca_feita, completo, resultado=None):
        if checkpoint_path is None:
            return
        atomic_pickle(checkpoint_path, {
            "eta": float(eta), "seed": int(seed), "dataset": dataset,
            "epoch_done": int(epoca_feita), "epochs_planned": int(EPOCAS),
            "complete": completo, "diverged": bool(divergiu),
            "model": {k: valor.detach().cpu().clone() for k, valor in model.state_dict().items()},
            "v": None if v is None else [tensor.detach().cpu().clone() for tensor in v],
            "v0": None if v0 is None else [tensor.detach().cpu().clone() for tensor in v0],
            "hessian": [float(x) for x in lams],
            "loss": [float(x) for x in losses],
            "step_times": [float(x) for x in step_times],
            "spectrum_times": [float(x) for x in spectrum_times],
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
        step_times.append(time.perf_counter() - start)
        if ep + 1 in medidas:
            L = loss_fn().item()
            if not np.isfinite(L) or L > 1e6:
                divergiu = True
                persistir(ep + 1, False)
                break
            start = time.perf_counter()
            if v is None:
                v0 = vetor_espectral(params, seed, salt=0)
                v = v0
            iters = LANCZOS_ITERS_INICIAL if v is v0 else LANCZOS_ITERS
            lam, v = lambda_max(loss_fn, params, iters=iters, v=v)
            spectrum_times.append(time.perf_counter() - start)
            lams.append(lam)
            losses.append(L)
            persistir(ep + 1, False)
    resultado = _resultado(lams, losses, divergiu, step_times, spectrum_times)
    persistir(EPOCAS if not divergiu else len(lams), True, resultado)
    return resultado


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experimento H10.4 do Projeto 6B")
    parser.add_argument("--dataset", choices=("synthetic", "mnist"), default="synthetic")
    parser.add_argument("--epochs", type=int, default=EPOCAS)
    parser.add_argument("--measure-epochs", type=int, nargs="+", default=None,
                        help="épocas específicas para medir λmax(H)")
    parser.add_argument("--measure-schedule", choices=("h104-sintetico",), default=None,
                        help="grade do arquivo sintético: 250 medições até a época --epochs")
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
    if args.measure_epochs is not None and args.measure_schedule is not None:
        parser.error("use apenas um entre --measure-epochs e --measure-schedule")
    if args.measure_schedule == "h104-sintetico":
        EP_MEDIDAS = medidas_h104_sinteticas(EPOCAS)
    elif args.measure_epochs is not None:
        if any(e <= 0 or e > EPOCAS for e in args.measure_epochs):
            parser.error("cada época em --measure-epochs deve estar entre 1 e --epochs")
        EP_MEDIDAS = sorted(set(args.measure_epochs))
    else:
        EP_MEDIDAS = list(range(1, EPOCAS + 1))
    Path("figures").mkdir(exist_ok=True)
    Path("experiments/results").mkdir(parents=True, exist_ok=True)
    suffix = ("" if args.dataset == "synthetic" and args.epochs == 1500
              else f"_{args.dataset}_{args.epochs}ep")
    npz_path = f"experiments/results/b2_lambda_max{suffix}.npz"

    def gravar_agregado():
        cells = {}
        for salvo in load_complete_trajectories("b2_lambda_max", args.dataset, args.epochs):
            resultado = salvo["result"]
            if len(resultado[0]) != len(EP_MEDIDAS):
                print(
                    f"checkpoint η={salvo['eta']} semente={salvo['seed']} tem "
                    f"{len(resultado[0])} medidas e esta execução espera {len(EP_MEDIDAS)}; "
                    "fica fora deste agregado",
                    flush=True,
                )
                continue
            cells[(float(salvo["eta"]), int(salvo["seed"]))] = {
                "hessian": np.asarray(resultado[0], dtype=float),
                "loss": np.asarray(resultado[1], dtype=float),
                "diverged": bool(resultado[2]),
                "mean_step_seconds": float(resultado[3]),
                "mean_spectrum_seconds": float(resultado[4]),
            }
        try:
            write_eta_seed_grid(
                npz_path, ETAS, SEMENTES, cells,
                vector_fields=("hessian", "loss"),
                scalar_fields=("diverged", "mean_step_seconds", "mean_spectrum_seconds"),
                epochs=np.array(EP_MEDIDAS),
                metadata={
                    "dataset": args.dataset,
                    "epochs_per_run": args.epochs,
                    "spectral_iters": np.array([LANCZOS_ITERS_INICIAL, LANCZOS_ITERS]),
                },
            )
        except AgregadoProtegido as exc:
            print(f"agregado não substituído ({exc})", flush=True)

    fig, axes = plt.subplots(2, len(ETAS), figsize=(16, 7), sharex=True, squeeze=False)
    all_results = {}
    for j, eta in enumerate(ETAS):
        resultados = []
        for idx, seed in enumerate(SEMENTES, start=1):
            caminho = trajectory_path("b2_lambda_max", args.dataset, args.epochs, eta, seed)
            resultados.append(run(eta, seed, args.dataset, caminho))
            gravar_agregado()
            print(f"concluído H10.4: dataset={args.dataset}, η={eta}, "
                  f"semente={seed} ({idx}/{len(SEMENTES)}), "
                  f"épocas={args.epochs}; checkpoint={caminho}", flush=True)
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

    gravar_agregado()
    try:
        axes[0, 0].set_ylabel("λmax(H)"); axes[0, 0].legend()
        axes[1, 0].set_ylabel("perda de treino")
        plt.tight_layout()
        plt.savefig(f"figures/b2_h104_lambda_max{suffix}.png", dpi=150)
    except Exception as exc:
        print(f"figura não gravada ({exc}); os números estão em {npz_path}", flush=True)
