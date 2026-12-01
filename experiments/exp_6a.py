import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from math import erfc, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

from experiments.checkpoint import atomic_json, atomic_pickle, load_pickle
from src.hvp import grad_norm_and_trace
from src.models import (
    MLP,
    RegressaoLogisticaBinaria,
    curvatura_exata_logistica,
    perda_exemplo,
)


def carregar_mnist_binario(n_train: int = 10000, noise_rate: float = 0.0, seed: int = 42):
    """Carrega subconjunto binário do MNIST (par=0, ímpar=1) com ruído simétrico."""
    data_dir = ROOT / "data"
    treino = datasets.MNIST(root=str(data_dir), train=True, download=True)

    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(treino), generator=gen)[:n_train]

    X = treino.data[idx].float().view(n_train, -1) / 255.0
    X = (X - 0.1307) / 0.3081
    y_limpo = (treino.targets[idx] % 2).long()  # 0 = par, 1 = ímpar

    n_ruido = int(round(n_train * noise_rate))
    is_noisy = torch.zeros(n_train, dtype=torch.bool)
    if n_ruido > 0:
        idx_ruido = torch.randperm(n_train, generator=gen)[:n_ruido]
        is_noisy[idx_ruido] = True

    y_observado = y_limpo.clone()
    y_observado[is_noisy] = 1 - y_observado[is_noisy]
    return X, y_observado, is_noisy


def selecionar_monitorados(is_noisy: torch.Tensor, k_total: int = 1000, seed: int = 42):
    """Seleciona uma amostra fixa de K exemplos (balanceada quando há ruído)."""
    gen = torch.Generator().manual_seed(seed)
    idx_ruidosos = torch.where(is_noisy)[0]
    idx_limpos = torch.where(~is_noisy)[0]

    if len(idx_ruidosos) == 0:
        return idx_limpos[torch.randperm(len(idx_limpos), generator=gen)[:k_total]]

    k_ruido = min(k_total // 2, len(idx_ruidosos))
    k_limpo = k_total - k_ruido
    sel_ruido = idx_ruidosos[torch.randperm(len(idx_ruidosos), generator=gen)[:k_ruido]]
    sel_limpo = idx_limpos[torch.randperm(len(idx_limpos), generator=gen)[:k_limpo]]
    return torch.cat([sel_limpo, sel_ruido])


def mann_whitney_u_unilateral(amostra_maior: np.ndarray, amostra_menor: np.ndarray) -> float:
    """Calcula p-valor unilateral (H1: amostra_maior > amostra_menor) via aproximação normal."""
    n1, n2 = len(amostra_maior), len(amostra_menor)
    if n1 == 0 or n2 == 0:
        return float("nan")
    diffs = amostra_maior[:, None] - amostra_menor[None, :]
    u_stat = np.sum(diffs > 0) + 0.5 * np.sum(diffs == 0)
    mu = n1 * n2 / 2.0
    sigma = np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
    if sigma == 0:
        return 1.0
    z = (u_stat - mu) / sigma
    return float(0.5 * erfc(z / sqrt(2.0)))


def avaliar_monitorados(
    model,
    X_mon: torch.Tensor,
    y_mon: torch.Tensor,
    eh_binaria: bool,
    num_vectors: int = 10,
    seed: int = 0,
):
    """Mede perda, ||∇ℓ_i||_2 e traço da Hessiana por exemplo (exato na LogReg; Hutchinson no MLP)."""
    model.eval()
    if isinstance(model, RegressaoLogisticaBinaria):
        return curvatura_exata_logistica(model, X_mon, y_mon)

    params = [p for p in model.parameters() if p.requires_grad]
    gen = torch.Generator().manual_seed(seed)

    perdas = []
    gnorms = []
    tracos = []
    for i in range(len(X_mon)):
        xi = X_mon[i : i + 1]
        yi = y_mon[i : i + 1]

        def loss_fn():
            out = model(xi)
            return perda_exemplo(out, yi, binaria=eh_binaria, reduction="mean")

        with torch.no_grad():
            l_val = loss_fn().item()

        gn_val, tr_val = grad_norm_and_trace(
            loss_fn, params, num_vectors=num_vectors, generator=gen
        )
        perdas.append(l_val)
        gnorms.append(gn_val)
        tracos.append(tr_val)

    return np.array(perdas), np.array(gnorms), np.array(tracos)


def verificar_hutchinson_na_logistica(
    model: RegressaoLogisticaBinaria,
    X_sub: torch.Tensor,
    y_sub: torch.Tensor,
    num_vectors: int = 10,
    seed: int = 0,
) -> float:
    """Compara o traço de Hutchinson com o traço exato (Prop. 10.5) e retorna o erro relativo médio."""
    _, _, tr_exato = curvatura_exata_logistica(model, X_sub, y_sub)
    params = [p for p in model.parameters() if p.requires_grad]
    gen = torch.Generator().manual_seed(seed)
    tr_hutch = []
    for i in range(len(X_sub)):
        xi = X_sub[i : i + 1]
        yi = y_sub[i : i + 1]

        def loss_fn():
            return perda_exemplo(model(xi), yi, binaria=True, reduction="mean")

        _, tr_val = grad_norm_and_trace(
            loss_fn, params, num_vectors=num_vectors, generator=gen
        )
        tr_hutch.append(tr_val)
    tr_hutch = np.array(tr_hutch)
    denom = np.maximum(np.abs(tr_exato), 1e-8)
    return float(np.mean(np.abs(tr_hutch - tr_exato) / denom))


def _resumo_serie(mat: np.ndarray, mask: np.ndarray):
    if not np.any(mask):
        return [], []
    sub = mat[:, mask]
    return sub.mean(axis=1).tolist(), sub.std(axis=1).tolist()


def treinar_cenario(
    nome_modelo: str,
    noise_rate: float,
    epochs: int = 20,
    batch_size: int = 128,
    lr: float | None = None,
    k_mon: int = 1000,
    num_vectors: int = 10,
    seed: int = 42,
):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    X, y, is_noisy = carregar_mnist_binario(n_train=10000, noise_rate=noise_rate, seed=seed)
    idx_mon = selecionar_monitorados(is_noisy, k_total=k_mon, seed=seed)

    X_mon = X[idx_mon]
    y_mon = y[idx_mon]
    noisy_mon = is_noisy[idx_mon].numpy().astype(int)

    if nome_modelo == "logreg":
        model = RegressaoLogisticaBinaria(d_in=784)
        eh_binaria = True
        # No MNIST padronizado, E[||x||^2] ~ 785 -> tr_max ~ 196; η=0.01 respeita η < 2/L.
        lr_efetivo = 0.01 if lr is None else lr
    else:
        model = MLP(d_in=784, d_hid=128, n_classes=2)
        eh_binaria = False
        lr_efetivo = 0.05 if lr is None else lr

    optimizer = torch.optim.SGD(model.parameters(), lr=lr_efetivo)
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)

    epocas_avaliadas = [0]
    hist_perdas = []
    hist_gnorms = []
    hist_tracos = []

    tempo_treino_s = 0.0
    t_eval_0 = time.perf_counter()
    p0, gn0, tr0 = avaliar_monitorados(
        model, X_mon, y_mon, eh_binaria=eh_binaria, num_vectors=num_vectors, seed=seed
    )
    tempo_eval_s = time.perf_counter() - t_eval_0
    assert tr0.max() > 0.0, f"Sanity check falhou: traço nulo na época 0 ({nome_modelo})"

    erro_rel_hutch_ep0 = None
    if isinstance(model, RegressaoLogisticaBinaria):
        erro_rel_hutch_ep0 = verificar_hutchinson_na_logistica(
            model, X_mon[:50], y_mon[:50], num_vectors=num_vectors, seed=seed
        )

    hist_perdas.append(p0)
    hist_gnorms.append(gn0)
    hist_tracos.append(tr0)

    for epoca in range(1, epochs + 1):
        t_tr_0 = time.perf_counter()
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = perda_exemplo(logits, yb, binaria=eh_binaria, reduction="mean")
            loss.backward()
            optimizer.step()
        tempo_treino_s += time.perf_counter() - t_tr_0

        epocas_avaliadas.append(epoca)
        t_ev_0 = time.perf_counter()
        pe, gne, tre = avaliar_monitorados(
            model,
            X_mon,
            y_mon,
            eh_binaria=eh_binaria,
            num_vectors=num_vectors,
            seed=seed + epoca,
        )
        tempo_eval_s += time.perf_counter() - t_ev_0
        hist_perdas.append(pe)
        hist_gnorms.append(gne)
        hist_tracos.append(tre)

    mat_perdas = np.stack(hist_perdas, axis=0)
    mat_gnorms = np.stack(hist_gnorms, axis=0)
    mat_tracos = np.stack(hist_tracos, axis=0)
    epocas_arr = np.array(epocas_avaliadas)

    idx_pico = np.argmax(mat_tracos, axis=0)
    t_pico = epocas_arr[idx_pico].astype(float)
    auc_curv = np.trapezoid(mat_tracos, x=epocas_arr, axis=0)

    mask_limpo = noisy_mon == 0
    mask_ruido = noisy_mon == 1

    tr_m_limpo, tr_s_limpo = _resumo_serie(mat_tracos, mask_limpo)
    tr_m_ruido, tr_s_ruido = _resumo_serie(mat_tracos, mask_ruido)
    gn_m_limpo, gn_s_limpo = _resumo_serie(mat_gnorms, mask_limpo)
    gn_m_ruido, gn_s_ruido = _resumo_serie(mat_gnorms, mask_ruido)
    pe_m_limpo, pe_s_limpo = _resumo_serie(mat_perdas, mask_limpo)
    pe_m_ruido, pe_s_ruido = _resumo_serie(mat_perdas, mask_ruido)

    n_evals = len(epocas_avaliadas) * len(X_mon)
    resumo = {
        "modelo": nome_modelo,
        "noise_rate": noise_rate,
        "lr": lr_efetivo,
        "k_mon": len(X_mon),
        "num_vectors": num_vectors,
        "epocas": epocas_arr.tolist(),
        "noisy_mon": noisy_mon.tolist(),
        "traco_medio_limpo": tr_m_limpo,
        "traco_std_limpo": tr_s_limpo,
        "traco_medio_ruidoso": tr_m_ruido,
        "traco_std_ruidoso": tr_s_ruido,
        "gnorm_medio_limpo": gn_m_limpo,
        "gnorm_std_limpo": gn_s_limpo,
        "gnorm_medio_ruidoso": gn_m_ruido,
        "gnorm_std_ruidoso": gn_s_ruido,
        "perda_media_limpo": pe_m_limpo,
        "perda_std_limpo": pe_s_limpo,
        "perda_media_ruidoso": pe_m_ruido,
        "perda_std_ruidoso": pe_s_ruido,
        "tempo_treino_s": round(tempo_treino_s, 3),
        "tempo_eval_s": round(tempo_eval_s, 3),
        "tempo_total_s": round(tempo_treino_s + tempo_eval_s, 3),
        "ms_por_exemplo_eval": round(1000.0 * tempo_eval_s / n_evals, 4),
    }
    if erro_rel_hutch_ep0 is not None:
        resumo["erro_rel_hutchinson_ep0"] = round(erro_rel_hutch_ep0, 4)

    if np.any(mask_ruido):
        t_limpo = t_pico[mask_limpo]
        t_ruido = t_pico[mask_ruido]
        p_mw = mann_whitney_u_unilateral(t_ruido, t_limpo)

        auroc_tpico = float(roc_auc_score(noisy_mon, t_pico))
        auroc_auc_curv = float(roc_auc_score(noisy_mon, auc_curv))

        ep_inicio, ep_meio, ep_fim = 1, epochs // 2, epochs
        auroc_perda_inicio = float(roc_auc_score(noisy_mon, mat_perdas[ep_inicio]))
        auroc_perda_meio = float(roc_auc_score(noisy_mon, mat_perdas[ep_meio]))
        auroc_perda_fim = float(roc_auc_score(noisy_mon, mat_perdas[ep_fim]))
        auroc_gnorm_fim = float(roc_auc_score(noisy_mon, mat_gnorms[ep_fim]))

        melhor_perda = max(auroc_perda_inicio, auroc_perda_meio, auroc_perda_fim)
        melhor_traj = max(auroc_tpico, auroc_auc_curv)

        resumo.update({
            "t_pico_media_limpo": float(t_limpo.mean()),
            "t_pico_mediana_limpo": float(np.median(t_limpo)),
            "t_pico_media_ruidoso": float(t_ruido.mean()),
            "t_pico_mediana_ruidoso": float(np.median(t_ruido)),
            "p_valor_mann_whitney": p_mw,
            "auroc_t_pico": auroc_tpico,
            "auroc_auc_curv": auroc_auc_curv,
            "auroc_perda_inicio": auroc_perda_inicio,
            "auroc_perda_meio": auroc_perda_meio,
            "auroc_perda_fim": auroc_perda_fim,
            "auroc_gnorm_fim": auroc_gnorm_fim,
            "delta_auroc": float(melhor_traj - melhor_perda),
        })

    return resumo


def plotar_trajetorias(resultados_modelo: list, titulo_modelo: str, caminho_saida: Path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.8), sharex=True)
    for col, res in enumerate(resultados_modelo):
        epocas = np.array(res["epocas"])

        # Linha superior: Traço da Hessiana
        ax_tr = axes[0, col]
        m_limpo = np.array(res["traco_medio_limpo"])
        s_limpo = np.array(res["traco_std_limpo"])
        ax_tr.plot(epocas, m_limpo, label="Limpos (média)", color="#1f77b4", linewidth=2)
        ax_tr.fill_between(epocas, m_limpo - 0.5 * s_limpo, m_limpo + 0.5 * s_limpo, color="#1f77b4", alpha=0.18)
        if res["traco_medio_ruidoso"]:
            m_ruido = np.array(res["traco_medio_ruidoso"])
            s_ruido = np.array(res["traco_std_ruidoso"])
            ax_tr.plot(epocas, m_ruido, label="Ruidosos (média)", color="#d62728", linestyle="--", linewidth=2)
            ax_tr.fill_between(epocas, m_ruido - 0.5 * s_ruido, m_ruido + 0.5 * s_ruido, color="#d62728", alpha=0.18)
        ax_tr.set_title(f"Ruído ρ = {int(res['noise_rate'] * 100)}%")
        ax_tr.grid(True, alpha=0.3)
        ax_tr.legend(loc="best")

        # Linha inferior: Norma do gradiente ||∇ℓ_i||_2
        ax_gn = axes[1, col]
        gm_limpo = np.array(res["gnorm_medio_limpo"])
        gs_limpo = np.array(res["gnorm_std_limpo"])
        ax_gn.plot(epocas, gm_limpo, label="Limpos (média)", color="#1f77b4", linewidth=2)
        ax_gn.fill_between(epocas, gm_limpo - 0.5 * gs_limpo, gm_limpo + 0.5 * gs_limpo, color="#1f77b4", alpha=0.18)
        if res["gnorm_medio_ruidoso"]:
            gm_ruido = np.array(res["gnorm_medio_ruidoso"])
            gs_ruido = np.array(res["gnorm_std_ruidoso"])
            ax_gn.plot(epocas, gm_ruido, label="Ruidosos (média)", color="#d62728", linestyle="--", linewidth=2)
            ax_gn.fill_between(epocas, gm_ruido - 0.5 * gs_ruido, gm_ruido + 0.5 * gs_ruido, color="#d62728", alpha=0.18)
        ax_gn.set_xlabel("Época")
        ax_gn.grid(True, alpha=0.3)

    axes[0, 0].set_ylabel(r"Traço $\mathrm{tr}(\nabla^2 \ell_i)$")
    axes[1, 0].set_ylabel(r"Norma do gradiente $\|\nabla \ell_i\|_2$")
    fig.suptitle(f"Trajetória da Curvatura e Gradiente Individual — {titulo_modelo}", fontsize=13)
    fig.text(
        0.5, 0.005,
        "Faixa: ±0,5 desvio-padrão entre os exemplos monitorados.",
        ha="center", va="bottom", fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(caminho_saida, dpi=160)
    plt.close(fig)


def plotar_auroc(todos_resultados: list, caminho_saida: Path):
    com_ruido = [r for r in todos_resultados if r["noise_rate"] > 0]
    labels = [f"{r['modelo'].upper()}\n(ρ={int(r['noise_rate']*100)}%)" for r in com_ruido]

    auroc_tpico = [r["auroc_t_pico"] for r in com_ruido]
    auroc_curv = [r["auroc_auc_curv"] for r in com_ruido]
    auroc_perda = [
        max(r["auroc_perda_inicio"], r["auroc_perda_meio"], r["auroc_perda_fim"]) for r in com_ruido
    ]

    x = np.arange(len(labels))
    largura = 0.26

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - largura, auroc_tpico, largura, label=r"Instante do pico ($t_{\mathrm{pico}}$)", color="#2ca02c")
    ax.bar(x, auroc_curv, largura, label=r"Área sob curvatura ($\mathrm{AUC}_{\mathrm{curv}}$)", color="#1f77b4")
    ax.bar(x + largura, auroc_perda, largura, label=r"Melhor perda estática $\ell_i(\theta_{t^*})$", color="#ff7f0e")

    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.2, label="Aleatório (0.50)")
    ax.set_ylabel("AUROC (Detecção de Rótulos Ruidosos)")
    ax.set_title("Subprojeto 6A — Comparativo de AUROC (Hipóteses 10.2 e 10.3)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.28)
    fig.savefig(caminho_saida, dpi=160)
    plt.close(fig)


def _caminho_tarefa(kwargs: dict) -> Path:
    rho = f"{float(kwargs['noise_rate']):g}".replace(".", "p")
    nome = (
        f"{kwargs['nome_modelo']}_rho{rho}_ep{int(kwargs['epochs'])}"
        f"_bs{int(kwargs['batch_size'])}_k{int(kwargs['k_mon'])}"
        f"_m{int(kwargs['num_vectors'])}_seed{int(kwargs['seed'])}.pkl"
    )
    return ROOT / "experiments" / "results" / "checkpoints" / "exp_6a" / nome


def _executar_tarefa(kwargs: dict):
    caminho = _caminho_tarefa(kwargs)
    salvo = load_pickle(caminho)
    if salvo and salvo.get("complete"):
        return salvo["result"]
    resultado = treinar_cenario(**kwargs)
    atomic_pickle(caminho, {"complete": True, "result": resultado})
    return resultado


def main():
    parser = argparse.ArgumentParser(description="Experimento Subprojeto 6A (MNIST Binário)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--k-mon", type=int, default=1000)
    parser.add_argument("--num-vectors", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    taxas_ruido = [0.0, 0.2, 0.4]
    modelos = [("logreg", "Regressão Logística Binária"), ("mlp", "MLP (784→128→2, Tanh)")]

    tarefas = [
        {
            "nome_modelo": cod,
            "noise_rate": rho,
            "epochs": args.epochs,
            "batch_size": 128,
            "k_mon": args.k_mon,
            "num_vectors": args.num_vectors,
            "seed": args.seed,
        }
        for cod, _ in modelos
        for rho in taxas_ruido
    ]

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            todos_resultados = list(ex.map(_executar_tarefa, tarefas))
    else:
        todos_resultados = [_executar_tarefa(t) for t in tarefas]

    out_json = ROOT / "experiments" / "resultados_6a.json"
    atomic_json(out_json, todos_resultados)

    for cod_modelo, nome_legivel in modelos:
        res_modelo = [r for r in todos_resultados if r["modelo"] == cod_modelo]
        for res in res_modelo:
            rho = res["noise_rate"]
            print(
                f"\n>>> {nome_legivel} | ruído={int(rho*100)}% | k_mon={res['k_mon']} | "
                f"treino={res['tempo_treino_s']:.2f}s | eval={res['tempo_eval_s']:.2f}s "
                f"({res['ms_por_exemplo_eval']:.3f} ms/ex)"
            )
            if "erro_rel_hutchinson_ep0" in res:
                print(f"  [Verificação Exata LogReg] Erro rel. médio Hutchinson (M={res['num_vectors']}): {res['erro_rel_hutchinson_ep0']:.4f}")
            if rho > 0:
                print(
                    f"  [H10.1] t_pico médio: limpo={res['t_pico_media_limpo']:.2f} "
                    f"(med={res['t_pico_mediana_limpo']:.1f}) vs. "
                    f"ruidoso={res['t_pico_media_ruidoso']:.2f} "
                    f"(med={res['t_pico_mediana_ruidoso']:.1f}) | "
                    f"p-valor MW={res['p_valor_mann_whitney']:.4e}"
                )
                print(
                    f"  [H10.2] AUROC -> t_pico={res['auroc_t_pico']:.4f} | "
                    f"AUC_curv={res['auroc_auc_curv']:.4f} | "
                    f"gnorm_fim={res['auroc_gnorm_fim']:.4f} | "
                    f"perda(início/meio/fim)=({res['auroc_perda_inicio']:.4f}, "
                    f"{res['auroc_perda_meio']:.4f}, {res['auroc_perda_fim']:.4f}) | "
                    f"ΔAUROC={res['delta_auroc']:+.4f}"
                )

    try:
        for cod_modelo, nome_legivel in modelos:
            res_modelo = [r for r in todos_resultados if r["modelo"] == cod_modelo]
            plotar_trajetorias(res_modelo, nome_legivel, fig_dir / f"a2_trajetorias_{cod_modelo}.png")
        plotar_auroc(todos_resultados, fig_dir / "a2_auroc_6a.png")
    except Exception as exc:
        print(f"figura não gravada ({exc}); os números estão em {out_json}", flush=True)

    print(f"\nConcluído! Figuras salvas em {fig_dir} e resumo em {out_json}.")


if __name__ == "__main__":
    main()
