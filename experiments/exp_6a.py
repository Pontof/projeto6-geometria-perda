import json
import sys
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
from torchvision import datasets, transforms

from src.hvp import grad_norm_and_trace
from src.models import MLP, RegressaoLogisticaBinaria, perda_exemplo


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


def selecionar_monitorados(is_noisy: torch.Tensor, k_total: int = 200, seed: int = 42):
    """Seleciona K exemplos balanceados entre limpos e ruidosos para monitorar a Hessiana."""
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


def avaliar_monitorados(model, X_mon, y_mon, eh_binaria: bool, num_vectors: int = 16, seed: int = 0):
    """Mede perda individual e traço de Hutchinson por exemplo monitorado."""
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    gen = torch.Generator().manual_seed(seed)

    perdas = []
    tracos = []
    for i in range(len(X_mon)):
        xi = X_mon[i : i + 1]
        yi = y_mon[i : i + 1]

        def loss_fn():
            out = model(xi)
            return perda_exemplo(out, yi, binaria=eh_binaria, reduction="mean")

        with torch.no_grad():
            l_val = loss_fn().item()

        _, tr_val = grad_norm_and_trace(loss_fn, params, num_vectors=num_vectors, generator=gen)
        perdas.append(l_val)
        tracos.append(tr_val)

    return np.array(perdas), np.array(tracos)


def treinar_cenario(
    nome_modelo: str,
    noise_rate: float,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 0.05,
    k_mon: int = 200,
    num_vectors: int = 16,
    seed: int = 42,
):
    torch.manual_seed(seed)
    X, y, is_noisy = carregar_mnist_binario(n_train=10000, noise_rate=noise_rate, seed=seed)
    idx_mon = selecionar_monitorados(is_noisy, k_total=k_mon, seed=seed)

    X_mon = X[idx_mon]
    y_mon = y[idx_mon]
    noisy_mon = is_noisy[idx_mon].numpy().astype(int)

    if nome_modelo == "logreg":
        model = RegressaoLogisticaBinaria(d_in=784)
        eh_binaria = True
        lr_efetivo = lr
    else:
        model = MLP(d_in=784, d_hid=128, n_classes=2)
        eh_binaria = False
        lr_efetivo = lr

    optimizer = torch.optim.SGD(model.parameters(), lr=lr_efetivo)
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)

    epocas_avaliadas = [0]
    hist_perdas = []
    hist_tracos = []

    p0, tr0 = avaliar_monitorados(
        model, X_mon, y_mon, eh_binaria=eh_binaria, num_vectors=num_vectors, seed=seed
    )
    assert tr0.max() > 0.0, f"Sanity check falhou: traço nulo na época 0 ({nome_modelo})"
    hist_perdas.append(p0)
    hist_tracos.append(tr0)

    for epoca in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = perda_exemplo(logits, yb, binaria=eh_binaria, reduction="mean")
            loss.backward()
            optimizer.step()

        epocas_avaliadas.append(epoca)
        pe, tre = avaliar_monitorados(
            model, X_mon, y_mon, eh_binaria=eh_binaria, num_vectors=num_vectors, seed=seed + epoca
        )
        hist_perdas.append(pe)
        hist_tracos.append(tre)

    mat_perdas = np.stack(hist_perdas, axis=0)
    mat_tracos = np.stack(hist_tracos, axis=0)
    epocas_arr = np.array(epocas_avaliadas)

    idx_pico = np.argmax(mat_tracos, axis=0)
    t_pico = epocas_arr[idx_pico].astype(float)
    auc_curv = np.trapezoid(mat_tracos, x=epocas_arr, axis=0)

    resumo = {
        "modelo": nome_modelo,
        "noise_rate": noise_rate,
        "epocas": epocas_arr.tolist(),
        "noisy_mon": noisy_mon.tolist(),
        "traco_medio_limpo": mat_tracos[:, noisy_mon == 0].mean(axis=1).tolist(),
        "traco_std_limpo": mat_tracos[:, noisy_mon == 0].std(axis=1).tolist(),
        "traco_medio_ruidoso": (
            mat_tracos[:, noisy_mon == 1].mean(axis=1).tolist() if np.any(noisy_mon == 1) else []
        ),
        "traco_std_ruidoso": (
            mat_tracos[:, noisy_mon == 1].std(axis=1).tolist() if np.any(noisy_mon == 1) else []
        ),
    }

    if np.any(noisy_mon == 1):
        t_limpo = t_pico[noisy_mon == 0]
        t_ruido = t_pico[noisy_mon == 1]
        p_mw = mann_whitney_u_unilateral(t_ruido, t_limpo)

        auroc_tpico = float(roc_auc_score(noisy_mon, t_pico))
        auroc_auc_curv = float(roc_auc_score(noisy_mon, auc_curv))

        ep_inicio, ep_meio, ep_fim = 1, epochs // 2, epochs
        auroc_perda_inicio = float(roc_auc_score(noisy_mon, mat_perdas[ep_inicio]))
        auroc_perda_meio = float(roc_auc_score(noisy_mon, mat_perdas[ep_meio]))
        auroc_perda_fim = float(roc_auc_score(noisy_mon, mat_perdas[ep_fim]))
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
            "delta_auroc": float(melhor_traj - melhor_perda),
        })

    return resumo


def plotar_trajetorias(resultados_modelo: list, titulo_modelo: str, caminho_saida: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    for ax, res in zip(axes, resultados_modelo):
        epocas = np.array(res["epocas"])
        m_limpo = np.array(res["traco_medio_limpo"])
        s_limpo = np.array(res["traco_std_limpo"])

        ax.plot(epocas, m_limpo, label="Limpos (média)", color="#1f77b4", linewidth=2)
        ax.fill_between(epocas, m_limpo - 0.5 * s_limpo, m_limpo + 0.5 * s_limpo, color="#1f77b4", alpha=0.18)

        if res["traco_medio_ruidoso"]:
            m_ruido = np.array(res["traco_medio_ruidoso"])
            s_ruido = np.array(res["traco_std_ruidoso"])
            ax.plot(epocas, m_ruido, label="Ruidosos (média)", color="#d62728", linestyle="--", linewidth=2)
            ax.fill_between(epocas, m_ruido - 0.5 * s_ruido, m_ruido + 0.5 * s_ruido, color="#d62728", alpha=0.18)

        ax.set_title(f"Ruído ρ = {int(res['noise_rate'] * 100)}%")
        ax.set_xlabel("Época")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    axes[0].set_ylabel(r"Traço estimado $\widehat{\mathrm{tr}}(\nabla^2 \ell_i)$")
    fig.suptitle(f"Trajetória da Curvatura Individual — {titulo_modelo}", fontsize=13)
    fig.tight_layout()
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
    ax.set_ylim(0.4, 1.02)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=160)
    plt.close(fig)


def main():
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    taxas_ruido = [0.0, 0.2, 0.4]
    modelos = [("logreg", "Regressão Logística Binária"), ("mlp", "MLP (784→128→2, Tanh)")]

    todos_resultados = []
    for cod_modelo, nome_legivel in modelos:
        res_modelo = []
        for rho in taxas_ruido:
            print(f"\n>>> Executando {nome_legivel} | ruído = {int(rho * 100)}%...")
            res = treinar_cenario(
                nome_modelo=cod_modelo,
                noise_rate=rho,
                epochs=25,
                batch_size=128,
                lr=0.05,
                k_mon=200,
                num_vectors=16,
                seed=42,
            )
            res_modelo.append(res)
            todos_resultados.append(res)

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
                    f"perda(início/meio/fim)=({res['auroc_perda_inicio']:.4f}, "
                    f"{res['auroc_perda_meio']:.4f}, {res['auroc_perda_fim']:.4f}) | "
                    f"ΔAUROC={res['delta_auroc']:+.4f}"
                )

        plotar_trajetorias(res_modelo, nome_legivel, fig_dir / f"a2_trajetorias_{cod_modelo}.png")

    plotar_auroc(todos_resultados, fig_dir / "a2_auroc_6a.png")

    out_json = ROOT / "experiments" / "resultados_6a.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(todos_resultados, f, ensure_ascii=False, indent=2)

    print(f"\nConcluído! Figuras salvas em {fig_dir} e resumo em {out_json}.")


if __name__ == "__main__":
    main()
