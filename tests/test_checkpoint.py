import json

import numpy as np
import pytest

from experiments.checkpoint import (
    AgregadoProtegido,
    atomic_json,
    atomic_pickle,
    atomic_savez,
    load_pickle,
    trajectory_path,
    write_eta_seed_grid,
)


def test_pickle_atomico_substitui_o_arquivo(tmp_path):
    destino = tmp_path / "traj.pkl"
    atomic_pickle(destino, {"epoch_done": 1, "loss": [0.2]})
    atomic_pickle(destino, {"epoch_done": 2, "loss": [0.2, 0.1]})

    assert load_pickle(destino)["epoch_done"] == 2
    assert not destino.with_name(destino.name + ".tmp").exists()


def test_falha_no_pickle_preserva_o_arquivo_anterior(tmp_path, monkeypatch):
    destino = tmp_path / "traj.pkl"
    atomic_pickle(destino, {"epoch_done": 3, "loss": [0.2]})

    def quebra(payload, handle, protocol):
        handle.write(b"incompleto")
        raise RuntimeError("disco cheio")

    monkeypatch.setattr("experiments.checkpoint.pickle.dump", quebra)
    with pytest.raises(RuntimeError, match="disco cheio"):
        atomic_pickle(destino, {"epoch_done": 4, "loss": [0.2, 0.1]})

    assert load_pickle(destino)["epoch_done"] == 3
    assert not destino.with_name(destino.name + ".tmp").exists()


def test_npz_atomico_preserva_o_nome_final(tmp_path):
    destino = tmp_path / "agregado.npz"
    atomic_savez(destino, loss=np.array([1.0, 0.5]))

    with np.load(destino) as arquivo:
        assert arquivo["loss"].tolist() == [1.0, 0.5]
    assert not destino.with_name(destino.name + ".tmp").exists()


def test_falha_no_npz_preserva_o_arquivo_anterior(tmp_path, monkeypatch):
    destino = tmp_path / "agregado.npz"
    atomic_savez(destino, loss=np.array([1.0]))
    antes = destino.read_bytes()

    def quebra(file, **arrays):
        file.write(b"nao e um zip")
        raise RuntimeError("interrompeu")

    monkeypatch.setattr("experiments.checkpoint.np.savez_compressed", quebra)
    with pytest.raises(RuntimeError, match="interrompeu"):
        atomic_savez(destino, loss=np.array([9.0]))

    assert destino.read_bytes() == antes
    with np.load(destino) as arquivo:
        assert arquivo["loss"].tolist() == [1.0]


def test_json_atomico_nao_trunca_o_arquivo_bom(tmp_path, monkeypatch):
    destino = tmp_path / "resultados.json"
    atomic_json(destino, [{"modelo": "logreg", "noise_rate": 0.2}])

    def quebra(payload, **kwargs):
        raise TypeError("valor fora do json")

    monkeypatch.setattr("experiments.checkpoint.json.dumps", quebra)
    with pytest.raises(TypeError):
        atomic_json(destino, [{"modelo": "mlp"}])

    assert json.loads(destino.read_text()) == [{"modelo": "logreg", "noise_rate": 0.2}]


def test_caminho_de_trajetoria_separa_taxa_e_semente():
    caminho = trajectory_path("b2_fisher", "mnist", 1500, 0.5, 3)
    assert caminho.as_posix() == (
        "experiments/results/checkpoints/b2_fisher_mnist_1500ep/eta0p5_seed3.pkl"
    )


def _celula(hessian, loss, diverged=False):
    return {
        "hessian": np.asarray(hessian, dtype=float),
        "loss": np.asarray(loss, dtype=float),
        "diverged": diverged,
        "mean_step_seconds": 0.01,
        "mean_spectrum_seconds": 0.2,
    }


def _gravar(destino, etas, seeds, cells, epochs):
    write_eta_seed_grid(
        destino, etas, seeds, cells,
        vector_fields=("hessian", "loss"),
        scalar_fields=("diverged", "mean_step_seconds", "mean_spectrum_seconds"),
        epochs=np.asarray(epochs),
        metadata={"dataset": "mnist", "epochs_per_run": len(epochs)},
    )


def test_reedicao_parcial_conserva_as_outras_trajetorias(tmp_path):
    destino = tmp_path / "b2_lambda_max_mnist_1500ep.npz"
    _gravar(
        destino, [0.5, 1.0], [0, 1],
        {
            (0.5, 0): _celula([1.0, 1.1], [0.4, 0.3]),
            (0.5, 1): _celula([2.0, 2.1], [0.5, 0.4]),
            (1.0, 0): _celula([3.0, 3.1], [0.6, 0.5]),
            (1.0, 1): _celula([4.0, 4.1], [0.7, 0.6]),
        },
        [1, 2],
    )

    _gravar(
        destino, [0.5], [0],
        {(0.5, 0): _celula([9.0, 9.1], [0.2, 0.1])},
        [1, 2],
    )

    with np.load(destino) as arquivo:
        etas = arquivo["etas"].tolist()
        seeds = arquivo["seeds"].astype(int).tolist()
        hessian = arquivo["hessian"]
    assert etas == [0.5, 1.0]
    assert seeds == [0, 1]
    assert hessian[0, 0].tolist() == [9.0, 9.1]
    assert hessian[0, 1].tolist() == [2.0, 2.1]
    assert hessian[1, 0].tolist() == [3.0, 3.1]
    assert hessian[1, 1].tolist() == [4.0, 4.1]


def test_protocolo_diferente_nao_substitui_o_agregado(tmp_path):
    destino = tmp_path / "b2_lambda_max.npz"
    _gravar(
        destino, [0.5], [0],
        {(0.5, 0): _celula([1.0, 1.1, 1.2], [0.3, 0.2, 0.1])},
        [1, 2, 3],
    )
    antes = destino.read_bytes()

    with pytest.raises(AgregadoProtegido):
        _gravar(
            destino, [0.5], [0],
            {(0.5, 0): _celula([8.0, 8.1], [0.2, 0.1])},
            [1, 2],
        )

    assert destino.read_bytes() == antes
    with np.load(destino) as arquivo:
        assert arquivo["hessian"].shape == (1, 1, 3)


def test_grades_sinteticas_coincidem_com_os_arquivos():
    from experiments.b2_lambda_max import medidas_h104_sinteticas

    with np.load("experiments/results/b2_lambda_max.npz") as arquivo:
        assert medidas_h104_sinteticas(1500) == arquivo["epochs"].tolist()
    with np.load("experiments/results/b2_fisher.npz") as arquivo:
        assert arquivo["epochs"].tolist() == list(range(10, 1501, 10))
