import numpy as np

from experiments.checkpoint import atomic_pickle, atomic_savez, load_pickle, trajectory_path


def test_pickle_atomico_substitui_o_arquivo(tmp_path):
    destino = tmp_path / "traj.pkl"
    atomic_pickle(destino, {"epoch_done": 1, "loss": [0.2]})
    atomic_pickle(destino, {"epoch_done": 2, "loss": [0.2, 0.1]})

    assert load_pickle(destino)["epoch_done"] == 2
    assert not destino.with_name(destino.name + ".tmp").exists()


def test_npz_atomico_preserva_o_nome_final(tmp_path):
    destino = tmp_path / "agregado.npz"
    atomic_savez(destino, loss=np.array([1.0, 0.5]))

    with np.load(destino) as arquivo:
        assert arquivo["loss"].tolist() == [1.0, 0.5]
    assert not (tmp_path / "agregado.npz.tmp.npz").exists()


def test_caminho_de_trajetoria_separa_taxa_e_semente():
    caminho = trajectory_path("b2_fisher", "mnist", 1500, 0.5, 3)
    assert caminho.as_posix() == (
        "experiments/results/checkpoints/b2_fisher_mnist_1500ep/eta0p5_seed3.pkl"
    )
