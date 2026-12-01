"""Gravação atômica de trajetórias longas.

Um gráfico ou um processo morto no fim da execução não pode levar embora
horas de treino. Cada época vai para um pickle; o npz agregado é reescrito
quando uma trajetória termina.
"""

import os
import pickle
from pathlib import Path

import numpy as np


def trajectory_path(kind, dataset, epochs, eta, seed):
    directory = Path("experiments/results/checkpoints") / f"{kind}_{dataset}_{epochs}ep"
    label = f"{eta:g}".replace(".", "p")
    return directory / f"eta{label}_seed{int(seed)}.pkl"


def atomic_pickle(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_pickle(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "rb") as handle:
        return pickle.load(handle)


def atomic_savez(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)
