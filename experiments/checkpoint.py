"""Gravação durável de trajetórias longas.

O treino não fica só na memória. Cada época vai para um pickle e, quando uma
trajetória termina, o npz agregado é reescrito. A substituição só acontece
depois que o arquivo novo está fechado e sincronizado no disco. Uma falha no
meio da escrita deixa o arquivo anterior intacto. Uma nova execução com menos
sementes não apaga células que o agregado já tinha.
"""

import json
import os
import pickle
from pathlib import Path

import numpy as np


class AgregadoProtegido(RuntimeError):
    """O agregado existente fica como está para não perder uma trajetória."""


def trajectory_directory(kind, dataset, epochs):
    return Path("experiments/results/checkpoints") / f"{kind}_{dataset}_{epochs}ep"


def trajectory_path(kind, dataset, epochs, eta, seed):
    label = f"{float(eta):g}".replace(".", "p")
    return trajectory_directory(kind, dataset, epochs) / f"eta{label}_seed{int(seed)}.pkl"


def _fsync_directory(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_durable(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with open(temporary, "w+b") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def atomic_pickle(path, payload):
    def write(handle):
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)

    _write_durable(path, write)


def load_pickle(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "rb") as handle:
        return pickle.load(handle)


def atomic_savez(path, **arrays):
    def write(handle):
        np.savez_compressed(handle, **arrays)

    _write_durable(path, write)


def atomic_json(path, payload):
    def write(handle):
        text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        handle.write(text.encode("utf-8"))

    _write_durable(path, write)


def _eta_seed_key(eta, seed):
    return (f"{float(eta):g}", int(seed))


def load_complete_trajectories(kind, dataset, epochs):
    directory = trajectory_directory(kind, dataset, epochs)
    if not directory.is_dir():
        return []
    encontrados = []
    for path in sorted(directory.glob("eta*_seed*.pkl")):
        if not path.name.endswith(".pkl") or ".tmp" in path.name:
            continue
        salvo = load_pickle(path)
        if not salvo or not salvo.get("complete"):
            continue
        if "eta" not in salvo or "seed" not in salvo or "result" not in salvo:
            raise AgregadoProtegido(
                f"{path} está marcado como completo e não tem eta, semente e resultado. "
                "O agregado existente foi mantido."
            )
        encontrados.append(salvo)
    return encontrados


def _read_previous_cells(path, vector_fields, scalar_fields, epochs):
    if not path.exists():
        return {}
    try:
        archive = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise AgregadoProtegido(
            f"não consegui ler {path} ({exc}). O arquivo existente foi mantido."
        ) from exc
    with archive:
        files = set(archive.files)
        if "etas" not in files or "seeds" not in files or "epochs" not in files:
            raise AgregadoProtegido(
                f"{path} não tem os eixos etas, seeds e epochs. O arquivo existente foi mantido."
            )
        old_epochs = np.asarray(archive["epochs"]).reshape(-1)
        if not np.array_equal(old_epochs.astype(int), np.asarray(epochs).astype(int)):
            raise AgregadoProtegido(
                f"{path} mede as épocas {old_epochs.tolist()[:8]}… "
                f"({len(old_epochs)} pontos) e esta execução mede "
                f"{np.asarray(epochs).astype(int).tolist()[:8]}… "
                f"({len(epochs)} pontos). O arquivo existente foi mantido."
            )
        etas = np.asarray(archive["etas"], dtype=float).reshape(-1)
        seeds = np.asarray(archive["seeds"], dtype=int).reshape(-1)
        expected = (len(etas), len(seeds), len(old_epochs))
        missing = [name for name in vector_fields + scalar_fields if name not in files]
        if missing:
            raise AgregadoProtegido(
                f"{path} não tem {missing}. O arquivo existente foi mantido."
            )
        vectors = {}
        for name in vector_fields:
            arr = np.asarray(archive[name])
            if arr.shape != expected:
                raise AgregadoProtegido(
                    f"{path} guarda {name} com forma {arr.shape}; "
                    f"esta execução espera {expected}. O arquivo existente foi mantido."
                )
            vectors[name] = arr
        scalars = {}
        for name in scalar_fields:
            arr = np.asarray(archive[name])
            if arr.shape != expected[:2]:
                raise AgregadoProtegido(
                    f"{path} guarda {name} com forma {arr.shape}; "
                    f"esta execução espera {expected[:2]}. O arquivo existente foi mantido."
                )
            scalars[name] = arr
    cells = {}
    for j, eta in enumerate(etas):
        for i, seed in enumerate(seeds):
            has_number = any(np.any(np.isfinite(vectors[name][j, i])) for name in vector_fields)
            diverged = bool(scalars["diverged"][j, i]) if "diverged" in scalars else False
            if not has_number and not diverged:
                continue
            cell = {name: vectors[name][j, i].copy() for name in vector_fields}
            for name in scalar_fields:
                cell[name] = scalars[name][j, i].item()
            cells[_eta_seed_key(eta, seed)] = (float(eta), int(seed), cell)
    return cells


def write_eta_seed_grid(
    path, etas, seeds, cells, *, vector_fields, scalar_fields, epochs, metadata
):
    """Reescreve o agregado sem apagar trajetória já gravada.

    `cells` mapeia (eta, semente) para os campos de uma trajetória completa.
    Células ausentes são copiadas do arquivo atual quando o eixo de épocas
    coincide. Se o arquivo atual tiver outro protocolo, ele não é substituído.
    """
    path = Path(path)
    epochs = np.asarray(epochs)
    vector_length = int(epochs.shape[0])
    previous = _read_previous_cells(path, vector_fields, scalar_fields, epochs)

    ordered_etas = [float(eta) for eta in etas]
    ordered_seeds = [int(seed) for seed in seeds]
    seen_etas = {_eta_seed_key(eta, 0)[0] for eta in ordered_etas}
    seen_seeds = set(ordered_seeds)
    extra_etas = []
    extra_seeds = []
    for _key, (eta, seed, _cell) in previous.items():
        if _eta_seed_key(eta, seed)[0] not in seen_etas:
            extra_etas.append(eta)
            seen_etas.add(_eta_seed_key(eta, seed)[0])
        if seed not in seen_seeds:
            extra_seeds.append(seed)
            seen_seeds.add(seed)
    ordered_etas.extend(sorted(extra_etas))
    ordered_seeds.extend(sorted(extra_seeds))

    merged = {key: cell for key, (_eta, _seed, cell) in previous.items()}
    for (eta, seed), cell in cells.items():
        for name in vector_fields:
            values = np.asarray(cell[name], dtype=float)
            if values.shape != (vector_length,):
                raise AgregadoProtegido(
                    f"a trajetória η={eta}, semente={seed} tem {values.shape[0]} "
                    f"medidas em {name} e o agregado espera {vector_length}. "
                    "O arquivo existente foi mantido."
                )
        merged[_eta_seed_key(eta, seed)] = cell

    forma = (len(ordered_etas), len(ordered_seeds), vector_length)
    arrays = {name: np.full(forma, np.nan) for name in vector_fields}
    for name in scalar_fields:
        if name == "diverged":
            arrays[name] = np.zeros(forma[:2], dtype=bool)
        else:
            arrays[name] = np.full(forma[:2], np.nan)
    for j, eta in enumerate(ordered_etas):
        for i, seed in enumerate(ordered_seeds):
            cell = merged.get(_eta_seed_key(eta, seed))
            if cell is None:
                continue
            for name in vector_fields:
                arrays[name][j, i] = np.asarray(cell[name], dtype=float)
            for name in scalar_fields:
                arrays[name][j, i] = cell[name]
    atomic_savez(
        path,
        etas=np.asarray(ordered_etas, dtype=float),
        seeds=np.asarray(ordered_seeds, dtype=int),
        epochs=epochs,
        **arrays,
        **metadata,
    )
