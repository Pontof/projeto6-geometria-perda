"""Geração e carregamento determinísticos dos dados do Subprojeto 6B."""

from functools import lru_cache

import torch


MNIST_SUBSET_SEED = 6_006


@lru_cache(maxsize=None)
def load_data_6b(dataset: str, seed: int, noise: float = 0.2):
    """Retorna dados determinísticos; MNIST mantém os mesmos 5 mil exemplos entre sementes."""
    generator = torch.Generator().manual_seed(seed)
    if dataset == "synthetic":
        n, d, classes = 500, 20, 3
        X = torch.randn(n, d, generator=generator, dtype=torch.float64)
        weights = torch.randn(d, classes, generator=generator, dtype=torch.float64)
        y = (X @ weights).argmax(dim=1)
    elif dataset == "mnist":
        from torchvision.datasets import MNIST

        data = MNIST(root="data", train=True, download=True)
        count = min(5000, len(data.targets))
        subset_generator = torch.Generator().manual_seed(MNIST_SUBSET_SEED)
        indices = torch.randperm(len(data.targets), generator=subset_generator)[:count]
        X = data.data[indices].reshape(count, -1).to(torch.float64) / 255.0
        y = data.targets[indices].to(torch.long)
        classes = 10
    else:
        raise ValueError("dataset deve ser 'synthetic' ou 'mnist'.")

    n = y.numel()
    n_corrupt = round(noise * n)
    if n_corrupt:
        indices = torch.randperm(n, generator=generator)[:n_corrupt]
        offsets = torch.randint(1, classes, (n_corrupt,), generator=generator)
        y[indices] = (y[indices] + offsets) % classes
    return X.contiguous(), y.contiguous()
