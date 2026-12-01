import torch

from experiments import data_6b


def test_mnist_usa_subconjunto_comum_de_5000_imagens(monkeypatch):
    class FakeMNIST:
        def __init__(self, root, train, download):
            assert train and download
            self.targets = torch.arange(7000) % 10
            self.data = torch.arange(7000 * 28 * 28, dtype=torch.int64)
            self.data = (self.data % 256).to(torch.uint8).reshape(7000, 28, 28)

    monkeypatch.setattr("torchvision.datasets.MNIST", FakeMNIST)
    data_6b.load_data_6b.cache_clear()
    try:
        X0, y0 = data_6b.load_data_6b("mnist", seed=0)
        X1, y1 = data_6b.load_data_6b("mnist", seed=1)
        assert X0.shape == (5000, 784)
        assert torch.equal(X0, X1)
        assert not torch.equal(y0, y1)
        assert torch.count_nonzero(y0 != FakeMNIST("data", True, True).targets[
            torch.randperm(7000, generator=torch.Generator().manual_seed(
                data_6b.MNIST_SUBSET_SEED))[:5000]
        ]) == 1000
    finally:
        data_6b.load_data_6b.cache_clear()
