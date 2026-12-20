"""
dataclass for configuration:
- mini-batch size
classes for dataloaders
- gaussian
- gaussian mixtures
- MNIST
- CIFAR

in the classes, we need functions :
- random sample
- getting next (to iterate over the dataset deterministically ?)
"""

import os
import ssl
import sys
from abc import ABC, abstractmethod
from pathlib import Path

import torch
from torch.utils.data import DataLoader, IterableDataset, Subset

class Dataloader(ABC):
    @abstractmethod
    def random_sample(self, n_sample, distinct):
        """
            Returns n_sample random samples from the dataset.
            A parameter controls whether they have to be distinct or not.
        """
        ...

    def next(self, n_sample):
        """
            Only works with discrete distributions (MNIST, CIFAR...).
            Returns the n_sample next samples from the dataset (deterministic iteration)
        """
        ...

class Gaussian(Dataloader):
    def __init__(self, config, mu = None, std = 1):
        super().__init__()
        self.dim = config.input_dim
        self.mu = mu if mu != None else torch.zeros(self.dim)
        self.std = std

    def random_sample(self, n_sample, distinct = False):
        # since the gaussian has no atoms, the parameter distinct can be ignored with probability 1
        sz = (n_sample,) + (self.dim if isinstance(self.dim, tuple) else (self.dim,))
        return self.mu[None, :] + self.std * torch.randn(sz)

class GaussianDataset(IterableDataset):
    def __init__(self, config, mu=None, std=None):
        super().__init__()
        self.dim = config.input_dim
        self.mu = mu if mu != None else torch.zeros(self.dim)
        self.std = std if std != None else 1.

    def __iter__(self):
        while True:
            yield self.mu + self.std * torch.randn(self.dim)

def load_mnist(train=True):
    from torchvision.datasets import MNIST
    from torchvision.transforms import ToTensor

    # return MNIST(root = './data/MNIST/', train = True, transform=ToTensor(), download=True)
    mac_certificates = Path("/etc/ssl/cert.pem")
    if sys.platform == "darwin" and ssl.get_default_verify_paths().cafile is None:
        if mac_certificates.is_file():
            os.environ.setdefault("SSL_CERT_FILE", str(mac_certificates))

    data_dir = Path(__file__).resolve().parents[1] / "data" / "MNIST"
    return MNIST(root=data_dir, train=train, transform=ToTensor(), download=True)


def load_cifar(train=True, *, centered=False):
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose, Normalize, ToTensor

    # return CIFAR10(root = './data/CIFAR10/', train = True, transform=ToTensor(), download=True)
    mac_certificates = Path("/etc/ssl/cert.pem")
    if sys.platform == "darwin" and ssl.get_default_verify_paths().cafile is None:
        if mac_certificates.is_file():
            os.environ.setdefault("SSL_CERT_FILE", str(mac_certificates))

    data_dir = Path(__file__).resolve().parents[1] / "data" / "CIFAR10"
    transform = Compose([ToTensor(), Normalize((0.5,) * 3, (0.5,) * 3)]) if centered else ToTensor()
    return CIFAR10(root=data_dir, train=train, transform=transform, download=True)


class UnifSampler:
    def __init__(self, dataset):
        self.dataset = dataset

    def random_sample(self, n_sample):
        indices = torch.randint(len(self.dataset), (n_sample,)).tolist()
        images = [self.dataset[index][0] for index in indices]
        return torch.stack(images).flatten(1)


class HorseSampler(UnifSampler):
    def __init__(self, dataset):
        horse_label = dataset.class_to_idx["horse"]
        horse_indices = [i for i, label in enumerate(dataset.targets) if label == horse_label]
        super().__init__(Subset(dataset, horse_indices))


if __name__=="__main__":
    mnistSampler = UnifSampler(load_mnist())
    cifarSampler = UnifSampler(load_cifar())
    img1 = mnistSampler.random_sample(1)
    img2 = cifarSampler.random_sample(1)
    print('1:', img1.shape, '2:', img2.shape)
    # cifar : 3072 mnist : 784


