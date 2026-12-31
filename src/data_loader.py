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

import os, ssl, sys
from pathlib import Path
import torch
from torch.utils.data import Subset
from torch.utils.data import DataLoader

def dataloader(dataset, batch_size):
    return DataLoader(dataset, batch_size, shuffle=True, drop_last=True)

def load_mnist(batch_size, train=True):
    from torchvision.datasets import MNIST
    from torchvision.transforms import ToTensor

    # return MNIST(root = './data/MNIST/', train = True, transform=ToTensor(), download=True)
    mac_certificates = Path("/etc/ssl/cert.pem")
    if sys.platform == "darwin" and ssl.get_default_verify_paths().cafile is None:
        if mac_certificates.is_file():
            os.environ.setdefault("SSL_CERT_FILE", str(mac_certificates))

    data_dir = Path(__file__).resolve().parents[1] / "data" / "MNIST"
    return dataloader(MNIST(root=data_dir, train=train, transform=ToTensor(), download=True), batch_size)


def load_cifar(batch_size, train=True, *, centered=False):
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose, Normalize, ToTensor

    # return CIFAR10(root = './data/CIFAR10/', train = True, transform=ToTensor(), download=True)
    mac_certificates = Path("/etc/ssl/cert.pem")
    if sys.platform == "darwin" and ssl.get_default_verify_paths().cafile is None:
        if mac_certificates.is_file():
            os.environ.setdefault("SSL_CERT_FILE", str(mac_certificates))

    data_dir = Path(__file__).resolve().parents[1] / "data" / "CIFAR10"
    transform = Compose([ToTensor(), Normalize((0.5,) * 3, (0.5,) * 3)]) if centered else ToTensor()
    return dataloader(CIFAR10(root=data_dir, train=train, transform=transform, download=True), batch_size)

def load_cifar_horses(batch_size, train=True, *, centered=False):
    cifar = load_cifar(batch_size, train, centered=centered).dataset
    horse_label = cifar.class_to_idx["horse"]
    horse_indices = [i for i, label in enumerate(cifar.targets) if label == horse_label]
    return dataloader(Subset(cifar, horse_indices), batch_size)


def load_fashion_mnist(batch_size, train=True):
    from torchvision.datasets import FashionMNIST
    from torchvision.transforms import ToTensor
    
    mac_certificates = Path("/etc/ssl/cert.pem")
    if sys.platform == "darwin" and ssl.get_default_verify_paths().cafile is None:
        if mac_certificates.is_file():
            os.environ.setdefault("SSL_CERT_FILE", str(mac_certificates))

    data_dir = Path(__file__).resolve().parents[1] / "data" / "FashionMNIST"
    return dataloader(FashionMNIST(root=data_dir, train=train, transform=ToTensor(), download=True), batch_size)


def image_loaders(config, *, centered=False):
    """Split only the official training set, after any class filtering."""
    from torch.utils.data import random_split
    from torchvision.transforms import Compose, Normalize

    load = {"mnist": load_mnist, "fashion_mnist": load_fashion_mnist,
            "cifar": load_cifar, "cifar_horses": load_cifar_horses}[config.dataset]
    train = load(config.batch_size).dataset
    test = load(config.batch_size, train=False).dataset
    if centered:
        for dataset in (train, test):
            base = dataset.dataset if isinstance(dataset, Subset) else dataset
            base.transform = Compose([base.transform, Normalize((0.5,), (0.5,))])

    validation = None
    if config.split_seed is not None:
        train, val = random_split(train, [0.9, 0.1], generator=torch.Generator().manual_seed(config.split_seed))
        validation = DataLoader(val, config.batch_size)
    else:
        print("Legacy run uses the full training set. Choose a new name for validation.")
    return dataloader(train, config.batch_size), validation, DataLoader(test, config.batch_size)
