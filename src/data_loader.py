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
