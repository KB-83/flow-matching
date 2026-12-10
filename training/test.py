import os
import ssl
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from dataloader import Configuration
import vae
from model import VAE
from plot import show_images

import numpy as np
import matplotlib.pyplot as plt

def load_mnist(train=True):
    mac_certificates = Path("/etc/ssl/cert.pem")
    if sys.platform == "darwin" and ssl.get_default_verify_paths().cafile is None:
        if mac_certificates.is_file():
            os.environ.setdefault("SSL_CERT_FILE", str(mac_certificates))

    data_dir = Path(__file__).resolve().parents[1] / "data" / "MNIST"
    return MNIST(root=data_dir, train=train, transform=ToTensor(), download=True)

if __name__ == "__main__":
    train_dataset = load_mnist()
    config = Configuration(mini_batch_size=40, number_steps=5000)
    train_loader = DataLoader(train_dataset, batch_size=config.mini_batch_size, shuffle=True)
    model = vae.training(VAE(config), config, train_loader, nn.functional.binary_cross_entropy, show_samples=True)
    samples = model.eval().sample(8).reshape(8, *config.input_dim)
    show_images(samples)
