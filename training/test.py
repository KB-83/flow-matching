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

import numpy as np
import matplotlib.pyplot as plt



def load_mnist(train=True):
    mac_certificates = Path("/etc/ssl/cert.pem")
    if sys.platform == "darwin" and ssl.get_default_verify_paths().cafile is None:
        if mac_certificates.is_file():
            os.environ.setdefault("SSL_CERT_FILE", str(mac_certificates))

    data_dir = Path(__file__).resolve().parents[1] / "data" / "MNIST"
    return MNIST(root=data_dir, train=train, transform=ToTensor(), download=True)

def print_image_tensor(image : torch.Tensor):
    plt.imshow(image.detach().cpu().numpy()[0,0,:,:], cmap = 'gray', vmin = 0, vmax = 1)
    plt.axis('off')
    plt.show()

def show_images(images : torch.Tensor, nrow : int = 8):
    """Show a batch of images of shape (n, 1, 28, 28) as a grid with nrow images per row."""
    images = images.detach().cpu().numpy()[:, 0]
    n = images.shape[0]
    ncol = (n + nrow - 1) // nrow
    grid = np.zeros((ncol * 28, nrow * 28))
    for i, im in enumerate(images):
        r, c = divmod(i, nrow)
        grid[r*28:(r+1)*28, c*28:(c+1)*28] = im
    plt.figure(figsize = (nrow, ncol))
    plt.imshow(grid, cmap = 'gray', vmin = 0, vmax = 1)
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    train_dataset = load_mnist()
    config = Configuration(mini_batch_size=100, number_steps=500)
    train_loader = DataLoader(train_dataset, batch_size=config.mini_batch_size, shuffle=True)
    model = vae.training(VAE(config), config, train_loader, nn.functional.binary_cross_entropy)
    samples = model.eval().sample(8).reshape(8, *config.input_dim)
    show_images(samples)
