
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from dataloader import Configuration, Gaussian
import vae
from model import VAE

import numpy as np
import matplotlib.pyplot as plt

transform = ToTensor()

train_dataset = MNIST(root = './data/MNIST/', train = True, transform=transform, download=True)
val_dataset = MNIST(root = './data/MNIST/', train = False, transform=transform, download=True)

def nll(x, x_hat):
    return ((x - x_hat)**2).sum()
# vae = training_vae(model=VAE(config), config=Configuration(), dataloader=train_loader, nll=nll)
config = Configuration(mini_batch_size=100, number_steps=500)
model = vae.training(model=VAE(config),
                   config=config,
                   dataloader=DataLoader(train_dataset, batch_size=config.mini_batch_size, shuffle=True),
                   nll=nn.functional.binary_cross_entropy)

samples = torch.stack([model.sample().reshape(1, 1, 28, 28) for i in range(8)])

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

show_images(samples)