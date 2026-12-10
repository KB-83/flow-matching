
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from dataloader import Configuration, Gaussian
import vae
from plot import show_images
from model import VAE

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

samples = model.sample(8).reshape(-1, 1, 28, 28)

show_images(samples)