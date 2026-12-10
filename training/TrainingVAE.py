"""
Have a function that takes a dataloader, and configuration parameters and model, 
and trains the model according to VAEs.
"""
import torch
from torch import nn
from model import VAE
from dataloader import *

def training_vae(model, config, dataloader, nll):
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr = config.lr,
        weight_decay = config.weight_decay)
    batch_size = config.mini_batch_size

    for _ in range(config.number_steps):
        x = dataloader.random_sample(batch_size)
        
        optimizer.zero_grad()
        x_hat, mu, logvar2 = model(x)

        reconstruction_loss = torch.stack([nll(x[i].reshape(-1), x_hat[i]) for i in range(batch_size)]).mean()
        KL_divergence = (0.5 / batch_size) * (torch.sum(mu * mu + torch.exp(logvar2) - logvar2 - 1, dim=1))
        elbo = reconstruction_loss + KL_divergence
        elbo.backward()
        optimizer.step()

    return model
