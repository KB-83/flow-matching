"""
Have a function that takes a dataloader, and configuration parameters and model, 
and trains the model according to VAEs.
"""
import torch
from torch import nn
from model import VAE
from dataloader import *
from plot import show_images

device = ("cuda" if torch.cuda.is_available() else "cpu")
print(device)

def training(model, config, dataloader, nll, show_progress=False):
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr = config.lr,
        weight_decay = config.weight_decay)
    batch_size = config.mini_batch_size
    iterator = iter(dataloader)

    for i in range(config.number_steps):
        try:
            x, _ = next(iterator).to(device)

        except StopIteration:
            iterator = iter(dataloader)
            x, _ = next(iterator).to(device)
        
        optimizer.zero_grad()
        x_hat, mu, logvar2 = model(x)

        reconstruction_loss = torch.stack([nll(x_hat[i], x[i].reshape(-1)) for i in range(batch_size)]).mean()
        KL_divergence = 0.5 * (torch.sum(mu * mu + torch.exp(logvar2) - logvar2 - 1, dim=1).mean())
        elbo = reconstruction_loss + KL_divergence
        elbo.backward()
        optimizer.step()

        if show_progress and (i+1) % 100 == 0:
            print(f"currently at {i+1}-th iteration")
        if show_progress and (i+1) % 500 == 0:
            samples = model.eval().sample(8).reshape(8, *config.input_dim)
            # show_images(torch.cat(x, samples, dim=0))
            show_images(samples)

    return model
