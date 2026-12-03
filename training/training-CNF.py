"""
Have a function that takes a dataloader, and configuration parameters and model, 
and trains the model according to Independent CNF / OT-CNF.
(Independent CNF = OT-CNF with mini-batch size 1)
"""
import torch
from torch import nn
from model import MLP
from dataloader import Gaussian, Configuration

def loss_function(predicted_v, target_v):
    #  Look at the paper and finish this function
    return torch.mean((predicted_v - target_v)**2)

def training(model, config, dataloader):
    model.train()
    optimzer = torch.optim.AdamW(
        model.parameters(),
        lr =  config.lr,
        weight_decay = config.weight_decay
    )
    parameters = model.parameters()
    mini_batch_size = config.mini_batch_size

    gaussian = Gaussian(config.dim, torch.zeros(config.dim), 1)

    for _ in range(config.number_steps):
        x0 = gaussian.random_sample(mini_batch_size)
        x1 = dataloader.random_sample(mini_batch_size)
        t = torch.rand(mini_batch_size, 1)
        x_t = (1-t) * x0 + t * x1 # add coupling
        target_v = x1 - x0

        optimzer.zero_grad()
        predicted_v = model(x_t, t)
        loss =  loss_function(predicted_v, target_v)
        loss.backward()
        optimzer.step()

    return model

config = Configuration()
training(MLP(config.dim), config, Gaussian(config.dim, torch.zeros(config.dim), 2))