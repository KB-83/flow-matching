"""
Have a function that takes a dataloader, and configuration parameters and model, 
and trains the model according to Independent CNF / OT-CNF.
(Independent CNF = OT-CNF with mini-batch size 1)
"""
import torch
from torch import nn
from model import MLP
from dataloader import *

def loss_function(predicted_v, target_v):
    #  Look at the paper and finish this function
    return torch.mean((predicted_v - target_v)**2)

def training_cnf(model, config, dataloader):
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr =  config.lr,
        weight_decay = config.weight_decay
    )
    mini_batch_size = config.mini_batch_size

    gaussian = Gaussian(config)

    for _ in range(config.number_steps):
        x0 = gaussian.random_sample(mini_batch_size)
        x1 = dataloader.random_sample(mini_batch_size)
        t = torch.rand(mini_batch_size, 1)
        x_t = (1-t) * x0 + t * x1 # add coupling
        target_v = x1 - x0

        optimizer.zero_grad()
        predicted_v = model(x_t, t)
        loss = loss_function(predicted_v, target_v)
        loss.backward()
        optimizer.step()

    return model

config = Configuration()
training(MLP(config), config, Gaussian(config, std=2))