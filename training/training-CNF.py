"""
Have a function that takes a dataloader, and configuration parameters and model, 
and trains the model according to Independent CNF / OT-CNF.
(Independent CNF = OT-CNF with mini-batch size 1)
"""
import torch

from training.dataloader import Gaussian

def training(model, config, dataloader):
    model.train()
    optimzer = torch.optim.AdamW(
        model.parameters(),
        lr =  config.lr,
        weight_decay = config.weight_decay
    )
    parameters = model.parameters()
    mini_batch_size = config.mini_batch_size

    gaussian = Gaussian(config.dim, 0, 1)
    for _ in range(config.number_steps):
        x0 = gaussian.random_sample(mini_batch_size)
        x1 = dataloader.sample(config.mini_batch_size)
        # t = 
        x_t = (1-t) * x0 + t * x1


    return model