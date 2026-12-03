"""
Have a function that takes a dataloader, and configuration parameters and model, 
and trains the model according to Independent CNF / OT-CNF.
(Independent CNF = OT-CNF with mini-batch size 1)
"""
import torch

def training(model, config, dataloader):
    model.train()
    optimzer = torch.optim.AdamW(
        model.parameters(),
        lr =  config.lr,
        weight_decay = config.weight_decay
    )
    parameters = model.parameters()
    mini_batch_size = config.mini_batch_size

    for _ in range(config.number_steps):
        x0,x1 = dataloader.sample(config.training_batch_size)


    return model