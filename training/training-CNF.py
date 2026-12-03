"""
Have a function that takes a dataloader, and configuration parameters and model, 
and trains the model according to Independent CNF / OT-CNF.
(Independent CNF = OT-CNF with mini-batch size 1)
"""

def training(model, config, dataloader):
    ...
    mini_batch_size = config.mini_batch_size
    return model