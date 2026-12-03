"""
dataclass for configuration:
- mini-batch size
classes for dataloaders
- gaussian
- gaussian mixtures
- MNIST
- CIFAR

in the classes, we need functions :
- random sample
- getting next (to iterate over the dataset deterministically ?)
"""

from dataclasses import dataclass

@dataclass 
class Configuration:
    mini_batch_size: int = 1