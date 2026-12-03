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

import torch
from abc import ABC, abstractmethod
from dataclasses import dataclass

@dataclass 
class Configuration:
    mini_batch_size: int = 1
    number_steps:  int = 100
    lr : float = 2e-4
    weight_decay : float = 1e-5
    dim: int = 2


class Dataloader(ABC):
    @abstractmethod
    def random_sample(self, n_sample, distinct):
        """
            Returns n_sample random samples from the dataset.
            A parameter controls whether they have to be distinct or not.
        """
        ...

    def next(self, n_sample):
        """
            Only works with discrete distributions (MNIST, CIFAR...).
            Returns the n_sample next samples from the dataset (deterministic iteration)
        """
        ...

class Gaussian(Dataloader):
    def __init__(self, dim, mu, var):
        super().__init__()
        self.dim = dim
        self.mu = mu 
        self.var = var

    def random_sample(self, n_sample, distinct = False):
        # since the gaussian has no atoms, the parameter distinct can be ignored with probability 1
        return self.mu[None, :] + torch.randn((n_sample, self.dim))