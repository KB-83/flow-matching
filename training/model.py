"""Model to learn the CNF"""

import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self,dim = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, dim)
        )

    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim = 1))