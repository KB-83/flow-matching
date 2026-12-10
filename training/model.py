"""Models for CNF and VAE"""

import torch
import math
import torch.nn as nn

class TimeEmbedding(nn.Module):
    def __init__(self, dim : int, max_freq : float = 1000.):
        super(TimeEmbedding, self).__init__()
        self.dim = dim
        self.freq = torch.exp(torch.linspace(0, math.log(max_freq), dim // 2))[None]
        self.mlp = nn.Sequential(nn.Linear(dim, dim),
                                 nn.ReLU(),
                                 nn.Linear(dim, dim))

    def forward(self, t : torch.Tensor):
        sin = torch.sin(self.freq * t[:, None])
        cos = torch.cos(self.freq * t[:, None])
        features = torch.cat([sin, cos], dim=1)
        return self.mlp(features)

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.emb = TimeEmbedding(config.flat_input_dim)
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(config.flat_input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, config.flat_input_dim)
        )

    def forward(self, x, t):
        t = t.reshape(-1)
        time_embed = self.emb(t)
        return self.net(x + time_embed)

class VAE(nn.Module):
    def __init__(self, config):
        super(VAE, self).__init__()
        self.device = config.device
        self.latent_dim = config.VAE_latent_dim
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(config.flat_input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(256, self.latent_dim)
        self.fc_logvar2 = nn.Linear(256, self.latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, config.flat_input_dim),
            nn.Sigmoid()
        )

    def encode(self, x):
        x = self.encoder(x)
        return self.fc_mu(x), self.fc_logvar2(x)

    def decode(self, z):
        return self.decoder(z)

    def reparametrize(self, mu, logvar2):
        epsilon = torch.randn_like(mu, device=self.device)
        return mu + epsilon * torch.exp(0.5 * logvar2)

    def forward(self, x):
        mu, logvar2 = self.encode(x)
        z = self.reparametrize(mu, logvar2)
        reconstruction = self.decode(z)
        return reconstruction, mu, logvar2

    @torch.no_grad()
    def sample(self, n : int = 1):
        z = torch.randn((n, self.latent_dim), device=self.device)
        return self.decode(z)