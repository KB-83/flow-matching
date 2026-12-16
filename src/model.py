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
    def __init__(self, config, encoder, decoder, fc_mu, fc_logvar2):
        super().__init__()
        self.device = config.device
        self.latent_dim = config.VAE_latent_dim
        self.encoder = encoder 
        self.decoder = decoder 
        self.fc_mu = fc_mu
        self.fc_logvar2 = fc_logvar2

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

def load_mlp_vae(config):
    encoder = nn.Sequential(
        nn.Flatten(),
        nn.Linear(config.flat_input_dim, 512),
        nn.ReLU(),
        nn.Linear(512, 1024),
        nn.ReLU(),
        nn.Linear(1024, 512),
        nn.ReLU(),
        nn.Linear(512, 256),
        nn.ReLU(),
    )
    fc_mu = nn.Linear(256, config.VAE_latent_dim)
    fc_logvar2 = nn.Linear(256, config.VAE_latent_dim)
    decoder = nn.Sequential(
        nn.Linear(config.VAE_latent_dim, 256),
        nn.ReLU(),
        nn.Linear(256, 512),
        nn.ReLU(),
        nn.Linear(512, 1024),
        nn.ReLU(),
        nn.Linear(1024, 512),
        nn.ReLU(),
        nn.Linear(512, config.flat_input_dim),
        nn.Sigmoid()
    )
    return VAE(config, encoder, decoder, fc_mu, fc_logvar2)

class ResBlock(nn.Module):
    def __init__(self, in_ch : int, out_ch : int, emb_dim : int):
        super(ResBlock, self).__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.emb_dim = emb_dim

        self.relu = nn.ReLU()
        self.conv2d1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2d2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.gn1 = nn.GroupNorm(8, in_ch)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.lin = nn.Linear(emb_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x : torch.Tensor, emb : torch.Tensor):
        h = self.conv2d1(self.relu(self.gn1(x)))
        h = h + self.lin(emb)[:,:, None, None]
        h = self.conv2d2(self.relu(self.gn2(h)))
        return h + self.skip(x)

class UNet(nn.Module):
    def __init__(self, ch : int = 32, emb_dim : int = 128, image_channels : int = 1):
        super(UNet, self).__init__()
        self.time_emb = TimeEmbedding(emb_dim)
        self.conv_in = nn.Conv2d(image_channels, ch, 3, padding = 1)

        self.enc1 = ResBlock(ch, ch, emb_dim)                                     # 28 x 28
        self.down1 = nn.Conv2d(ch, ch, 3, stride = 2, padding = 1)                # 28 -> 14
        self.enc2 = ResBlock(ch, 2 * ch, emb_dim)                                 # 14 x 14
        self.down2 = nn.Conv2d(2 * ch, 2 * ch, 3, stride = 2, padding = 1)        # 14 -> 7

        self.mid = ResBlock(2 * ch, 2 * ch, emb_dim)                              # 7 x 7

        self.up2 = nn.Sequential(nn.Upsample(scale_factor = 2), nn.Conv2d(2 * ch, 2 * ch, 3, padding = 1))   # 7 -> 14
        self.dec2 = ResBlock(4 * ch, 2 * ch, emb_dim)                             # 14 x 14
        self.up1 = nn.Sequential(nn.Upsample(scale_factor = 2), nn.Conv2d(2 * ch, ch, 3, padding = 1))       # 14 -> 28
        self.dec1 = ResBlock(2 * ch, ch, emb_dim)                                 # 28 x 28

        self.conv_out = nn.Sequential(nn.GroupNorm(8, ch), nn.ReLU(), nn.Conv2d(ch, image_channels, 3, padding = 1))

    def forward(self, x : torch.Tensor, t : torch.Tensor):
        emb = self.time_emb(t.flatten())
        x = self.conv_in(x)

        h1 = self.enc1(x, emb)
        h2 = self.enc2(self.down1(h1), emb)
        mid = self.mid(self.down2(h2), emb)

        up2 = self.up2(mid)
        dec2 = self.dec2(torch.cat([up2, h2], dim=1), emb)

        up1 = self.up1(dec2)
        dec1 = self.dec1(torch.cat([up1, h1], dim=1), emb)
        output = self.conv_out(dec1)
        return output


class MNISTVelocity(MLP):
    def __init__(self, config):
        super().__init__(config)
        self.pixel_rate = torch.nn.Parameter(torch.full((config.flat_input_dim,), -3.0))

    def forward(self, x, t):
        return super().forward(x, t) + self.pixel_rate * x


class CIFARVelocity(UNet):
    def __init__(self):
        super().__init__(image_channels=3)

    def forward(self, x, t):
        image = x.reshape(x.shape[0], 3, 32, 32)
        return super().forward(image, t).flatten(1)


def loss_function(predicted_v, target_v):
    return torch.mean((predicted_v - target_v)**2)
