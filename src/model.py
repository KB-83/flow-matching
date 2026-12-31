"""Models for CNF and VAE"""

import torch
import math
from collections import OrderedDict
import torch.nn as nn

class TimeEmbedding(nn.Module):
    def __init__(self, dim : int, max_freq : float = 1000.):
        super(TimeEmbedding, self).__init__()
        self.dim = dim
        frequencies = torch.exp(torch.linspace(0, math.log(max_freq), dim // 2))[None]
        self.register_buffer("freq", frequencies, persistent=False)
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

def load_mlp_vae(config, size):
    # scaling is bad for medium and big
    hyperparameters = {"small":  (512, 3, 256, 2),
                       "medium": (1024, 4, 512, 3),
                       "big":    (2048, 10, 256, 6)}
    enc_layer_sz, enc_nb_layers, dec_layer_sz, dec_nb_layers = hyperparameters[size]
    encoder = nn.Sequential(
        nn.Flatten(),
        nn.Linear(config.flat_input_dim, enc_layer_sz),
        nn.SiLU(),
        nn.Sequential(OrderedDict([(str(i), nn.Sequential(nn.Linear(enc_layer_sz, enc_layer_sz), nn.SiLU())) for i in range(enc_nb_layers-1)]))
    )
    fc_mu = nn.Linear(enc_layer_sz, config.VAE_latent_dim)
    fc_logvar2 = nn.Linear(enc_layer_sz, config.VAE_latent_dim)
    decoder = nn.Sequential(
        nn.Linear(config.VAE_latent_dim, dec_layer_sz),
        nn.SiLU(),
        nn.Sequential(OrderedDict([(str(i), nn.Sequential(nn.Linear(dec_layer_sz, dec_layer_sz), nn.SiLU())) for i in range(dec_nb_layers-1)])),
        nn.Linear(dec_layer_sz, config.flat_input_dim),
        nn.Sigmoid()
    )
    return VAE(config, encoder, decoder, fc_mu, fc_logvar2)

def load_cnn_vae(config, size):
    channels = {
        "small": (32, 64, 128),
        "medium": (64, 128, 256),
        "big": (128, 256, 512),
    }
    if size not in channels:
        raise ValueError(f"Unknown CNN size: {size}")
    inputs, height, width = config.input_dim
    encoder_layers = []
    decoder_blocks = []
    for outputs in channels[size]:
        encoder_layers.extend([
            nn.Conv2d(inputs, outputs, 4, stride=2, padding=1),
            nn.GroupNorm(8, outputs),
            nn.SiLU(),
        ])
        # Restore odd dimensions, e.g. 3 -> 7 for MNIST.
        block = [nn.ConvTranspose2d(
            outputs, inputs, 4, stride=2, padding=1,
            output_padding=(height % 2, width % 2),
        )]
        if decoder_blocks:
            block.extend([nn.GroupNorm(8, inputs), nn.SiLU()])
        decoder_blocks.append(nn.Sequential(*block))
        inputs, height, width = outputs, height // 2, width // 2

    features = inputs * height * width
    latent = config.VAE_latent_dim
    encoder = nn.Sequential(*encoder_layers, nn.Flatten())
    decoder = nn.Sequential(
        nn.Linear(latent, features),
        nn.Unflatten(1, (inputs, height, width)),
        *reversed(decoder_blocks),
        nn.Sigmoid(),
        nn.Flatten(),
    )
    return VAE(config, encoder, decoder, nn.Linear(features, latent), nn.Linear(features, latent))


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, *, time_after_norm=False):
        super(ResBlock, self).__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.emb_dim = emb_dim

        self.time_after_norm = time_after_norm
        self.activation = nn.SiLU() if time_after_norm else nn.ReLU()
        self.conv2d1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2d2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.gn1 = nn.GroupNorm(8, in_ch)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.lin = nn.Linear(emb_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x : torch.Tensor, emb : torch.Tensor):
        h = self.conv2d1(self.activation(self.gn1(x)))
        time_bias = self.lin(emb)[:, :, None, None]
        h = self.gn2(h) + time_bias if self.time_after_norm else self.gn2(h + time_bias)
        return self.conv2d2(self.activation(h)) + self.skip(x)


class SpatialAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, num_heads=4, batch_first=True)

    def forward(self, x):
        tokens = x.flatten(2).transpose(1, 2)
        normalized = self.norm(tokens)
        context, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        return (tokens + context).transpose(1, 2).reshape_as(x)

class UNet(nn.Module):
    def __init__(self, ch: int = 32, emb_dim: int = 128, image_channels: int = 1, *, attention=False, time_after_norm=False):
        super(UNet, self).__init__()
        self.time_emb = TimeEmbedding(emb_dim)
        self.conv_in = nn.Conv2d(image_channels, ch, 3, padding = 1)

        self.enc1 = ResBlock(ch, ch, emb_dim, time_after_norm=time_after_norm)
        self.down1 = nn.Conv2d(ch, ch, 3, stride = 2, padding = 1)
        self.enc2 = ResBlock(ch, 2 * ch, emb_dim, time_after_norm=time_after_norm)
        self.down2 = nn.Conv2d(2 * ch, 2 * ch, 3, stride = 2, padding = 1)

        self.mid = ResBlock(2 * ch, 2 * ch, emb_dim, time_after_norm=time_after_norm)
        self.attention = SpatialAttention(2 * ch) if attention else nn.Identity()

        self.up2 = nn.Sequential(nn.Upsample(scale_factor = 2), nn.Conv2d(2 * ch, 2 * ch, 3, padding = 1))
        self.dec2 = ResBlock(4 * ch, 2 * ch, emb_dim, time_after_norm=time_after_norm)
        self.up1 = nn.Sequential(nn.Upsample(scale_factor = 2), nn.Conv2d(2 * ch, ch, 3, padding = 1))
        self.dec1 = ResBlock(2 * ch, ch, emb_dim, time_after_norm=time_after_norm)

        self.conv_out = nn.Sequential(nn.GroupNorm(8, ch), nn.ReLU(), nn.Conv2d(ch, image_channels, 3, padding = 1))

    def forward(self, x : torch.Tensor, t : torch.Tensor):
        emb = self.time_emb(t.flatten())
        x = self.conv_in(x)

        h1 = self.enc1(x, emb)
        h2 = self.enc2(self.down1(h1), emb)
        mid = self.attention(self.mid(self.down2(h2), emb))

        up2 = self.up2(mid)
        dec2 = self.dec2(torch.cat([up2, h2], dim=1), emb)

        up1 = self.up1(dec2)
        dec1 = self.dec1(torch.cat([up1, h1], dim=1), emb)
        output = self.conv_out(dec1)
        return output


class ImageVelocity(UNet):
    def __init__(self, config):
        super().__init__(ch=16 if config.input_dim[0] == 1 else 32, emb_dim=64,
                         image_channels=config.input_dim[0], time_after_norm=True)
        self.shape = config.input_dim

    def forward(self, x, t):
        return super().forward(x.reshape(-1, *self.shape), t).flatten(1) - x


class MNISTVelocity(MLP):
    def __init__(self, config):
        super().__init__(config)
        self.pixel_rate = torch.nn.Parameter(torch.full((config.flat_input_dim,), -3.0))

    def forward(self, x, t):
        return super().forward(x, t) + self.pixel_rate * x


class CIFARVelocity(UNet):
    def __init__(self, *, emb_dim=128, attention=False, time_after_norm=False):
        super().__init__(emb_dim=emb_dim, image_channels=3, attention=attention, time_after_norm=time_after_norm)

    def forward(self, x, t):
        image = x.reshape(x.shape[0], 3, 32, 32)
        return super().forward(image, t).flatten(1)


class CIFARHorseVelocity(CIFARVelocity):
    def __init__(self):
        super().__init__(emb_dim=64, attention=True, time_after_norm=True)
        self.pixel_rate = nn.Parameter(torch.full((3 * 32 * 32,), -3.0))

    def forward(self, x, t):
        return super().forward(x, t) + self.pixel_rate * x


def loss_function(predicted_v, target_v):
    return torch.mean((predicted_v - target_v)**2)
