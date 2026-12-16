import math
from dataclasses import dataclass


@dataclass 
class Configuration:
    mini_batch_size: int = 1
    batch_size: int = 100
    number_steps:  int = 100
    lr : float = 2e-4
    weight_decay : float = 1e-5
    input_dim: list[int] | tuple[int, ...] = (1, 28, 28)
    VAE_latent_dim: int = 50
    device: str = "cpu"
    experiment_name: str | None = None
    trunc_plot: int = 100
    VAE_beta: float = 3.0

    @property
    def flat_input_dim(self) -> int:
        return math.prod(self.input_dim)
