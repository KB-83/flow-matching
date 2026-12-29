import math
from dataclasses import dataclass


@dataclass 
class Configuration:
    device: str = "cpu"

    number_steps:  int = 100
    lr : float = 2e-4
    weight_decay : float = 1e-5
    batch_size: int = 100
    mini_batch_size: int = 1
    input_dim: list[int] | tuple[int, ...] = (1, 28, 28)

    VAE_beta: float = 3.0
    VAE_latent_dim: int = 50

    trunc_plot: int = 100
    experiment_name: str | None = None
    checkpoint_interval: float = 300 

    @property
    def flat_input_dim(self) -> int:
        return math.prod(self.input_dim)

    def __post_init__(self):
        if isinstance(self.input_dim, int):
            self.input_dim = (self.input_dim,)
        else:
            self.input_dim = tuple(self.input_dim)