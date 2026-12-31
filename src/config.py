import math
from dataclasses import dataclass


@dataclass 
class Config:
    device: str = "cpu"

    nb_steps:  int = 200
    lr : float = 2e-4
    weight_decay : float = 1e-5
    batch_size: int = 100
    input_dim: list[int] | tuple[int, ...] = (1, 28, 28)

    model_size: str = "small"
    architecture: str = "mlp"  # Legacy VAE checkpoints used the MLP.
    dataset: str = "mnist"

    VAE_beta: float = 1.0
    VAE_latent_dim: int = 50

    trunc_plot: int = 100               # truncates the first points of curves
    experiment_name: str | None = None  # fill in to save results
    checkpoint_interval: float = 60     # number of seconds between each checkpoint 

    @property
    def flat_input_dim(self) -> int:
        return math.prod(self.input_dim)

    def __post_init__(self):
        if isinstance(self.input_dim, int):
            self.input_dim = (self.input_dim,)
        else:
            self.input_dim = tuple(self.input_dim)


@dataclass
class CNFConfig(Config):
    split_seed: int | None = None
