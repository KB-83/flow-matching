import torch

import cnf
from dataloader import Configuration, Gaussian, load_mnist
from model import MLP
from plot import show_images


class MNISTSampler:
    def __init__(self, dataset):
        self.dataset = dataset

    def random_sample(self, n_sample):
        indices = torch.randint(len(self.dataset), (n_sample,)).tolist()
        images = [self.dataset[index][0] for index in indices]
        return torch.stack(images).flatten(1)


class MNISTVelocity(MLP):
    def __init__(self, config):
        super().__init__(config)
        self.pixel_rate = torch.nn.Parameter(torch.full((config.flat_input_dim,), -3.0))

    def forward(self, x, t):
        return super().forward(x, t) + self.pixel_rate * x


if __name__ == "__main__":
    config = Configuration(input_dim=(784,), mini_batch_size=64, number_steps=50000)
    target = MNISTSampler(load_mnist())
    print(f"training OT-CNF for {config.number_steps} steps...", flush=True)
    model = cnf.training(MNISTVelocity(config), config, target, use_ot=True)
    noise = Gaussian(config).random_sample(8)
    images = cnf.sample(model.eval(), noise).reshape(8, 1, 28, 28)
    show_images(images)
