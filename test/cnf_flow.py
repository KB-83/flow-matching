import sys
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Configuration
from src.data_loader import Gaussian
from src.model import MLP
from src.plot import drawField
from src.training import sample, train_cnf


@torch.no_grad()
def visualizeField(times, model, input_data):
    velocities = []
    for index, time in enumerate(times):
        points = input_data[index]
        t = torch.full((len(points), 1), time, dtype=points.dtype, device=points.device)
        velocities.append(model(points, t))
    return torch.stack(velocities)


def train_demo():
    torch.manual_seed(7)
    config = Configuration(input_dim=(2,), mini_batch_size=128, number_steps=500, lr=1e-3)
    source = Gaussian(config)
    target = Gaussian(config, mu=torch.tensor([2., 1.]), std=torch.tensor([1.35, 0.65]))
    model, training_pairs = train_cnf(MLP(config), config, target, return_pairs=True)
    return model.eval(), source, target, training_pairs


def evaluate_training_pairs(model, pairs, times):
    x0, x1 = pairs
    x0, x1 = x0[:32], x1[:32]
    positions = []
    for time in times:
        positions.append((1 - time) * x0 + time * x1)
    points = torch.stack(positions)
    return points, visualizeField(times, model, points)


if __name__ == "__main__":
    model, source, target, training_pairs = train_demo()
    source_points = source.random_sample(300)
    generated_points = sample(model, source_points)
    distributions = (
        ("Source distribution", source_points),
        ("Generated samples", generated_points),
        ("Target distribution", target.random_sample(300)),
    )

    times = (0., 0.5, 1.)
    points, field = evaluate_training_pairs(model, training_pairs, times)
    figure = drawField(field, times, points, distributions=distributions)

    output = Path(__file__).resolve().parents[1] / "experiments" / "cnf-flow.png"
    figure.savefig(output)
