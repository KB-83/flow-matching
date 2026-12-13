"""
Have a function that takes a dataloader, and configuration parameters and model, 
and trains the model according to Independent CNF / OT-CNF.
(Independent CNF = OT-CNF with mini-batch size 1)
"""
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
import torch
from dataloader import Configuration, Gaussian
from model import MLP

def loss_function(predicted_v, target_v):
    return torch.mean((predicted_v - target_v)**2)

def training(model, config, dataloader, *, return_pairs=False, use_ot=False):

    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr =  config.lr,
        weight_decay = config.weight_decay
    )
    mini_batch_size = config.mini_batch_size

    gaussian = Gaussian(config)
    last_pairs = None

    for _ in range(config.number_steps):
        x0 = gaussian.random_sample(mini_batch_size)
        x1 = dataloader.random_sample(mini_batch_size)
        if use_ot:
            plan = ot_plan(x0, x1)
            x1 = x1[plan.argmax(dim=1)]
        t = torch.rand(mini_batch_size, 1)
        x_t = (1-t) * x0 + t * x1
        target_v = x1 - x0

        optimizer.zero_grad()
        predicted_v = model(x_t, t)
        loss = loss_function(predicted_v, target_v)
        loss.backward()
        optimizer.step()
        last_pairs = (x0, x1)

    return (model, last_pairs) if return_pairs else model


@torch.no_grad()
def sample(model, x0, steps=200):
    x_t = x0
    dt = 1 / steps
    for step in range(steps):
        t = torch.full((len(x_t), 1), step * dt, dtype=x_t.dtype, device=x_t.device)
        x_t = x_t + dt * model(x_t, t)
    return x_t


@torch.no_grad()
def visualizeField(times, model, input_data):
    velocities = []
    for index, time in enumerate(times):
        points = input_data[index]
        t = torch.full((len(points), 1), time, dtype=points.dtype, device=points.device)
        velocities.append(model(points, t))
    return torch.stack(velocities)


def drawField(field, times, input_data, *, distributions=()):
    import matplotlib.pyplot as plt

    panel_count = len(distributions) + len(times)
    columns = min(3, panel_count)
    rows = (panel_count + columns - 1) // columns
    figure, axes = plt.subplots(
        rows, columns, figsize=(3.4 * columns, 3 * rows),
        squeeze=False, sharex=True, sharey=True, layout="constrained",
    )
    axes = axes.flatten()
    for index, (title, points) in enumerate(distributions):
        ax = axes[index]
        ax.scatter(points[:, 0], points[:, 1], s=10, alpha=0.5)
        ax.set_title(title)

    for index, time in enumerate(times):
        ax = axes[len(distributions) + index]
        points = input_data[index]
        velocity = field[index]
        ax.quiver(
            points[:, 0], points[:, 1], velocity[:, 0], velocity[:, 1],
            angles="xy", scale_units="xy", scale=6,
        )
        ax.set_title(f"Predicted velocity at t = {time:g}")


    return figure


def train_demo():
    torch.manual_seed(7)
    config = Configuration(input_dim=(2,), mini_batch_size=128, number_steps=500, lr=1e-3)
    source = Gaussian(config)
    target = Gaussian(config, mu=torch.tensor([2., 1.]), std=torch.tensor([1.35, 0.65]))
    model, training_pairs = training(MLP(config), config, target, return_pairs=True)
    return model.eval(), source, target, training_pairs


def evaluate_training_pairs(model, pairs, times):
    x0, x1 = pairs
    x0, x1 = x0[:32], x1[:32]
    positions = []
    for time in times:
        positions.append((1 - time) * x0 + time * x1)
    points = torch.stack(positions)
    return points, visualizeField(times, model, points)

    

def ot_plan(source, target, *, method="exact", reg=1.0):
    source_rows = source.detach().flatten(1).cpu().double().numpy()
    target_rows = target.detach().flatten(1).cpu().double().numpy()
    cost = cdist(source_rows, target_rows, metric="sqeuclidean")
    mass = 1 / len(source)

    if method == "exact":
        rows, columns = linear_sum_assignment(cost)
        plan = torch.zeros(cost.shape, dtype=torch.float64)
        plan[rows, columns] = mass
        return plan

    log_plan = -cost / reg
    log_mass = np.log(mass)
    for _ in range(100):
        log_plan += log_mass - logsumexp(log_plan, axis=1, keepdims=True)
        log_plan += log_mass - logsumexp(log_plan, axis=0, keepdims=True)

    return torch.from_numpy(np.exp(log_plan))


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

    output = Path("cnf-flow.png")
    figure.savefig(output)
