from time import perf_counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

from .data_loader import Gaussian
from .model import loss_function
from .plot import show_images, load_history


def train_cnf(model, config, dataloader, *, return_pairs=False, use_ot=False, progress_every=0):

    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr =  config.lr,
        weight_decay = config.weight_decay
    )
    mini_batch_size = config.mini_batch_size

    gaussian = Gaussian(config)
    last_pairs = None
    start = perf_counter()

    for step in range(1, config.number_steps + 1):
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

        if progress_every and (step == 1 or step % progress_every == 0 or step == config.number_steps):
            elapsed = perf_counter() - start
            remaining = elapsed * (config.number_steps - step) / step
            print(
                f"Step {step:,}/{config.number_steps:,} | loss {loss.item():.4f} | "
                f"elapsed {elapsed / 60:.1f} min | estimated remaining {remaining / 60:.1f} min",
                flush=True,
            )

    return (model, last_pairs) if return_pairs else model


def train_vae(model, config, dataloader, nll, show_progress=True):
    device = config.device

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr = config.lr,
        weight_decay = config.weight_decay)
    history = {
        "step": [],
        "loss": [],
        "reconstruction": [],
        "kl": [],
        "grad_norm": []
    }
    start_step, history = load_history(config, model, optimizer, history)
    
    model.train()
    batch_size = config.mini_batch_size
    iterator = iter(dataloader)

    start = perf_counter()
    for i in range(start_step, start_step + config.number_steps):
        try:
            x, _ = next(iterator)
            x = x.to(device)

        except StopIteration:
            iterator = iter(dataloader)
            x, _ = next(iterator)
            x = x.to(device)
        
        optimizer.zero_grad()
        x_hat, mu, logvar2 = model(x)

        reconstruction_loss = nll(
            x_hat, x.flatten(1), reduction="sum"
        ) / x.size(0)

        KL_divergence = 0.5 * (
            mu.square() + logvar2.exp() - logvar2 - 1
        ).sum(dim=1).mean()
        
        elbo = reconstruction_loss + config.VAE_beta * KL_divergence

        elbo.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        history["step"].append(i + 1)
        history["loss"].append(elbo.item())
        history["reconstruction"].append(reconstruction_loss.item())
        history["kl"].append(KL_divergence.item())
        history["grad_norm"].append(grad_norm.item())

        if show_progress and (i+1) % 100 == 0:
            end = perf_counter()
            get_mean = lambda x: torch.tensor(x[-100:]).mean()

            print(f"{i+1}-th iteration | time (s) {(end - start):.3f}", end ="")
            for name in ["loss", "reconstruction", "kl", "grad_norm"]:
                print(f" | {name} {get_mean(history[name]):.3f}", end = "")
            print()
            start = end

    end_step = start_step + config.number_steps
    return model, optimizer, history, end_step 


@torch.no_grad()
def sample(model, x0, steps=200):
    x_t = x0
    dt = 1 / steps
    for step in range(steps):
        t = torch.full((len(x_t), 1), step * dt, dtype=x_t.dtype, device=x_t.device)
        x_t = x_t + dt * model(x_t, t)
    return x_t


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
