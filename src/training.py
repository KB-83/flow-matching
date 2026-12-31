from itertools import islice
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

from .model import loss_function
from .plot import *


def cnf_loss(model, batch, device, use_ot):
    # Synthetic batches contain only points. Image loaders also return labels.
    x1 = batch if torch.is_tensor(batch) else batch[0]
    x1 = x1.flatten(1).to(device)
    x0 = torch.randn_like(x1) # we sample from the gaussian distribution
    if use_ot:
        plan = ot_plan(x0, x1)
        x1 = x1[plan.argmax(dim=1).to(device)]
    t = torch.rand(x1.size(0), 1, device=device, dtype=x1.dtype)
    x_t = (1-t) * x0 + t * x1
    target_v = x1 - x0

    return loss_function(model(x_t, t), target_v), x0, x1


@torch.no_grad()
def evaluate_cnf(model, loader, use_ot=True, max_batches=None):
    """Reuse the same noise and times for comparable validation losses."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    total, count = 0.0, 0
    with torch.random.fork_rng(devices=[] if device.type == "cpu" else [device], device_type=device.type):
        torch.manual_seed(42)
        for x, _ in islice(loader, max_batches):
            loss, _, _ = cnf_loss(model, x, device, use_ot)
            total += loss.item() * len(x)
            count += len(x)
    model.train(was_training)
    return total / count


def train_cnf(model, config, dataloader, *, validation=None, return_pairs=False, use_ot=False, progress_every=1000, max_seconds=None):

    device = config.device
    model.to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr =  config.lr,
        weight_decay = config.weight_decay
    )
    history = {
        "step": [], # maybe not necessary ?
        "loss": [],
        "grad_norm": []
    }
    start_step, history = load_history(config, model, optimizer, history)

    if validation is not None and "val_loss" not in history:
        history["val_loss"] = [np.nan] * len(history["step"])
    last_pairs = None
    start, last_checkpoint = [perf_counter()] * 2

    iterator = iter(dataloader)
    config.nb_steps += start_step
    for step in range(start_step + 1, config.nb_steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(dataloader)
            batch = next(iterator)

        optimizer.zero_grad()
        loss, x0, x1 = cnf_loss(model, batch, device, use_ot)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
        optimizer.step()
        last_pairs = (x0, x1)

        history["step"].append(step)
        history["loss"].append(loss.item())
        history["grad_norm"].append(grad_norm.item())
        elapsed = perf_counter() - start
        time_limit_reached = max_seconds is not None and elapsed >= max_seconds
        if validation is not None:
            check = step == 1 or step % 250 == 0 or step == config.nb_steps or time_limit_reached
            val_loss = evaluate_cnf(model, validation, use_ot, max_batches=4) if check else np.nan
            history["val_loss"].append(val_loss)
        if progress_every and (step == 1 or step % progress_every == 0 or step == config.nb_steps or time_limit_reached):
            remaining = elapsed * (config.nb_steps - step) / (step - start_step)
            if max_seconds is not None:
                remaining = min(remaining, max(0, max_seconds - elapsed))
            print(
                f"Step {step:,}/{config.nb_steps:,} | loss {loss.item():.4f} | "
                f"elapsed {elapsed / 60:.1f} min | estimated remaining {remaining / 60:.1f} min",
                flush=True,
            )
        if time_limit_reached:
            print(f"Training time limit reached at step {step:,}. Generating samples next.", flush=True)
            break

        if perf_counter() - last_checkpoint >= config.checkpoint_interval:
            save_checkpoint(history, config, model, optimizer, step)
            last_checkpoint = perf_counter()

    end_step = history["step"][-1] if history["step"] else start_step
    if end_step > start_step:
        save_checkpoint(history, config, model, optimizer, end_step)
    return (model, last_pairs) if return_pairs else (model, optimizer, history, end_step)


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

    prec_t, begin_t, last_checkpoint = [perf_counter()] * 3

    iterator = iter(dataloader)
    config.nb_steps += start_step
    for step in range(start_step + 1, config.nb_steps + 1):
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

        warmup_step = 1000
        beta_warmup = config.VAE_beta * min(1.0, step / warmup_step) # warm_up
        elbo = reconstruction_loss + beta_warmup * KL_divergence

        elbo.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
        optimizer.step()

        history["step"].append(step)
        history["loss"].append(elbo.item())
        history["reconstruction"].append(reconstruction_loss.item())
        history["kl"].append(KL_divergence.item())
        history["grad_norm"].append(grad_norm.item())

        if show_progress and step % 100 == 0:
            cur_t = perf_counter()
            get_mean = lambda x: torch.tensor(x[-100:]).mean()

            print(f"{step}-th iteration | time (s) {(cur_t - prec_t):.3f}", end ="")
            for name in ["loss", "reconstruction", "kl", "grad_norm"]:
                print(f" | {name} {get_mean(history[name]):.3f}", end = "")
            print(f" | elapsed {(cur_t - begin_t) / 60:.1f} min")
            prec_t = cur_t

        if perf_counter() - last_checkpoint >= config.checkpoint_interval:
            save_checkpoint(history, config, model, optimizer, step)
            last_checkpoint = perf_counter()

    end_step = history["step"][-1] if history["step"] else start_step
    if end_step > start_step:
        save_checkpoint(history, config, model, optimizer, end_step)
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
