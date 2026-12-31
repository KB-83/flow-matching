"""Draw images, image grids, and CNF velocity fields, save models and training history."""

import json
from dataclasses import asdict
import pandas as pd 
import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path
from src.config import Config, CNFConfig

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"

def print_image_tensor(image : torch.Tensor):
    """Display one CHW image, or the first image in an NCHW batch."""
    image = image.detach().cpu()
    if image.ndim == 4:
        image = image[0]

    if image.shape[0] == 1:
        plt.imshow(image[0].numpy(), cmap='gray', vmin=0, vmax=1)
    else:
        plt.imshow(image.permute(1, 2, 0).numpy())
    plt.axis('off')
    plt.show()


def show_images(images: torch.Tensor, config = None, name = None, nrow = 8, show = True, row_labels=()):
    """Show a grayscale or RGB batch with nrow images per row."""
    images = images.detach().cpu().permute(0, 2, 3, 1).numpy()
    n, height, width, channels = images.shape
    rows = (n + nrow - 1) // nrow
    grid = np.zeros((rows * height, nrow * width, channels))
    for i, image in enumerate(images):
        row, column = divmod(i, nrow)
        grid[row*height:(row+1)*height, column*width:(column+1)*width] = image

    fig, ax = plt.subplots(figsize=(nrow, rows))
    if channels == 1:
        ax.imshow(grid[:, :, 0], cmap="gray", vmin=0, vmax=1)
    else:
        ax.imshow(grid.clip(0, 1))
    ax.axis("off")
    for i, label in enumerate(row_labels):
        ax.text(-0.02, 1 - (i + 0.5) / rows, label, transform=ax.transAxes, ha="right", va="center")
    if name is not None:
        ax.set_title(name)

    if config is not None and config.experiment_name is not None:
        assert name is not None 
        save_path = RESULTS_DIR / config.experiment_name / f"{name}.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0
        )
    if show:
        plt.show()


@torch.no_grad()
def nearest_images(samples, train, test, config, *, centered=False):
    """Compare generated and test images with their closest training images."""
    from torch.utils.data import DataLoader

    def pixels(x):
        return (x + 1) / 2 if centered else x

    generated = samples.detach().cpu().clamp(0, 1)
    real, _ = next(iter(DataLoader(test.dataset, len(generated))))
    queries = torch.cat([generated, pixels(real)])
    closest = torch.empty_like(queries)
    best = torch.full((len(queries),), torch.inf)
    for images, _ in DataLoader(train.dataset, 512):
        images = pixels(images)
        distance, index = torch.cdist(queries.flatten(1), images.flatten(1)).min(1)
        better = distance < best
        best[better] = distance[better]
        closest[better] = images[index[better]]

    generated_rmse, test_rmse = (queries - closest).flatten(1).square().mean(1).sqrt().chunk(2)
    scores = pd.DataFrame({"generated": generated_rmse, "test": test_rmse})
    print("Mean nearest-training RMSE:", scores.mean().to_dict())
    if config.experiment_name:
        scores.to_csv(RESULTS_DIR / config.experiment_name / "neighbors.csv", index=False)
    generated_nn, real_nn = closest.chunk(2)
    grid = torch.cat([generated[:8], generated_nn[:8], pixels(real[:8]), real_nn[:8]])
    show_images(grid, config, "Neighbors", show=config.experiment_name is None,
                row_labels=("Generated", "Closest train", "Real test", "Closest train"))


def drawField(field, times, input_data, *, distributions=()):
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

def load_config(config: Config) -> Config:
    if config.experiment_name is None:
        return config

    config_path = RESULTS_DIR / config.experiment_name / "config.json"

    if not config_path.is_file():
        return config

    with open(config_path) as f:
        saved = json.load(f)
    # Early CNF checkpoints stored the batch size separately and omitted the dataset.
    if isinstance(config, CNFConfig):
        saved.pop("ema", None)  # Ignore the retired option in older runs.
        if "mini_batch_size" in saved:
            saved["batch_size"] = saved.pop("mini_batch_size")
        saved.setdefault("dataset", config.dataset)
    saved_config = type(config)(**saved)

    print("Loaded hyperparameters from the last run!")
    # Parameters that can change between runs
    saved_config.nb_steps = config.nb_steps
    saved_config.device = config.device
    saved_config.experiment_name = config.experiment_name

    return saved_config

def save_checkpoint(history, config, model, optimizer, step, show=False):
    save = (config.experiment_name != None)

    excluded = ["time", "step", "steps", "epoch"]
    keys = [key for key in history.keys() if key not in excluded + ["val_loss"]]
    n_metrics = len(keys)
    ncols = min(2, n_metrics)
    nrows = (n_metrics + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(6 * ncols, 4 * nrows),
        squeeze=False
    )

    df = pd.DataFrame(history)
    trunc = config.trunc_plot if len(df) > config.trunc_plot else 0
    for ax, metric in zip(
        axes.flatten(),
        keys
    ):
        ax.plot(df["step"][trunc:], df[metric][trunc:], alpha=0.2, label="Raw")

        ax.plot(
            df["step"][trunc:],
            df[metric][trunc:].rolling(window=100, min_periods=1).mean(),
            label="Moving average"
        )
        if metric == "loss" and "val_loss" in df:
            val = df.dropna(subset=["val_loss"])
            ax.plot(val["step"], val["val_loss"], ".-", label="Validation")
        ax.legend()
        ax.set_title(metric)
        ax.set_xlabel("Training step")
        ax.set_ylabel(metric)
        ax.grid(alpha=0.2)
    for ax in axes.flatten()[n_metrics:]:
        ax.remove()
    fig.tight_layout()

    if save:
        print(f'Saved checkpoint at step {step}!')
        save_dir = RESULTS_DIR / config.experiment_name
        save_dir.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame(history)
        df.to_csv(save_dir / "history.csv", index=False)

        with open(save_dir / "config.json", "w") as f:
            json.dump(asdict(config), f, indent=4)
        if fig != None:
            fig.savefig(save_dir / "curves.png", dpi=300)
        torch.save({
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }, save_dir / "checkpoint.pt")

    if show:
        plt.show()
    plt.close(fig)

def plot_history(history, config, model, optimizer, step):
    save_checkpoint(history, config, model, optimizer, step, show=True)

def load_history(config, model, optimizer, history):
    # returns starting step 

    if config.experiment_name == None:
        return 0, history
    save_dir = RESULTS_DIR / config.experiment_name
    history_path = save_dir / "history.csv"
    checkpoint_path = save_dir / "checkpoint.pt"
    if not history_path.is_file() or not checkpoint_path.is_file():
        return 0, history
    
    history = pd.read_csv(save_dir / "history.csv").to_dict(orient="list")
    start_step = history["step"][-1]
    checkpoint = torch.load(
        save_dir / "checkpoint.pt",
        map_location=config.device,
        weights_only=True
    )
    assert checkpoint["step"] == start_step

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    return start_step, history
