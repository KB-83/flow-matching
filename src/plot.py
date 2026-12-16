"""Draw images, image grids, and CNF velocity fields, save models and training history."""

import pandas as pd 
import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path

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


def show_images(images: torch.Tensor, config = None, name = None, nrow: int = 8):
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
    plt.show()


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

def plot_history(history, config, model=None, optimizer=None, step=None):
    save = (config.experiment_name != None)

    df = pd.DataFrame(history)
    if save:
        save_dir = RESULTS_DIR / config.experiment_name
        save_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_dir / "history.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    excluded = ["time", "step", "steps", "epoch"]
    keys = [key for key in history.keys() if key not in excluded]
    for ax, metric in zip(
        axes.flatten(),
        keys
    ):
        ax.plot(df["step"][config.trunc_plot:], df[metric][config.trunc_plot:], alpha=0.2, label="Raw")

        ax.plot(
            df["step"][config.trunc_plot:],
            df[metric][config.trunc_plot:].rolling(window=100, min_periods=1).mean(),
            label="Moving average"
        )
        ax.legend()
        ax.set_title(metric)
        ax.set_xlabel("Training step")
        ax.set_ylabel(metric)
        ax.grid(alpha=0.2)

    fig.tight_layout()

    if save:
        save_dir = RESULTS_DIR / config.experiment_name
        fig.savefig(save_dir / "curves.png", dpi=300)
        torch.save({
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }, save_dir / "checkpoint.pt")

    plt.show()
    plt.close(fig)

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
