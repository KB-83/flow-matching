"""Draw images, image grids, and CNF velocity fields."""

import matplotlib.pyplot as plt
import numpy as np
import torch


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


def show_images(images: torch.Tensor, nrow: int = 8):
    """Show a grayscale or RGB batch with nrow images per row."""
    images = images.detach().cpu().permute(0, 2, 3, 1).numpy()
    n, height, width, channels = images.shape
    rows = (n + nrow - 1) // nrow
    grid = np.zeros((rows * height, nrow * width, channels))
    for i, image in enumerate(images):
        row, column = divmod(i, nrow)
        grid[row*height:(row+1)*height, column*width:(column+1)*width] = image

    plt.figure(figsize=(nrow, rows))
    if channels == 1:
        plt.imshow(grid[:, :, 0], cmap="gray", vmin=0, vmax=1)
    else:
        plt.imshow(grid.clip(0, 1))
    plt.axis("off")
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
