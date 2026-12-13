"""functions to plot images (MNIST...)"""

import numpy as np
import matplotlib.pyplot as plt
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

def show_images(images : torch.Tensor, nrow : int = 8):
    """Show a batch of images of shape (n, 1, 28, 28) as a grid with nrow images per row."""
    images = images.detach().cpu().numpy()[:, 0]
    n = images.shape[0]
    ncol = (n + nrow - 1) // nrow
    grid = np.zeros((ncol * 28, nrow * 28))
    for i, im in enumerate(images):
        r, c = divmod(i, nrow)
        grid[r*28:(r+1)*28, c*28:(c+1)*28] = im
    plt.figure(figsize = (nrow, ncol))
    plt.imshow(grid, cmap = 'gray', vmin = 0, vmax = 1)
    plt.axis('off')
    plt.show()
