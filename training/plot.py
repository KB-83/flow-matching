"""functions to plot images (MNIST...)"""

import numpy as np
import matplotlib.pyplot as plt
import torch

def print_image_tensor(image : torch.Tensor):
    plt.imshow(image.detach().cpu().numpy()[0,0,:,:], cmap = 'gray', vmin = 0, vmax = 1)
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