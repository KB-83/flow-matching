import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import vae
from dataloader import Configuration, load_mnist
from model import VAE
from plot import show_images

if __name__ == "__main__":
    device = ("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    print("Loading MNIST...", flush=True)
    train_dataset = load_mnist()
    config = Configuration(device=device, mini_batch_size=40, number_steps=5000)
    train_loader = DataLoader(train_dataset, batch_size=config.mini_batch_size, shuffle=True)

    print(f"Training the VAE for {config.number_steps} steps...", flush=True)
    model = vae.training(
        VAE(config).to(device), config, train_loader, nn.functional.binary_cross_entropy,
        show_progress=True,
    )
    
    samples = model.eval().sample(8).reshape(8, *config.input_dim)
    print("Training complete. Close the sample plot to exit.", flush=True)
    show_images(samples)
