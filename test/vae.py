import sys
from argparse import ArgumentParser
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Configuration
from src.data_loader import load_mnist
from src.model import VAE
from src.plot import show_images
from src.training import train_vae

if __name__ == "__main__":
    parser = ArgumentParser(description="Train a VAE on MNIST and show generated digits.")
    parser.add_argument("--steps", type=int, default=5000, help="Number of training updates.")
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    print("Loading MNIST...", flush=True)
    train_dataset = load_mnist()
    config = Configuration(device=device, mini_batch_size=40, number_steps=args.steps)
    train_loader = DataLoader(train_dataset, batch_size=config.mini_batch_size, shuffle=True)

    print(f"Training the VAE for {config.number_steps} steps...", flush=True)
    model = train_vae(
        VAE(config).to(device), config, train_loader, nn.functional.binary_cross_entropy
    )

    samples = model.eval().sample(8).reshape(8, *config.input_dim)
    print("Training complete. Close the sample plot to exit.", flush=True)
    show_images(samples)
