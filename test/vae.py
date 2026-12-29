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
from src.model import load_mlp_vae
from src.plot import *
from src.training import train_vae

if __name__ == "__main__":
    # finding device
    device = ("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    # loading configuration from arguments
    parser = ArgumentParser(description="Train a VAE on MNIST and show generated digits.")
    parser.add_argument("--steps", type=int, default=5000, help="Number of training updates.")
    parser.add_argument("--batch", type=int, default=100, help="Batch size.")
    parser.add_argument("--name", type=str, default=None, help="Experiment name (in order to save results).")
    args = parser.parse_args()
    config = Configuration(device=device, mini_batch_size=args.batch, number_steps=args.steps, experiment_name=args.name)
    config = load_config(config) # loads hyperparameters if the experiment name has already been used

    # loading dataset
    print("Loading MNIST...", flush=True)
    train_dataset = load_mnist()
    train_loader = DataLoader(train_dataset, batch_size=config.mini_batch_size, shuffle=True)

    # training the model 
    print(f"Experiment name {config.experiment_name} (fill a name using --name in order to save results)", flush=True)
    print(f"Training the VAE for {config.number_steps} steps and batch size {config.mini_batch_size}...", flush=True)
    model, optimizer, history, end_step = train_vae(
        load_mlp_vae(config).to(device), config, train_loader, nn.functional.binary_cross_entropy
    )

    # we sample from the model and plot results
    samples = model.eval().sample(8).reshape(8, *config.input_dim)
    print("Training complete. Close the sample plot to exit.", flush=True)

    show_images(samples, config, "Samples")

    # plotting reconstruction
    eval_dataset = load_mnist(train=False)
    eval_loader = DataLoader(eval_dataset, batch_size=8, shuffle=True)
    iterator = iter(eval_loader)
    x, _ = next(iterator)
    x = x.to(device)

    x_hat, mu, logvar2 = model(x)
    x_hat = x_hat.reshape(8, *config.input_dim)
    show_images(torch.cat((x, x_hat), dim=0), config, "Reconstruction")

    # plotting curves and saving training run
    plot_history(history, config, model, optimizer, end_step)