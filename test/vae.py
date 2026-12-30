import sys
from argparse import ArgumentParser
from pathlib import Path

import torch
import torch.nn as nn

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config
from src.data_loader import *
from src.model import *
from src.plot import *
from src.training import train_vae

if __name__ == "__main__":
    # finding device
    device = ("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    # loading Config from arguments
    parser = ArgumentParser(description="Train a VAE on MNIST and show generated digits.")
    parser.add_argument("--steps", type=int, default=300, help="Number of training updates. Default: 5000.")
    parser.add_argument("--batch", type=int, default=100, help="Batch size. Default: 100.")
    parser.add_argument("--name", type=str, default=None, help="Experiment name (in order to save results).")
    parser.add_argument("--dataset", type=str, default="mnist", help="Dataset name")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--latentdim", type=int, default=50, help="Latent dimension of VAE. Default: 50.")
    parser.add_argument("--architecture", choices=("cnn", "mlp"), default="cnn")
    parser.add_argument("--beta", type=float, default=1.0, help="Beta coefficient in VAE training. Default: 3.0.")
    parser.add_argument("--modelsize", choices=("small", "medium", "big"), default="small")
    args = parser.parse_args()
    config = Config(device=device, batch_size=args.batch,
                    nb_steps=args.steps, experiment_name=args.name,
                    VAE_latent_dim=args.latentdim, VAE_beta=args.beta,
                    lr=args.lr, model_size=args.modelsize,
                    dataset=args.dataset, architecture=args.architecture)
    config = load_config(config) # loads hyperparameters if the experiment name has already been used

    # loading dataset
    print(f"Loading {config.dataset}...", flush=True)
    loader = {
        "mnist" : load_mnist,
        "cifar": load_cifar,
        "cifar_horses": load_cifar_horses,
        "fashion_mnist": load_fashion_mnist
    }
    if config.dataset not in loader:
        parser.error(f"Unknown dataset: {config.dataset}")
    if config.dataset in ("cifar", "cifar_horses"):
        config.input_dim = (3, 32, 32)
    train_loader = loader[config.dataset](config.batch_size)

    # training the model 
    print(f"Experiment name {config.experiment_name} (fill a name using --name in order to save results)", flush=True)
    print(f"Training the VAE for {config.nb_steps} steps and batch size {config.batch_size}, on dataset {config.dataset}", flush=True)
    print(f"Model size : {config.model_size} | Latent dim : {config.VAE_latent_dim} | Beta coefficient {config.VAE_beta} | Learning rate {config.lr}")

    model_loader = {
        "cnn": load_cnn_vae,
        "mlp": load_mlp_vae
    }
    print(f"Architecture: {config.architecture}")
    model = model_loader[config.architecture](config, config.model_size).to(device)
    n_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )
    print(f"Trainable parameters: {n_params:,}")

    model, optimizer, history, end_step = train_vae(
        model, config, train_loader, nn.functional.binary_cross_entropy
    )

    # we sample from the model and plot results
    samples = model.eval().sample(8).reshape(8, *config.input_dim)
    print("Training complete. Close the sample plot to exit.", flush=True)

    show_images(samples, config, "Samples")

    # plotting reconstruction
    eval_loader = loader[config.dataset](8, train=False)
    iterator = iter(eval_loader)
    x, _ = next(iterator)
    x = x.to(device)

    x_hat, mu, logvar2 = model(x)
    x_hat = x_hat.reshape(8, *config.input_dim)
    show_images(torch.cat((x, x_hat), dim=0), config, "Reconstruction")

    # plotting curves and saving training run
    plot_history(history, config, model, optimizer, end_step)
