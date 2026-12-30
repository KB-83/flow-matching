import sys
from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config
from src.data_loader import load_cifar, load_mnist, load_cifar_horses, load_fashion_mnist
from src.model import CIFARHorseVelocity, CIFARVelocity, MNISTVelocity
from src.plot import *
from src.training import sample, train_cnf


def testMNIST():
    parser = ArgumentParser(description="Train OT-CNF on MNIST and show generated digits.")
    parser.add_argument("--steps", type=int, default=50000, help="Number of training updates.")
    parser.add_argument("--name", type=str, default=None, help="Experiment name (in order to save results).")
    args = parser.parse_args()
    
    config = Config(input_dim=(784,), batch_size=64,
                    nb_steps=args.steps, experiment_name=args.name)
    config = load_config(config) # loads hyperparameters if the experiment name has already been used

    target = load_mnist(config.batch_size)
    print(f"training OT-CNF for {config.nb_steps} steps...", flush=True)

    model, optimizer, history, end_step = train_cnf(MNISTVelocity(config), config, target, use_ot=True)
    noise = torch.randn(((8,) + config.input_dim)).to(config.device)
    images = sample(model.eval(), noise).reshape(-1, 1, 28, 28)
    experiments_dir = Path(__file__).resolve().parents[1] / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)
    output_path = experiments_dir / "cnf_mnist_samples.png"
    print("Training complete. Close the sample plot to exit.", flush=True)
    show_images(images, config, "Samples", show=False)
    plt.gcf().savefig(output_path, bbox_inches="tight")
    print(f"Saved MNIST samples to {output_path}", flush=True)

    # plotting curves and saving training run
    plot_history(history, config, model, optimizer, end_step)

def testCIFAR():
    parser = ArgumentParser(description="Train OT-CNF on CIFAR-10 and show generated samples.")
    parser.add_argument("--steps", type=int, help="Maximum updates. Defaults to 300 for CIFAR or 10,000 for horses.")
    parser.add_argument("--horses", action="store_true", help="Use the horse-only CIFAR-10 recipe.")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--minutes", type=float, help="Training time limit in minutes before sampling.")
    parser.add_argument("--name", type=str, default=None, help="Experiment name (in order to save results).")
    args = parser.parse_args()
    if args.minutes is not None and not 0 < args.minutes < float("inf"):
        parser.error("--minutes must be finite and positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select a GPU runtime in Colab or use --device cpu.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable. Use --device cpu.")

    default_steps = 10_000 if args.horses else 300
    config = Config(
        dataset="cifar_horses" if args.horses else "cifar",
        input_dim=(3072,), batch_size=32 if args.horses else 64, experiment_name=args.name,
        nb_steps=default_steps if args.steps is None else args.steps, device=args.device,
    )
    config = load_config(config) # loads hyperparameters if the experiment name has already been used

    if args.horses:
        torch.manual_seed(7)
        config.lr = 1e-3
        target = load_cifar_horses(config.batch_size, centered=True)
        model = CIFARHorseVelocity()
    else:
        target = load_cifar(config.batch_size)
        model = CIFARVelocity()
    max_seconds = 60 * args.minutes if args.minutes is not None else None
    print(f"Training OT-CNF for {config.nb_steps:,} steps on {config.device}...", flush=True)

    model, optimizer, history, end_step = train_cnf(model, config, target, use_ot=True, progress_every=100, max_seconds=max_seconds)
    print("Training complete. Generating eight samples...", flush=True)

    noise = torch.randn(((8,) + config.input_dim)).to(config.device)
    images = sample(model.eval(), noise, steps=100 if args.horses else 200).reshape(-1, 3, 32, 32)
    if args.horses:
        images = (images + 1) / 2
    experiments_dir = Path(__file__).resolve().parents[1] / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)
    output_path = experiments_dir / "cnf_cifar_samples.png"
    print("Close the sample plot to exit.", flush=True)
    show_images(images, config, "Samples", show=False)
    plt.gcf().savefig(output_path, bbox_inches="tight")
    print(f"Saved CIFAR samples to {output_path}", flush=True)

    # plotting curves and saving training run
    plot_history(history, config, model, optimizer, end_step)


def testFashionMNIST():
    parser = ArgumentParser(description="Train OT-CNF on MNIST and show generated digits.")
    parser.add_argument("--steps", type=int, default=20000, help="Number of training updates.")
    parser.add_argument("--name", type=str, default=None, help="Experiment name (in order to save results).")
    args = parser.parse_args()
    
    config = Config(dataset="fashion_mnist", input_dim=(784,), batch_size=64,
                    nb_steps=args.steps, experiment_name=args.name)
    config = load_config(config) # loads hyperparameters if the experiment name has already been used

    target = load_fashion_mnist(config.batch_size)
    print(f"training OT-CNF for {config.nb_steps} steps...", flush=True)

    model, optimizer, history, end_step = train_cnf(MNISTVelocity(config), config, target, use_ot=True)
    noise = torch.randn(((8,) + config.input_dim)).to(config.device)
    images = sample(model.eval(), noise).reshape(-1, 1, 28, 28)
    experiments_dir = Path(__file__).resolve().parents[1] / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)
    output_path = experiments_dir / "cnf_fashion_mnist_samples.png"
    print("Training complete. Close the sample plot to exit.", flush=True)
    show_images(images, config, "Samples", show=False)
    plt.gcf().savefig(output_path, bbox_inches="tight")
    print(f"Saved Fashion MNIST samples to {output_path}", flush=True)

    # plotting curves and saving training run
    plot_history(history, config, model, optimizer, end_step)

if __name__ == "__main__":
    selector = ArgumentParser(add_help=False)
    selector.add_argument("--dataset", choices=("mnist", "fashion_mnist", "cifar"))
    args, remaining = selector.parse_known_args()
    # Existing Colab commands select CIFAR through its device or horse options.
    cifar_options = ("--horses", "--device", "--minutes")
    default = "cifar" if any(arg.split("=")[0] in cifar_options for arg in remaining) else "mnist"
    sys.argv[1:] = remaining
    {"mnist": testMNIST, "fashion_mnist": testFashionMNIST, "cifar": testCIFAR}[args.dataset or default]()
