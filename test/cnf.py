import sys
from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CNFConfig
from src.data_loader import image_loaders
from src.model import CIFARHorseVelocity, CIFARVelocity, MNISTVelocity, ImageVelocity
from src.plot import RESULTS_DIR, load_config, plot_history, show_images, nearest_images
from src.training import sample, train_cnf, evaluate_cnf


def run(dataset=None):
    parser = ArgumentParser(description="Train an OT-CNF and generate images.")
    parser.add_argument("--dataset", choices=("mnist", "fashion_mnist", "cifar", "cifar_horses"), default=dataset)
    parser.add_argument("--steps", type=int, help="Additional updates for this run.")
    parser.add_argument("--test", action="store_true", help="Evaluate a named checkpoint on the full test split and exit.")
    parser.add_argument("--neighbors", action="store_true", help="Compare samples and test images to the training set.")
    parser.add_argument("--horses", action="store_true", help="Use the horse-only CIFAR-10 recipe.")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--minutes", type=float, help="Training time limit in minutes before sampling.")
    parser.add_argument("--name", type=str, default=None, help="Experiment name (in order to save results).")
    args = parser.parse_args()
    if args.test and (not args.name or args.neighbors):
        parser.error("--test requires --name and runs separately from --neighbors.")
    if args.horses and args.dataset in ("mnist", "fashion_mnist"):
        parser.error("--horses is only available for CIFAR.")
    if args.minutes is not None and not 0 < args.minutes < float("inf"):
        parser.error("--minutes must be finite and positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select a GPU runtime in Colab or use --device cpu.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable. Use --device cpu.")

    # Keep the existing Colab commands that select CIFAR via device or minutes.
    default = "cifar" if args.minutes or args.device else "mnist"
    dataset = "cifar_horses" if args.horses else args.dataset or default
    horses = dataset == "cifar_horses"
    config = load_config(CNFConfig(
        dataset=dataset, input_dim=(3, 32, 32) if dataset.startswith("cifar") else (1, 28, 28),
        batch_size=32 if horses else 64, experiment_name=args.name,
        device=args.device or "cpu",
        lr=1e-3 if horses else 2e-4, architecture="unet", split_seed=42,
    ))
    if (args.dataset or args.horses) and config.dataset != dataset:
        parser.error("Use a different name for a different dataset or model.")
    if config.architecture != "unet" and len(config.input_dim) != 1:
        parser.error("This name belongs to a VAE experiment.")
    dataset = config.dataset
    rgb = dataset.startswith("cifar")
    horses = dataset == "cifar_horses"
    defaults = {"mnist": 50_000, "fashion_mnist": 20_000, "cifar": 300, "cifar_horses": 10_000}
    config.nb_steps = defaults[dataset] if args.steps is None else args.steps
    if horses:
        torch.manual_seed(7)
        model = CIFARHorseVelocity()
    elif config.architecture == "unet":
        model = ImageVelocity(config)
    else:  # Existing checkpoints have flat inputs and uncentered pixels.
        model = CIFARVelocity() if rgb else MNISTVelocity(config)
    centered = horses or config.architecture == "unet"
    train, validation, test = image_loaders(config, centered=centered)
    if args.test:
        path = RESULTS_DIR / args.name / "checkpoint.pt"
        checkpoint = torch.load(path, map_location=config.device, weights_only=True)
        model.to(config.device).load_state_dict(checkpoint["model"])
        loss = evaluate_cnf(model, test)
        print(f"Test loss at step {checkpoint['step']} on {len(test.dataset)} images: {loss:.6f}")
        return

    model, optimizer, history, end_step = train_cnf(
        model, config, train, validation=validation, use_ot=True, progress_every=100,
        max_seconds=60 * args.minutes if args.minutes else None,
    )

    shape = (3, 32, 32) if rgb else (1, 28, 28)
    noise = torch.randn(32 if args.neighbors else 8, config.flat_input_dim, device=config.device)
    images = sample(model.eval(), noise, steps=100 if horses else 200).reshape(-1, *shape)
    if centered:
        images = (images + 1) / 2
    with plt.rc_context({"image.interpolation": "nearest"}):
        show_images(images, config, "Samples", show=False)
    experiments_dir = Path(__file__).resolve().parents[1] / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)
    suffix = "cifar" if rgb else dataset
    plt.gcf().savefig(experiments_dir / f"cnf_{suffix}_samples.png", bbox_inches="tight")
    if args.neighbors:
        nearest_images(images, train, test, config, centered=centered)
    plot_history(history, config, model, optimizer, end_step)


def testMNIST():
    run("mnist")


def testCIFAR():
    run("cifar")


def testFashionMNIST():
    run("fashion_mnist")


if __name__ == "__main__":
    run()
