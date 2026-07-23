"""Training loop and MNIST data loading for the DDPM model.

Kept deliberately simple: a plain AdamW training loop over L_simple
(see src/diffusion.py), on a subset of MNIST small enough to train on a
CPU-only machine in on the order of minutes.
"""

import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm.auto import tqdm

from .diffusion import GaussianDiffusion
from .model import UNet

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CKPT_DIR = ROOT_DIR / "checkpoints"


def get_dataloader(
    batch_size: int = 128,
    digits=(0, 1),
    data_dir: Path = DATA_DIR,
    train: bool = True,
    num_workers: int = 0,
):
    """Loads MNIST (downloading it to `data_dir` if necessary) and, to keep
    CPU training tractable, restricts it to a subset of digit classes.

    Images are scaled to [-1, 1] (torchvision gives [0, 1] by default) so
    that they match the zero-mean unit-variance-ish Gaussian prior N(0, I)
    the diffusion process samples x_T from -- using [0, 1] here would be a
    train/sample mismatch and is a classic bug source for DDPM
    implementations.

    Args:
        digits: iterable of digit classes to keep, or None to use all 10.
    """
    transform = transforms.Compose(
        [
            transforms.ToTensor(),  # PIL -> float tensor in [0, 1]
            transforms.Normalize((0.5,), (0.5,)),  # [0, 1] -> [-1, 1]
        ]
    )
    dataset = datasets.MNIST(root=str(data_dir), train=train, download=True, transform=transform)

    if digits is not None:
        digits = torch.tensor(list(digits))
        mask = torch.isin(dataset.targets, digits)
        indices = torch.nonzero(mask, as_tuple=True)[0]
        dataset = Subset(dataset, indices)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )


def train(
    model: UNet,
    diffusion: GaussianDiffusion,
    dataloader: DataLoader,
    epochs: int = 20,
    lr: float = 2e-4,
    device: str = "cpu",
    log_every: int = 50,
    progress: bool = True,
):
    """Trains `model` to predict noise via the simplified DDPM loss.

    For every batch: sample a random timestep t ~ Uniform{0, ..., T-1} per
    example, noise the clean images to x_t via q_sample, and take a
    gradient step on || eps - eps_theta(x_t, t) ||^2.

    Returns a flat list of the per-step training loss (for plotting).
    """
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    loss_history = []
    step = 0
    start = time.time()
    for epoch in range(epochs):
        epoch_losses = []
        iterator = tqdm(dataloader, desc=f"epoch {epoch + 1}/{epochs}") if progress else dataloader
        for x0, _ in iterator:
            x0 = x0.to(device)
            t = torch.randint(0, diffusion.T, (x0.shape[0],), device=device).long()

            optimizer.zero_grad()
            loss = diffusion.p_losses(model, x0, t)
            loss.backward()
            optimizer.step()

            loss_history.append(loss.item())
            epoch_losses.append(loss.item())
            step += 1
            if progress and step % log_every == 0:
                recent = epoch_losses[-log_every:]
                iterator.set_postfix(loss=sum(recent) / len(recent))

        elapsed = time.time() - start
        mean_loss = sum(epoch_losses) / len(epoch_losses)
        print(f"epoch {epoch + 1}/{epochs} | mean loss {mean_loss:.4f} | elapsed {elapsed:.1f}s")

    return loss_history


def save_checkpoint(model: UNet, path: Path = CKPT_DIR / "ddpm_mnist.pt"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_checkpoint(model: UNet, path: Path = CKPT_DIR / "ddpm_mnist.pt", map_location: str = "cpu"):
    path = Path(path)
    model.load_state_dict(torch.load(path, map_location=map_location))
    return model


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train a small DDPM on a subset of MNIST (CPU-friendly).")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--timesteps", type=int, default=250)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--digits", type=int, nargs="*", default=[0, 1], help="digit classes to train on; empty for all 10")
    args = parser.parse_args()

    device = "cpu"
    digits = tuple(args.digits) if args.digits else None
    dataloader = get_dataloader(batch_size=args.batch_size, digits=digits)
    model = UNet(base_channels=args.base_channels)
    diffusion = GaussianDiffusion(timesteps=args.timesteps, device=device)

    print(f"training on {len(dataloader.dataset)} images (digits={digits}), "
          f"{sum(p.numel() for p in model.parameters()):,} model params")

    train(model, diffusion, dataloader, epochs=args.epochs, lr=args.lr, device=device)
    save_checkpoint(model)
    print(f"done. checkpoint saved to {CKPT_DIR / 'ddpm_mnist.pt'}")
