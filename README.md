# ddpm-diffusion

A from-scratch PyTorch implementation of **Denoising Diffusion Probabilistic Models**
(DDPM), trained on MNIST.

**Paper:** Jonathan Ho, Ajay Jain, Pieter Abbeel. *Denoising Diffusion Probabilistic
Models.* NeurIPS 2020. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)

## The core idea

DDPM defines a fixed, non-learned forward Markov chain `q` that gradually destroys a data
sample `x0` by adding small amounts of Gaussian noise over `T` steps, until `x_T` is
(approximately) pure Gaussian noise. It then trains a neural network to reverse this
process one step at a time (`p_theta(x_{t-1} | x_t)`), so that starting from noise and
running the *learned* reverse chain produces new samples from the data distribution.

The key results the paper contributes that make this practical:

- Because the forward process is Gaussian, `x_t` can be sampled **directly** from `x0` in
  closed form (no need to simulate `t` sequential steps) -- this is what makes training
  efficient (Eq. 4).
- The variational bound on negative log-likelihood, after reparameterizing the network to
  predict the **noise** `epsilon` instead of the mean of `x_{t-1}`, simplifies to a plain
  MSE noise-prediction loss, `L_simple` (Eq. 14) -- a much simpler and more stable training
  target than the full ELBO.
- Sampling is then an ancestral sampling loop (Algorithm 2): start from `x_T ~ N(0, I)` and
  repeatedly apply the learned denoising step down to `x_0`.

## What's implemented

Everything below is implemented from scratch (no `diffusers`, no copied pipeline code):

- **`src/diffusion.py`** -- `GaussianDiffusion`: the linear beta schedule, the closed-form
  forward process `q_sample` (Eq. 4), the simplified training loss `p_losses` (Eq. 14), one
  reverse step `p_sample`, and the full ancestral sampling loop `sample` (Algorithm 2).
- **`src/model.py`** -- `UNet`: a small UNet noise-predictor `epsilon_theta(x_t, t)`, with a
  sinusoidal timestep embedding (à la Transformer positional embeddings) refined by an MLP
  and injected into every residual block, GroupNorm/SiLU/Conv residual blocks at three
  resolutions (28x28, 14x14, 7x7), a self-attention block at the lowest resolution, and a
  symmetric down/up path with skip connections.
- **`src/train.py`** -- MNIST data loading (subset + `[-1, 1]` normalization) and the
  Algorithm-1 training loop (sample `t`, sample noise, noise `x0` to `x_t`, gradient step on
  the noise-prediction MSE).
- **`main.ipynb`** -- ties it together: explains the math alongside the equations it
  implements, visualizes the forward process on a real digit, trains for real, plots the
  loss curve, and samples a grid of generated digits.

## Simplifications made for CPU tractability

This machine has **no GPU** (no CUDA, CPU-only PyTorch build). DDPM's reverse sampling loop
is inherently sequential in `t`, and the paper's own hyperparameters (T=1000, a ~35M
parameter UNet, tens of thousands of training images, hundreds of thousands of gradient
steps on TPUs) would take far too long on a CPU. To get a real, working, end-to-end demo in
on the order of ten minutes, several things are scaled down from the paper -- the
*mechanics* (schedule shape, forward process, loss, sampler) are unchanged, only their
sizes/counts are:

| | paper | this repo | why |
|---|---|---|---|
| diffusion steps `T` | 1000 | 250 | sampling is a sequential loop of `T` forward passes -- fewer steps is directly proportional to less CPU sampling time |
| UNet size | ~35M params (CIFAR-10/LSUN config) | ~1.6M params (32 base channels) | smaller convolutions are much faster per step on CPU, with no GPU parallelism to hide the cost |
| training data | full datasets (tens/hundreds of thousands of images) | 2 MNIST classes (digits 0 and 1, ~12,665 images) | a simpler 2-class distribution is learnable by a small model in far fewer gradient steps than full 10-class MNIST |
| training budget | hundreds of thousands of steps | a few thousand steps (~6 epochs) | fits a CPU time budget of well under half an hour |
| image size | up to 256x256 | 28x28 (native MNIST) | already small; no downsizing needed |

Because of this, samples are **not** expected to match the paper's reported sample quality
-- see the "honest assessment" section at the end of `main.ipynb` for what the samples
actually look like and why.

## Setup

Requires [`uv`](https://docs.astral.sh/uv/). No other machine-wide Python environment is
needed or used -- everything (including a CPU-only build of PyTorch) is installed into this
project's own `.venv`.

```bash
uv sync
```

This installs a CPU-only PyTorch/torchvision build from
`https://download.pytorch.org/whl/cpu` (pinned via `[tool.uv.sources]` in
`pyproject.toml`), plus numpy, matplotlib, jupyter, ipykernel, and tqdm.

Verify the install:

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Run

**Notebook (recommended)** -- trains the model, plots the loss curve, and samples digits,
with markdown explaining each step against the paper's equations:

```bash
uv run jupyter execute --inplace main.ipynb   # re-run end-to-end, saving outputs in place
# or open it interactively:
uv run jupyter lab main.ipynb
```

MNIST is downloaded automatically (via `torchvision.datasets.MNIST`) into `data/` on first
run.

**Command line** -- train from `src/train.py` directly:

```bash
uv run python -m src.train --epochs 6 --timesteps 250 --digits 0 1
```

This saves a checkpoint to `checkpoints/ddpm_mnist.pt`.

## Project layout

```
src/
  model.py       UNet noise-predictor (sinusoidal time embedding, residual blocks, self-attention)
  diffusion.py   beta schedule, forward process q(x_t|x0), L_simple loss, ancestral sampling
  train.py       MNIST loading + training loop + checkpointing
main.ipynb       trains and samples end-to-end, with explanatory markdown
data/            downloaded MNIST (gitignored)
checkpoints/     saved model weights (gitignored)
```
