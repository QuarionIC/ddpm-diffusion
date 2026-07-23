"""The DDPM forward and reverse diffusion processes, following
Ho, Jain & Abbeel, "Denoising Diffusion Probabilistic Models" (2020),
https://arxiv.org/abs/2006.11239.

Notation matches the paper: x0 is a clean data sample, x_t is x0 after t
steps of the forward (noising) Markov chain, T is the total number of
diffusion steps, beta_t is the (fixed, not learned) forward-process
variance schedule, alpha_t = 1 - beta_t, and alphabar_t = prod_{s<=t} alpha_s.
"""

import torch
import torch.nn.functional as F


class GaussianDiffusion:
    """Everything the paper needs beyond the network itself: the noise
    schedule, the closed-form forward process q(x_t | x0), the simplified
    training loss L_simple, and the ancestral sampling loop (Algorithm 2).
    """

    def __init__(
        self,
        timesteps: int = 250,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: str = "cpu",
    ):
        """
        Args:
            timesteps: T, the number of diffusion steps. The paper uses
                T=1000; we use far fewer (e.g. 200-300) purely so that the
                O(T) sequential sampling loop is fast on CPU. The schedule
                below is still the paper's *linear* schedule, just spread
                over fewer steps.
            beta_start, beta_end: endpoints of the linear beta schedule,
                the same values used in the paper (beta_1=1e-4,
                beta_T=0.02, Sec. 4).
        """
        self.T = timesteps
        self.device = device

        # --- linear beta schedule (paper, Sec. 4) ---
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.betas = betas.to(device)
        self.alphas = alphas.to(device)
        self.alphas_cumprod = alphas_cumprod.to(device)
        self.alphas_cumprod_prev = alphas_cumprod_prev.to(device)

        # precomputed terms used repeatedly below
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).to(device)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod).to(device)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / alphas).to(device)

        # posterior variance beta~_t = beta_t * (1 - alphabar_{t-1}) / (1 - alphabar_t)   (Eq. 7)
        self.posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        ).to(device)

    @staticmethod
    def _extract(a: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
        """Gather per-example coefficients a[t] and reshape for broadcasting
        against a batch of images of shape x_shape = (B, C, H, W)."""
        out = a.gather(0, t)
        return out.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))

    # ------------------------------------------------------------------
    # Forward process: q(x_t | x0)
    # ------------------------------------------------------------------
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None):
        """Sample x_t ~ q(x_t | x0) directly, without stepping through the
        chain, using the closed form derived from the fact that a sum of
        Gaussians is Gaussian (Eq. 4 of the paper):

            x_t = sqrt(alphabar_t) * x0 + sqrt(1 - alphabar_t) * eps,   eps ~ N(0, I)

        Returns (x_t, eps) -- eps is the noise the network will be trained
        to predict.
        """
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ac = self._extract(self.sqrt_alphas_cumprod, t, x0.shape)
        sqrt_om = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape)
        return sqrt_ac * x0 + sqrt_om * noise, noise

    # ------------------------------------------------------------------
    # Training objective: simplified loss L_simple
    # ------------------------------------------------------------------
    def p_losses(self, model, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None):
        """The simplified DDPM training loss (Eq. 14):

            L_simple(theta) = E_{t, x0, eps} [ || eps - eps_theta(x_t, t) ||^2 ]

        i.e. sample a random timestep and noise, form the noisy image x_t,
        and train the network to predict the noise that was added.
        """
        if noise is None:
            noise = torch.randn_like(x0)
        x_t, noise = self.q_sample(x0, t, noise)
        predicted_noise = model(x_t, t)
        return F.mse_loss(predicted_noise, noise)

    # ------------------------------------------------------------------
    # Reverse process: ancestral sampling (Algorithm 2)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def p_sample(self, model, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """One step of Algorithm 2: given x_t, sample x_{t-1}.

            x_{t-1} = 1/sqrt(alpha_t) * (x_t - beta_t/sqrt(1 - alphabar_t) * eps_theta(x_t, t))
                      + sigma_t * z,     z ~ N(0, I) if t > 0 else 0

        We use sigma_t^2 = beta~_t (the posterior variance, Eq. 7), which is
        one of the two choices the paper reports works well.
        """
        betas_t = self._extract(self.betas, t, x_t.shape)
        sqrt_recip_alphas_t = self._extract(self.sqrt_recip_alphas, t, x_t.shape)
        sqrt_om_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)

        predicted_noise = model(x_t, t)
        model_mean = sqrt_recip_alphas_t * (x_t - betas_t / sqrt_om_t * predicted_noise)

        posterior_var_t = self._extract(self.posterior_variance, t, x_t.shape)
        noise = torch.randn_like(x_t)
        # No noise is added on the final step (t == 0).
        nonzero_mask = (t != 0).float().reshape(t.shape[0], *((1,) * (len(x_t.shape) - 1)))
        return model_mean + nonzero_mask * torch.sqrt(posterior_var_t) * noise

    @torch.no_grad()
    def sample(self, model, shape, device: str = "cpu", return_all_steps: bool = False):
        """The full reverse sampling loop (Algorithm 2): start from pure
        Gaussian noise x_T and iteratively denoise down to x_0.

        Args:
            shape: (B, C, H, W) of the samples to generate.
            return_all_steps: if True, also return a list of intermediate
                x_t snapshots (useful for visualizing the denoising process).
        """
        model.eval()
        x = torch.randn(shape, device=device)
        snapshots = [x.clone()] if return_all_steps else None

        for i in reversed(range(self.T)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            x = self.p_sample(model, x, t)
            if return_all_steps:
                snapshots.append(x.clone())

        model.train()
        if return_all_steps:
            return x, snapshots
        return x
