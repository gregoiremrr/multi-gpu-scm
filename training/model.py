"""sCM consistency model with TrigFlow parameterization.

Forward process:
    x_t = cos(t) * x_0 + sin(t) * sigma_data * eps,    t in [0, pi/2]
    v_t = -sin(t) * x_0 + cos(t) * sigma_data * eps

The underlying U-Net `net` is fed the *scaled* state and a rescaled timestep, so
the consistency residual ("F_theta" in the sCM paper) is

    F_theta(x_t, t) = net(x_t / sigma_data, rescale(t)),
    v_pred          = sigma_data * F_theta,
    x_0_pred        = cos(t) * x_t - sin(t) * sigma_data * F_theta.

Two forward variants are exposed:

  * `forward_scaled(scaled_xt, t, ...)` returns the raw network output `F` and
    is the entry point used by `torch.func.jvp` in the sCM loss (it never
    multiplies by `sigma_data` so the JVP stays clean).
  * `forward(xt, t, ...)` is the sampling-time API: it expects raw `x_t`,
    handles the `1/sigma_data` rescale internally, and returns `v_pred`. It
    matches the signature of the trigflow teacher, so the same call site can
    be used for either model.
"""

import numpy as np
import torch
from torch_utils import persistence
import dnnlib
from training.networks import FourierEmbedding, Linear

#----------------------------------------------------------------------------

@persistence.persistent_class
class SCMModel(torch.nn.Module):
    def __init__(
        self,
        img_resolution,
        img_channels,
        sigma_data=0.5,
        label_dim=0,
        t_scale=1000,           # Match the trigflow teacher's time-embedding scaling.
        use_fp16=False,         # JVP is most stable in fp32 -- keep this False for sCM.
        net_kwargs=None,
        logvar_channels=128,
    ):
        super().__init__()
        self.sigma_data = sigma_data
        self.use_fp16 = use_fp16
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.label_dim = label_dim
        self.t_scale = t_scale
        # Trig interpolant range, hard-coded.
        self.t_min = 0.0
        self.t_max = float(np.pi / 2)
        if label_dim > 0:
            self.register_buffer('uncond_label', torch.zeros([1, label_dim]))
        else:
            self.uncond_label = None
        self.net = dnnlib.util.construct_class_by_name(
            img_resolution=img_resolution,
            in_channels=img_channels,
            out_channels=img_channels,
            label_dim=label_dim,
            **(net_kwargs or {}),
        )
        # EDM2-style adaptive loss weighting (Karras et al., 2024) over t.
        self.logvar_fourier = FourierEmbedding(num_channels=logvar_channels)
        self.logvar_linear = Linear(in_features=logvar_channels, out_features=1, init_mode='kaiming_normal')

    def _rescale_t(self, t):
        # Map t in [0, pi/2] to [0, t_scale] before feeding the network's time
        # embedding. The student must match the teacher's convention so that
        # weight transfer makes sense.
        return (t - self.t_min) / (self.t_max - self.t_min) * self.t_scale

    def forward_scaled(self, scaled_xt, t, class_labels=None, force_fp32=False, return_logvar=False):
        """Network-only forward: takes pre-scaled `xt / sigma_data`, returns `F`.

        This is the entry point for the sCM loss `torch.func.jvp` -- it never
        multiplies by sigma_data (so the JVP arithmetic in the loss stays
        clean) and it never adds a no-op autograd dependency on `self.sigma_data`.
        """
        scaled_xt = scaled_xt.to(torch.float32)
        t = t.to(torch.float32)
        use_fp16 = self.use_fp16 and not force_fp32 and scaled_xt.device.type == 'cuda'
        dtype = torch.float16 if use_fp16 else torch.float32

        F = self.net(scaled_xt.to(dtype), self._rescale_t(t), class_labels=class_labels)
        F = F.to(torch.float32)

        if not return_logvar:
            return F
        logvar = self.logvar_linear(self.logvar_fourier(t))
        logvar = logvar.reshape(-1, *([1] * (scaled_xt.ndim - 1)))
        return F, logvar

    def forward(self, xt, t, class_labels=None, force_fp32=False, return_logvar=False):
        """Sampling-time API. Takes raw x_t, returns v_pred (= sigma_data * F).

        Signature matches the trigflow teacher so that `model(xt, t, class_labels=...)`
        works identically whether `model` is the student or the teacher.
        """
        scaled_xt = xt / self.sigma_data
        if return_logvar:
            F, logvar = self.forward_scaled(
                scaled_xt, t,
                class_labels=class_labels, force_fp32=force_fp32, return_logvar=True,
            )
            return self.sigma_data * F, logvar
        F = self.forward_scaled(
            scaled_xt, t,
            class_labels=class_labels, force_fp32=force_fp32, return_logvar=False,
        )
        return self.sigma_data * F

#----------------------------------------------------------------------------
# sCM sampler. Uses the consistency function f(x_t, t) -> x_0 directly.
# For n_steps == 1, that's a single network call; for n_steps > 1 we re-noise
# the predicted x_0 to an intermediate noise level and apply the consistency
# function again ("multi-step consistency sampling").

def sample(model, labels, n_samples, n_steps=2, noise=None, sigma_max=80.0, intermediate_t=1.1):
    device = next(model.parameters()).device
    sigma_data = model.sigma_data
    # Start at the EDM/EDM2 maximum noise level sigma_max=80 (sCM paper App. G.2),
    # i.e. t_max = arctan(sigma_max / sigma_data), rather than exactly pi/2.
    t_max = float(np.arctan(sigma_max / sigma_data))

    if noise is None:
        x = torch.randn(
            n_samples, model.img_channels, model.img_resolution, model.img_resolution,
            device=device,
        ) * sigma_data
    else:
        x = noise * sigma_data

    # Time grid from t_max (pure noise) down to 0 (clean data). For 2-step
    # sampling the sCM paper uses a single intermediate node at t = 1.1
    # (Song et al., 2023) instead of the midpoint of the grid; other step
    # counts fall back to an equally-spaced grid.
    if n_steps == 2:
        schedule = torch.tensor([t_max, float(intermediate_t), 0.0], device=device)
    else:
        schedule = torch.linspace(t_max, 0.0, n_steps + 1, device=device)

    with torch.no_grad():
        for i in range(n_steps):
            t_cur = schedule[i].expand(n_samples)
            t_b = t_cur.view(-1, *([1] * (x.ndim - 1)))

            v_pred = model(x, t_cur, class_labels=labels)
            x0_pred = torch.cos(t_b) * x - torch.sin(t_b) * v_pred

            t_next = schedule[i + 1]
            if t_next.item() > 0:
                # Re-noise to the next intermediate noise level.
                eps = torch.randn_like(x)
                x = torch.cos(t_next) * x0_pred + torch.sin(t_next) * sigma_data * eps
            else:
                x = x0_pred
    return x

#----------------------------------------------------------------------------
