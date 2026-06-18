"""sCM (Simplifying, Stabilizing and Scaling Continuous-time Consistency
Models) training loss with TrigFlow parameterization.

Implements the loss exactly as in the reference pseudocode:

    log(sigma) ~ N(P_mean, P_std)
    t          = atan(sigma / sigma_data)
    x_t        = cos(t) * x_0 + sin(t) * sigma_data * eps                # forward process
    v_target   = teacher(x_t, t)            (distillation, frozen)
              | cos(t) * x_1 - sin(t) * x_0 (direct sCM training)

The model output `F_theta(x_t, t)` is differentiated *along the trajectory*
in (x_t/sigma_data, t)-space via `torch.func.jvp`, with tangents
`(cos(t)*sin(t)*v_target, cos(t)*sin(t)*sigma_data)`. The stop-gradient
target is

    y_sg_1 = cos(t)^2 * (sigma_data * F_sg - v_target)
    y_sg_2 = cos(t)*sin(t) * x_t + JVP(F)
    y_sg   = y_sg_1 + r_warmup * y_sg_2

with the three sCM tricks applied:

    * Tangent normalization: `y_sg /= ||y_sg|| + c_norm`.
    * Warm-up: linear ramp `r_warmup = min(1, step / warmup_steps)` on the JVP term.
    * Adaptive weighting (EDM2 sign convention): the per-sample logvar(t) is
      learned by the model.

The final residual is `F_theta - sg(F_theta) + y_sg`, so the only term that
carries autograd is the `F_theta` primal -- which is exactly what we want
the optimizer to update.
"""

import math
import torch
import torch.func
from torch_utils import persistence
from torch_utils import training_stats

#----------------------------------------------------------------------------
# Supported precisions for the consistency-target / loss computation. The
# value is kept as a string in the config (so training_options.json stays
# JSON-serializable) and resolved to a torch.dtype here.

_LOSS_DTYPES = {
    'float64': torch.float64,
    'float32': torch.float32,
}

def _resolve_loss_dtype(dtype):
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype not in _LOSS_DTYPES:
        raise ValueError(f'Unsupported loss_dtype {dtype!r}; expected one of {sorted(_LOSS_DTYPES)}')
    return _LOSS_DTYPES[dtype]

#----------------------------------------------------------------------------

@persistence.persistent_class
class SCMLoss:
    def __init__(
        self,
        P_mean=-1.0,
        P_std=1.4,
        c_norm=0.1,                 # epsilon in the tangent-norm denominator.
        warmup_steps=10_000,        # JVP warm-up length in *optimizer steps*.
        p_uncond=0.0,               # CFG-style label dropout for the student.
        use_tangent_norm=True,
        use_warmup=True,
        use_adaptive_weight=True,
        divide_by_sigma=False,      # Prior weighting: keep full 1/sigma (scale 1) if True; cancel sigma_data part (scale sigma_data) if False.
        loss_dtype='float64',       # Precision of the consistency-target / loss computation ('float64' or 'float32').
    ):
        self.P_mean = float(P_mean)
        self.P_std = float(P_std)
        self.c_norm = float(c_norm)
        self.warmup_steps = max(int(warmup_steps), 1)
        self.p_uncond = float(p_uncond)
        self.use_tangent_norm = bool(use_tangent_norm)
        self.use_warmup = bool(use_warmup)
        self.use_adaptive_weight = bool(use_adaptive_weight)
        self.divide_by_sigma = bool(divide_by_sigma)
        self.loss_dtype = _resolve_loss_dtype(loss_dtype)

    def __call__(self, model, images, labels=None, teacher=None, step=0):
        """Compute one sCM loss step.

        Args:
            model: the (DDP-wrapped) SCMModel student.
            images: clean data x_0, shape [B, C, H, W].
            labels: one-hot class labels (or None for unconditional models).
            teacher: a frozen flow-matching model returning v_pred(x_t, t).
                     If None, train sCM from scratch with the analytic v_target.
            step: current optimizer step, used for the JVP warm-up ramp.
        """
        # CFG-style label dropout (matches the teacher's training-time dropout).
        if labels is not None and self.p_uncond > 0.0:
            drop_mask = torch.rand(labels.shape[0], 1, device=labels.device) < self.p_uncond
            labels = torch.where(drop_mask, torch.zeros_like(labels), labels)

        # Underlying SCMModel (peel off DDP if present); JVP must run on the
        # raw module since DDP's forward registers gradient-sync hooks that
        # don't compose cleanly with `torch.func`.
        underlying = model.module if hasattr(model, 'module') else model
        sigma_data = underlying.sigma_data
        device = images.device
        B = images.shape[0]

        # TrigFlow log-normal schedule: log(sigma) ~ N(P_mean, P_std), t = atan(sigma/sigma_data).
        log_sigma = torch.randn(B, device=device) * self.P_std + self.P_mean
        sigma = log_sigma.exp()
        t = (sigma / sigma_data).atan()
        # Broadcast to image rank for elementwise ops on x_t.
        t_b = t.view(-1, *([1] * (images.ndim - 1)))
        cos_t, sin_t = torch.cos(t_b), torch.sin(t_b)

        x0 = images
        x1 = sigma_data * torch.randn_like(x0)
        xt = cos_t * x0 + sin_t * x1

        if teacher is not None:
            with torch.no_grad():
                v_target = teacher(xt, t, class_labels=labels)
        else:
            v_target = cos_t * x1 - sin_t * x0

        # Tangents along the trajectory in (xt/sigma_data, t)-space, scaled by
        # cos(t)*sin(t) for stability (sCM paper, eq. for the JVP scaling).
        # Note: vx is in v-units (not v/sigma_data); the tangent-normalization
        # trick below absorbs the resulting scale mismatch.
        vx = cos_t * sin_t * v_target
        vt = torch.cos(t) * torch.sin(t) * sigma_data  # 1-D tangent for t.

        # JVP-friendly closure: only (scaled_xt, t) are differentiated.
        def fn(scaled_xt, t_):
            return underlying.forward_scaled(
                scaled_xt, t_, class_labels=labels, force_fp32=True, return_logvar=True,
            )

        scaled_xt = xt / sigma_data
        F_theta, F_theta_grad, logvar = torch.func.jvp(
            fn, (scaled_xt, t), (vx, vt), has_aux=True,
        )
        # Promote the consistency-target / loss computation to `loss_dtype`
        # (float64 by default) for numerical stability (exp(-logvar) and the
        # JVP rearrangement are precision-sensitive). Only these activation-
        # sized tensors are promoted; the network forward/JVP graph stays in
        # its training precision and gradients are cast back at the
        # loss_dtype -> training-precision boundary, so the memory/compute
        # overhead is negligible.
        loss_dtype = self.loss_dtype
        F_theta = F_theta.to(loss_dtype)
        F_theta_grad = F_theta_grad.detach().to(loss_dtype)
        logvar = logvar.to(loss_dtype)
        F_theta_sg = F_theta.detach()
        cos_t, sin_t = cos_t.to(loss_dtype), sin_t.to(loss_dtype)
        v_target = v_target.to(loss_dtype)
        xt = xt.to(loss_dtype)

        # Stop-gradient regression target.
        y_sg_1 = cos_t * cos_t * (sigma_data * F_theta_sg - v_target)
        y_sg_2 = cos_t * sin_t * xt + F_theta_grad

        r_warmup = min(1.0, step / self.warmup_steps) if self.use_warmup else 1.0
        y_sg = y_sg_1 + r_warmup * y_sg_2

        # Tangent normalization (per-sample) -- removes the sigma_data scale
        # mismatch between F_theta-units and y_sg-units, and balances the
        # contribution of every t. We normalize by the *RMS* norm
        # (||y_sg||_2 / sqrt(D)) rather than the raw L2 norm, so the constant
        # c is calibrated to a per-element scale and the normalized residual
        # stays O(1) regardless of resolution (matches the reference sCM
        # implementations). sqrt(D) = sqrt(C*H*W) per sample.
        if self.use_tangent_norm:
            D_elem = y_sg[0].numel()
            y_sg_norm = y_sg.flatten(1).norm(dim=1) / math.sqrt(D_elem)
            y_sg_norm = y_sg_norm.view(-1, *([1] * (xt.ndim - 1)))
            y_sg = y_sg / (y_sg_norm + self.c_norm)

        residual = F_theta - F_theta_sg + y_sg
        residual_sq = residual.square()

        if self.use_adaptive_weight:
            # sCM/EDM2 adaptive weighting (per sample, EDM2 sign convention):
            #     L_b = (1/D) * exp(-logvar_b) * ||residual_b||^2 + logvar_b
            # where D = C*H*W is the per-sample data dimension. The 1/D
            # normalisation makes the learned scalar resolution-invariant.
            D = residual_sq[0].numel()
            logvar_b = logvar.view(B)
            res_sq_b = residual_sq.flatten(1).sum(dim=1)
            weighted_loss = ((1.0 / D) * torch.exp(-logvar_b) * res_sq_b + logvar_b).mean()
        else:
            weighted_loss = residual_sq.mean()

        # Prior weighting handled as a single global scalar on the loss. The
        # 1/tan(t) part of the paper's w(t)=1/(sigma_data*tan t) is already
        # folded into the cos structure of y_sg, so only the sigma_data factor
        # is handled here: divide_by_sigma=True keeps the full 1/sigma prior
        # (scale 1), divide_by_sigma=False cancels the sigma_data part (scale
        # sigma_data). A constant scale only rescales the gradient; it leaves
        # the logvar optimum unchanged.
        weight_scale = 1.0 if self.divide_by_sigma else sigma_data
        weighted_loss = weighted_loss * weight_scale

        mse = residual_sq.mean().detach().to(torch.float32)
        logvar_mean = logvar.mean().detach().to(torch.float32)
        r_warmup_t = torch.as_tensor(float(r_warmup), device=device)
        training_stats.report('Loss/mse', mse)
        training_stats.report('Loss/logvar', logvar_mean)
        training_stats.report('Loss/r_warmup', r_warmup_t)

        stats = dict(mse=mse, logvar=logvar_mean, r_warmup=r_warmup_t)
        return weighted_loss, stats

#----------------------------------------------------------------------------
