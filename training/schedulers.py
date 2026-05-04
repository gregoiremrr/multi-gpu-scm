import numpy as np

#----------------------------------------------------------------------------
# Schedulers used by the training loop. Each takes (cur_nimg, batch_size, ...)
# and returns the learning rate for the *next* optimizer step.

def constant_lr(cur_nimg, batch_size, base_lr=1e-4, warmup_nimg=0):
    """Constant LR with optional linear warm-up over the first `warmup_nimg` images.
    Default sCM schedule: no warm-up, lr=1e-4 throughout."""
    if warmup_nimg > 0 and cur_nimg < warmup_nimg:
        return base_lr * cur_nimg / warmup_nimg
    return base_lr

def cosine_lr(cur_nimg, batch_size, base_lr=1e-3, total_nimg=200_000*512, warmup_nimg=5_000*512):
    if cur_nimg < warmup_nimg:
        return base_lr * cur_nimg / warmup_nimg
    progress = (cur_nimg - warmup_nimg) / (total_nimg - warmup_nimg)
    return base_lr * 0.5 * (1 + np.cos(np.pi * progress))

#----------------------------------------------------------------------------
