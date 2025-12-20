# cf_augment.py
import torch

@torch.no_grad()
def cf_noise_view(x: torch.Tensor, noise_std: float = 0.02, per_token: bool = True):
    """
    Label-preserving counterfactual (invariant view)
    x: [B, 2, D]  (token0=TF, token1=Target)
    """
    if per_token:
        noise = torch.randn_like(x) * noise_std
    else:
        # one noise per sample
        noise = torch.randn(x.size(0), 1, x.size(2), device=x.device, dtype=x.dtype) * noise_std
        noise = noise.repeat(1, x.size(1), 1)
    return x + noise


@torch.no_grad()
def cf_dropout_view(x: torch.Tensor, drop_prob: float = 0.05):
    """
    Label-preserving counterfactual: randomly mask some embedding dims (like feature dropout)
    """
    if drop_prob <= 0:
        return x
    mask = (torch.rand_like(x) > drop_prob).to(x.dtype)
    return x * mask


@torch.no_grad()
def cf_mixup_view(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2):
    """
    Label-preserving-ish: mixup within the batch (better for robustness)
    x: [B, 2, D], y: [B]
    returns x_mix, y_a, y_b, lam
    """
    if alpha <= 0:
        return x, y, y, 1.0

    lam = torch.distributions.Beta(alpha, alpha).sample().item()
    idx = torch.randperm(x.size(0), device=x.device)
    x_mix = lam * x + (1 - lam) * x[idx]
    y_a = y
    y_b = y[idx]
    return x_mix, y_a, y_b, lam


@torch.no_grad()
def cf_hard_negative_swap(x: torch.Tensor):
    """
    Label-flipping style (for contrastive only, NOT recommended to keep BCE label)
    Swap target token among batch to create hard negatives for contrastive separation.
    x: [B, 2, D]
    """
    idx = torch.randperm(x.size(0), device=x.device)
    x_cf = x.clone()
    # keep TF token, swap Target token
    x_cf[:, 1, :] = x[idx, 1, :]
    return x_cf
