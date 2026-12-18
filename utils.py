"""Shared helpers: seeding, atomic persistence, power normalization, complex<->real, importance, JSR."""
import os
import random
import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(obj, path: str):
    """Write a PyTorch checkpoint atomically via a temp file + os.replace."""
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def power_normalize(z: torch.Tensor) -> torch.Tensor:
    """Normalize a complex latent [B, K] to unit average power per symbol."""
    p = (z.abs() ** 2).mean(dim=1, keepdim=True).clamp_min(1e-12)
    return z / p.sqrt()


def to_real(zc: torch.Tensor) -> torch.Tensor:
    """[B, K] complex -> [B, 2K] real (real half then imag half)."""
    return torch.cat([zc.real, zc.imag], dim=1)


def to_complex(zr: torch.Tensor) -> torch.Tensor:
    """[B, 2K] real -> [B, K] complex."""
    K = zr.shape[1] // 2
    return torch.complex(zr[:, :K].contiguous(), zr[:, K:].contiguous())


def signal_power(zc: torch.Tensor) -> float:
    """Mean total latent power per sample (= K when unit-normalized)."""
    return (zc.abs() ** 2).sum(1).mean().item()


def energy_to_jsr_db(energy, p_sig: float):
    """Convert injected/removed jamming energy to JSR in dB (ratio to signal power)."""
    e = np.asarray(energy, dtype=float)
    return np.where(e > 0, 10.0 * np.log10(e / p_sig), -np.inf)


def jsr_db_to_energy(jsr_db: float, p_sig: float) -> float:
    return (10.0 ** (jsr_db / 10.0)) * p_sig


def extract_semantic_importance(latent_score_fn, zc, y, n_classes, ig_steps=4, bs=128):
    """Score each latent symbol's classification importance per unit energy.

    Uses path-integrated margin gradients (Integrated Gradients along the
    cancellation path 0 -> zc) normalized by symbol power |z_k|^2 so that
    cost-efficient margin-supporting symbols rank highest:

        IG_k(z) = ( (1/M) * sum_m grad_{z_k} margin(alpha_m * z) ) . z_k
        score_k = IG_k(z) / (|z_k|^2 + tau)

    Positive values indicate symbols whose removal drops the true-class margin
    most per unit of cancelled signal energy. Returns [B, K] efficiency scores.
    """
    dev = zc.device
    outs = []
    alphas = [(m + 0.5) / ig_steps for m in range(ig_steps)]
    for i in range(0, len(zc), bs):
        zr = to_real(zc[i:i + bs]).detach()
        yb = y[i:i + bs]
        r = torch.arange(len(yb), device=dev)
        one_hot = F.one_hot(yb, n_classes).bool()
        grad_acc = torch.zeros_like(zr)

        for alpha in alphas:
            z_step = (alpha * zr).detach().requires_grad_(True)
            scores = latent_score_fn(to_complex(z_step))
            margin = scores[r, yb] - scores.masked_fill(one_hot, -1e9).max(1).values
            g, = torch.autograd.grad(margin.sum(), z_step)
            grad_acc += g.detach()

        grad_avg = grad_acc / len(alphas)
        K = zr.shape[1] // 2
        ig_contrib = grad_avg[:, :K] * zr[:, :K] + grad_avg[:, K:] * zr[:, K:]
        pw = zr[:, :K].square() + zr[:, K:].square()
        eff = ig_contrib / (pw + 1e-3)
        outs.append(eff)
    return torch.cat(outs, dim=0)


def margin_importance_order(latent_score_fn, zc, y, n_classes, ig_steps=4, bs=128):
    """Return [B, K] descending symbol indices ranked by semantic importance efficiency."""
    return extract_semantic_importance(
        latent_score_fn, zc, y, n_classes, ig_steps=ig_steps, bs=bs
    ).argsort(1, descending=True)
