"""Attacks, all measured on a common energy axis (latent-power units -> JSR dB).

Additive attacks (uniform, partial, fgsm, pgd) inject power ||delta||^2.
Destructive 'selective' progressively cancels the most classification-critical
symbols per unit energy using path-integrated margin gradients.

Each attack takes `latent_score_fn(zc) -> [B, n_classes]` (logits or log-probs)
so attacks operate natively on the active receiver pipeline.
"""
import torch
import torch.nn.functional as F
from utils import to_real, to_complex, extract_semantic_importance


def _apply(Z0, delta, keep, keyed, key_seed=None):
    if keyed:
        n, K = Z0.shape
        if key_seed is not None:
            gen = torch.Generator(device=Z0.device).manual_seed(int(key_seed))
            perm = torch.argsort(torch.rand(n, K, device=Z0.device, generator=gen), dim=1)
        else:
            perm = torch.argsort(torch.rand(n, K, device=Z0.device), dim=1)
        delta = torch.gather(delta, 1, perm)
        keep = torch.gather(keep, 1, perm)
    Zc = Z0 * keep + delta
    energy = ((delta.abs() ** 2).sum(1) + (Z0.abs() ** 2 * (1 - keep)).sum(1)).mean().item()
    return Zc, energy


def uniform(Z0, y, tgt_energy, latent_score_fn, n_classes=10, keyed=False, key_seed=None, bs=128):
    n, K = Z0.shape
    p = tgt_energy / K
    s = (p / 2) ** 0.5
    delta = s * (torch.randn(n, K, device=Z0.device) + 1j * torch.randn(n, K, device=Z0.device))
    return _apply(Z0, delta.to(Z0.dtype), torch.ones_like(Z0.real), keyed, key_seed=key_seed)


def partial(Z0, y, tgt_energy, latent_score_fn, n_classes=10, keyed=False, key_seed=None, rho=0.2, bs=128):
    n, K = Z0.shape
    nb = max(1, int(rho * K))
    p = tgt_energy / nb
    s = (p / 2) ** 0.5
    delta = torch.zeros(n, K, dtype=Z0.dtype, device=Z0.device)
    starts = torch.randint(0, K - nb + 1, (n,), device=Z0.device)
    offsets = torch.arange(nb, device=Z0.device)[None, :] + starts[:, None]
    noise = s * (torch.randn(n, nb, device=Z0.device) + 1j * torch.randn(n, nb, device=Z0.device))
    delta.scatter_(1, offsets, noise.to(Z0.dtype))
    return _apply(Z0, delta, torch.ones_like(Z0.real), keyed, key_seed=key_seed)


def fgsm(Z0, y, tgt_energy, latent_score_fn, n_classes=10, keyed=False, key_seed=None, bs=128):
    eps = tgt_energy ** 0.5
    deltas = []
    for i in range(0, len(Z0), bs):
        zr = to_real(Z0[i:i + bs]).detach().clone().requires_grad_(True)
        loss = F.cross_entropy(latent_score_fn(to_complex(zr)), y[i:i + bs])
        g, = torch.autograd.grad(loss, zr)
        dr = eps * g / (g.norm(dim=1, keepdim=True) + 1e-12)
        deltas.append(to_complex(dr.detach()))
    delta = torch.cat(deltas, dim=0)
    return _apply(Z0, delta, torch.ones_like(Z0.real), keyed, key_seed=key_seed)


def pgd(Z0, y, tgt_energy, latent_score_fn, n_classes=10, keyed=False, key_seed=None, steps=20, bs=128):
    """Full iterative L2 PGD with random ball initialization and best-loss tracking."""
    eps = tgt_energy ** 0.5
    alpha = 2.5 * eps / max(1, steps)
    deltas = []
    for i in range(0, len(Z0), bs):
        zr0 = to_real(Z0[i:i + bs]).detach()
        yb = y[i:i + bs]
        # Random uniform initialization inside L2 ball of radius eps
        u = torch.randn_like(zr0)
        u = u / (u.norm(dim=1, keepdim=True) + 1e-12)
        r = torch.rand(len(zr0), 1, device=zr0.device) ** (1.0 / zr0.shape[1])
        dr = eps * r * u

        best_dr = dr.clone()
        best_loss = torch.full((len(zr0),), -float("inf"), device=zr0.device)

        for _ in range(steps):
            zr = (zr0 + dr).detach().clone().requires_grad_(True)
            ce = F.cross_entropy(latent_score_fn(to_complex(zr)), yb, reduction="none")
            better = ce.detach() > best_loss
            best_loss = torch.where(better, ce.detach(), best_loss)
            best_dr = torch.where(better[:, None], dr, best_dr)

            g, = torch.autograd.grad(ce.sum(), zr)
            dr = dr + alpha * g / (g.norm(dim=1, keepdim=True) + 1e-12)
            dr = dr * (eps / (dr.norm(dim=1, keepdim=True) + 1e-12)).clamp(max=1.0)

        with torch.no_grad():
            ce_final = F.cross_entropy(latent_score_fn(to_complex(zr0 + dr)), yb, reduction="none")
            better = ce_final > best_loss
            best_dr = torch.where(better[:, None], dr, best_dr)
        deltas.append(to_complex(best_dr.detach()))

    delta = torch.cat(deltas, dim=0)
    return _apply(Z0, delta, torch.ones_like(Z0.real), keyed, key_seed=key_seed)


def selective(Z0, y, tgt_energy, latent_score_fn, n_classes=10, keyed=False, key_seed=None,
              stages=4, ig_steps=2, bs=128):
    """Progressive selective cancellation of classification-critical symbols.

    Splits the energy budget across `stages` rounds; at each round, recomputes
    path-integrated margin drop per unit symbol power on the surviving representation
    Z0 * keep and greedily cancels the highest-efficiency surviving symbols.
    """
    n, K = Z0.shape
    if tgt_energy <= 0:
        return Z0.clone(), 0.0

    pw0 = Z0.abs() ** 2
    keep = torch.ones(n, K, device=Z0.device)
    removed_e = torch.zeros(n, device=Z0.device)

    for st in range(1, max(1, stages) + 1):
        stage_tgt = tgt_energy * (st / max(1, stages))
        rem_budget = (stage_tgt - removed_e).clamp_min(0.0)
        if (rem_budget <= 0).all():
            break

        Z_cur = Z0 * keep
        eff = extract_semantic_importance(
            latent_score_fn, Z_cur, y, n_classes, ig_steps=ig_steps, bs=bs
        )
        eff = eff.masked_fill(keep < 0.5, -1e9)
        order = eff.argsort(1, descending=True)

        pw_cur = pw0 * keep
        ordered_pw = torch.gather(pw_cur, 1, order)
        cum = ordered_pw.cumsum(1)

        need = rem_budget > 0
        take = cum < rem_budget[:, None]
        take = torch.cat([need[:, None], take[:, :-1]], dim=1)
        take &= (torch.gather(keep, 1, order) > 0.5)

        keep_stage = torch.ones_like(keep).scatter_(1, order, (~take).float())
        keep = keep * keep_stage
        removed_e = (pw0 * (1.0 - keep)).sum(1)
        if (removed_e >= tgt_energy).all():
            break

    return _apply(Z0, torch.zeros_like(Z0), keep, keyed, key_seed=key_seed)


REGISTRY = {"uniform": uniform, "partial": partial, "fgsm": fgsm, "pgd": pgd, "selective": selective}
