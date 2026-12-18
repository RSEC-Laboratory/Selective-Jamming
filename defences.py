"""Defences: SecDiff (source-domain DDPM + PiGDM masked guidance),
ROME (latent L2-AT base ensemble + MPD with LPPG), and keyed interleaving.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import (DIFFUSION_T, SECDIFF_STEPS, SECDIFF_MASK_W,
                    ROME_JSR_BANDS, ROME_AT_PGD_STEPS)
from models import ResBlock, build_latent_classifier
from utils import to_real, to_complex, jsr_db_to_energy


# ======================================================= SecDiff (Zhao et al., JSAC 2026)
def _temb(t, d=64):
    half = d // 2
    f = torch.exp(torch.arange(half, device=t.device) * -(math.log(1e4) / (half - 1)))
    a = t[:, None].float() * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class _UNetResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, tdim=64):
        super().__init__()
        self.n1 = nn.GroupNorm(min(8, in_ch), in_ch)
        self.c1 = nn.Conv2d(in_ch, out_ch, 3, 1, 1)
        self.tp = nn.Linear(tdim, out_ch)
        self.n2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.c2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)
        self.act = nn.SiLU()

    def forward(self, x, te):
        h = self.c1(self.act(self.n1(x))) + self.tp(te)[:, :, None, None]
        h = self.c2(self.act(self.n2(h)))
        return self.skip(x) + h


class SourceUNet(nn.Module):
    """Compact source-domain UNet score/noise model for MNIST (28x28) & CIFAR-10 (32x32)."""
    def __init__(self, in_ch, ch=48):
        super().__init__()
        self.in_conv = nn.Conv2d(in_ch, ch, 3, 1, 1)
        self.d1 = _UNetResBlock(ch, ch)
        self.down1 = nn.Conv2d(ch, ch * 2, 4, 2, 1)
        self.d2 = _UNetResBlock(ch * 2, ch * 2)
        self.down2 = nn.Conv2d(ch * 2, ch * 2, 4, 2, 1)
        self.mid1 = _UNetResBlock(ch * 2, ch * 2)
        self.mid2 = _UNetResBlock(ch * 2, ch * 2)
        self.u2 = _UNetResBlock(ch * 4, ch * 2)
        self.up_proj = nn.Conv2d(ch * 2, ch, 1)
        self.u1 = _UNetResBlock(ch * 2, ch)
        self.out = nn.Sequential(nn.GroupNorm(min(8, ch), ch), nn.SiLU(), nn.Conv2d(ch, in_ch, 3, 1, 1))

    def forward(self, x, t):
        te = _temb(t)
        h0 = self.in_conv(x)
        h1 = self.d1(h0, te)
        h2 = self.d2(self.down1(h1), te)
        hm = self.mid2(self.mid1(self.down2(h2), te), te)
        u2 = F.interpolate(hm, size=h2.shape[-2:], mode="nearest")
        u2 = self.u2(torch.cat([u2, h2], dim=1), te)
        u1 = F.interpolate(self.up_proj(u2), size=h1.shape[-2:], mode="nearest")
        u1 = self.u1(torch.cat([u1, h1], dim=1), te)
        return self.out(u1)


class SecDiff:
    """Source-domain VP-DDPM with power-based anomaly masking and PiGDM hybrid
    masked/unmasked pseudoinverse guidance (Zhao et al., IEEE JSAC 2026)."""
    def __init__(self, img_shape, dev, T=DIFFUSION_T):
        self.img_shape, self.dev, self.T = img_shape, dev, T
        self.eps = SourceUNet(img_shape[0]).to(dev)
        self.betas = torch.linspace(1e-4, 2e-2, T, device=dev)
        self.alphas = 1 - self.betas
        self.abar = torch.cumprod(self.alphas, 0)
        self.p_med = 0.75

    def q_sample(self, x0, t, noise):
        a = self.abar[t].sqrt().view(-1, 1, 1, 1)
        b = (1 - self.abar[t]).sqrt().view(-1, 1, 1, 1)
        return a * x0 + b * noise

    def calibrate_power(self, codec, loader, n_max=1024):
        codec.eval()
        pws = []
        seen = 0
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(self.dev)
                z_rx = codec.channel(codec.encode(x))
                pws.append((z_rx.abs() ** 2).reshape(-1))
                seen += len(x)
                if seen >= n_max:
                    break
        self.p_med = float(torch.cat(pws).median().clamp_min(1e-3).item())

    def train_on(self, loader, epochs, lr=2e-4, log=lambda *a: None):
        opt = torch.optim.Adam(self.eps.parameters(), lr)
        self.eps.train()
        for ep in range(epochs):
            tot, seen = 0.0, 0
            for x, _ in loader:
                x0 = 2.0 * x.to(self.dev) - 1.0  # [-1, 1] for VP-DDPM
                t = torch.randint(0, self.T, (len(x0),), device=self.dev)
                noise = torch.randn_like(x0)
                loss = F.mse_loss(self.eps(self.q_sample(x0, t, noise), t), noise)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.eps.parameters(), 1.0)
                opt.step()
                tot += loss.item() * len(x0)
                seen += len(x0)
            if ep % 10 == 0 or ep == epochs - 1:
                log(f"    [secdiff] ep{ep} mse {tot / max(seen, 1):.4f}")
        self.eps.eval()

    def detect_mask(self, Zc):
        """Return binary mask M in {0, 1}^K (1 = clean, 0 = jammed or cancelled)."""
        pw = Zc.abs() ** 2
        med = pw.median(dim=1, keepdim=True).values.clamp(min=0.5 * self.p_med, max=2.0 * self.p_med)
        jammed = (pw > 5.5 * med) | (pw <= 1e-3)
        return (~jammed).float()

    def _recover_batch(self, Zc, codec, steps=SECDIFF_STEPS, w=SECDIFF_MASK_W, eta=0.5):
        self.eps.eval()
        codec.eval()
        B = len(Zc)
        M = self.detect_mask(Zc)  # [B, K]

        with torch.no_grad():
            d_unmasked = 2.0 * codec.decode(Zc) - 1.0
            d_masked = 2.0 * codec.decode(M * Zc) - 1.0

        ts = np.unique(np.linspace(0, self.T - 1, steps).round().astype(int))[::-1].tolist()
        if ts[-1] != 0:
            ts.append(0)

        x = torch.randn(B, *self.img_shape, device=self.dev)
        for idx, t in enumerate(ts):
            tt = torch.full((B,), t, device=self.dev, dtype=torch.long)
            ab = self.abar[t]

            with torch.enable_grad():
                x_in = x.detach().requires_grad_(True)
                eps = self.eps(x_in, tt)
                x0_hat = (x_in - (1 - ab).sqrt() * eps) / ab.sqrt()
                x0_clamped = x0_hat.clamp(-1.5, 1.5)

                with torch.no_grad():
                    x0_01 = ((x0_clamped + 1.0) * 0.5).clamp(0.0, 1.0)
                    z_hat = codec.encode(x0_01)
                    res_u = d_unmasked - (2.0 * codec.decode(z_hat) - 1.0)
                    res_m = d_masked - (2.0 * codec.decode(M * z_hat) - 1.0)
                    res_w = w * res_m + (1.0 - w) * res_u

                # PiGDM vector-Jacobian product through score network only (Eq. 32 & 39)
                vjp, = torch.autograd.grad((x0_hat * res_w).sum(), x_in)

            # Scale by sqrt(abar_t) so early steps (small sqrt(abar_t)) do not overshoot
            guid = (ab.sqrt() * vjp.detach()).clamp(-0.5, 0.5)
            x0_clean = x0_clamped.detach()
            eps_det = eps.detach()

            if idx + 1 < len(ts):
                ap = self.abar[ts[idx + 1]]
                sigma = eta * ((1 - ap) / (1 - ab) * (1 - ab / ap)).clamp_min(0.0).sqrt()
                dir_xt = (1 - ap - sigma ** 2).clamp_min(0.0).sqrt() * eps_det
                x = ap.sqrt() * x0_clean + dir_xt + sigma * torch.randn_like(x) + guid
            else:
                x = (x0_clean + 0.5 * guid).clamp(-1.0, 1.0)

        return ((x + 1.0) * 0.5).clamp(0.0, 1.0)

    def recover(self, Zc, codec, steps=SECDIFF_STEPS, w=SECDIFF_MASK_W, bs=128):
        """Recover clean source images in [0, 1] from attacked latents Zc."""
        return torch.cat(
            [self._recover_batch(Zc[i:i + bs], codec, steps=steps, w=w) for i in range(0, len(Zc), bs)],
            dim=0,
        )

    def state_dict(self):
        return {"eps": self.eps.state_dict(), "p_med": self.p_med}

    def load_state_dict(self, sd):
        if isinstance(sd, dict) and "eps" in sd:
            self.eps.load_state_dict(sd["eps"])
            self.p_med = float(sd.get("p_med", 0.75))
        else:
            self.eps.load_state_dict(sd)
        self.eps.eval()


# ======================================================= ROME (Zhou et al., TWC 2026)
class LPPG(nn.Module):
    """Lp-Pooling Group (Fig. 6 & Eq. 14): extracts l1, l2, l_inf, and -l_inf(-) features
    across each base classifier's prediction probability vector."""
    def __init__(self, n_members, n_classes):
        super().__init__()
        c_in = 4 * n_members
        self.conv = nn.Sequential(
            nn.Conv1d(c_in, 64, 3, 1, 1), nn.GELU(),
            nn.Conv1d(64, 64, 3, 1, 1), nn.GELU(),
        )
        self.glob = nn.Linear(4 * n_members, 32)
        self.proj = nn.Linear(64 + 32, 64)

    def forward(self, P):  # P: [B, N, C]
        avg = F.avg_pool1d(P, 3, stride=1, padding=1)
        pow2 = F.avg_pool1d(P.square(), 3, stride=1, padding=1).clamp_min(1e-12).sqrt()
        mx = F.max_pool1d(P, 3, stride=1, padding=1)
        mn = -F.max_pool1d(-P, 3, stride=1, padding=1)
        local = self.conv(torch.cat([avg, pow2, mx, mn], dim=1)).mean(dim=-1)  # [B, 64]

        g_l1 = P.mean(dim=-1)
        g_l2 = P.square().mean(dim=-1).clamp_min(1e-12).sqrt()
        g_mx = P.max(dim=-1).values
        g_mn = P.min(dim=-1).values
        glob = F.gelu(self.glob(torch.cat([g_l1, g_l2, g_mx, g_mn], dim=1)))
        return F.gelu(self.proj(torch.cat([local, glob], dim=1)))


class MPD(nn.Module):
    """Multi-Level Perturbation Detector D_beta(y_hat, P) predicting jamming power level."""
    def __init__(self, K, n_members, n_classes):
        super().__init__()
        self.sig_unproj = nn.Sequential(
            nn.Linear(2 * K, 64 * 16), nn.LayerNorm(64 * 16), nn.GELU(),
        )
        self.sig_body = nn.Sequential(
            ResBlock(64), ResBlock(64), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.lppg = LPPG(n_members, n_classes)
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, n_members),
        )

    def forward(self, zc, P):
        f_sig = self.sig_body(self.sig_unproj(to_real(zc)).view(-1, 64, 4, 4))
        f_p = self.lppg(P)
        return self.head(torch.cat([f_sig, f_p], dim=1))


class RomeEnsemble:
    """Latent-domain Robust Model Ensembling:
    N base classifiers trained with latent L2 PGD across power intervals,
    adaptively weighted at inference by MPD(y_hat, P) (Zhou et al., IEEE TWC 2026).
    """
    def __init__(self, cfg, dev, jsr_bands=ROME_JSR_BANDS):
        self.dev = dev
        self.jsr_bands = jsr_bands
        self.members = [build_latent_classifier(cfg).to(dev) for _ in jsr_bands]
        self.mpd = MPD(cfg.K, len(jsr_bands), cfg.n_classes).to(dev)

    def _pgd_latent(self, score_fn, z0, y, eps, steps=ROME_AT_PGD_STEPS):
        if eps <= 0:
            return z0
        alpha = 2.5 * eps / steps
        zr0 = to_real(z0).detach()
        # Random start uniformly inside L2 ball of radius eps
        u = torch.randn_like(zr0)
        u = u / (u.norm(dim=1, keepdim=True) + 1e-12)
        r = torch.rand(len(zr0), 1, device=zr0.device) ** (1.0 / zr0.shape[1])
        dr = eps * r * u
        for _ in range(steps):
            zr = (zr0 + dr).detach().clone().requires_grad_(True)
            loss = F.cross_entropy(score_fn(to_complex(zr)), y)
            g, = torch.autograd.grad(loss, zr)
            dr = dr + alpha * g / (g.norm(dim=1, keepdim=True) + 1e-12)
            dr = dr * (eps / (dr.norm(dim=1, keepdim=True) + 1e-12)).clamp(max=1.0)
        return to_complex((zr0 + dr).detach())

    def train_all(self, codec, loader, epochs, lr=4e-4, log=lambda *a: None):
        codec.eval()
        # Step 1: train base classifiers sequentially across jamming power intervals (Sec. III-B2)
        for mi, (clf, band) in enumerate(zip(self.members, self.jsr_bands)):
            if mi > 0:
                clf.load_state_dict(self.members[mi - 1].state_dict())
            opt = torch.optim.Adam(clf.parameters(), lr)
            clf.train()
            for ep in range(epochs):
                for x, y in loader:
                    x, y = x.to(self.dev), y.to(self.dev)
                    with torch.no_grad():
                        z_clean = codec.encode(x)
                        p_sig = float((z_clean.abs() ** 2).sum(1).mean().item())
                        z_rx = codec.channel(z_clean)
                    if band is None:
                        z_in = z_rx
                    else:
                        jsr = float(np.random.uniform(band[0], band[1]))
                        eps = jsr_db_to_energy(jsr, p_sig) ** 0.5
                        z_in = self._pgd_latent(clf, z_rx, y, eps)
                    loss = F.cross_entropy(clf(z_in), y)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
                    opt.step()
            clf.eval()
            log(f"    [rome] member {mi} (band={band}) trained")

        # Step 2: train MPD with LPPG across clean + PGD-jammed power levels (Alg. 1)
        for m in self.members:
            m.eval()
        opt_m = torch.optim.Adam(self.mpd.parameters(), lr)
        self.mpd.train()
        n_levels = len(self.jsr_bands)
        for ep in range(epochs):
            tot, seen = 0.0, 0
            for x, y in loader:
                x, y = x.to(self.dev), y.to(self.dev)
                with torch.no_grad():
                    z_clean = codec.encode(x)
                    p_sig = float((z_clean.abs() ** 2).sum(1).mean().item())
                    z_rx = codec.channel(z_clean)
                lvl = int(np.random.randint(0, n_levels))
                band = self.jsr_bands[lvl]
                if band is None:
                    z_in = z_rx
                else:
                    jsr = float(np.random.uniform(band[0], band[1]))
                    eps = jsr_db_to_energy(jsr, p_sig) ** 0.5
                    # 70% agent PGD on G0, 30% adaptive PGD on MPD itself (Sec. III-D2)
                    if np.random.rand() < 0.7:
                        z_in = self._pgd_latent(self.members[0], z_rx, y, eps)
                    else:
                        def _mpd_lvl_loss_score(z_var):
                            P_var = torch.stack([F.softmax(m(z_var), 1) for m in self.members], dim=1)
                            return self.mpd(z_var, P_var)
                        target_lvl = torch.full((len(x),), lvl, device=self.dev, dtype=torch.long)
                        z_in = self._pgd_latent(_mpd_lvl_loss_score, z_rx, target_lvl, eps, steps=3)
                with torch.no_grad():
                    P = torch.stack([F.softmax(m(z_in), 1) for m in self.members], dim=1)
                target = torch.full((len(x),), lvl, device=self.dev, dtype=torch.long)
                loss = F.cross_entropy(self.mpd(z_in, P), target)
                opt_m.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.mpd.parameters(), 1.0)
                opt_m.step()
                tot += loss.item() * len(x)
                seen += len(x)
            if ep % 10 == 0 or ep == epochs - 1:
                log(f"    [rome-mpd] ep{ep} ce {tot / max(seen, 1):.4f}")
        self.mpd.eval()

    def eval(self):
        for m in self.members:
            m.eval()
        self.mpd.eval()

    def probs(self, Zc):
        """Differentiable adaptive ensemble probability p_E = S(p_d)^T P (Eq. 11)."""
        P = torch.stack([F.softmax(m(Zc), 1) for m in self.members], dim=1)  # [B, N, C]
        w = F.softmax(self.mpd(Zc, P), dim=1)                                # [B, N]
        return (w.unsqueeze(-1) * P).sum(dim=1)                              # [B, C]

    def log_probs(self, Zc):
        return torch.log(self.probs(Zc).clamp_min(1e-30))

    @torch.no_grad()
    def predict(self, Zc, bs=128):
        self.eval()
        return torch.cat([self.probs(Zc[i:i + bs]).argmax(1) for i in range(0, len(Zc), bs)], dim=0)

    def state_dict(self):
        return {"members": [m.state_dict() for m in self.members], "mpd": self.mpd.state_dict()}

    def load_state_dict(self, sd):
        if isinstance(sd, dict) and "members" in sd:
            for m, msd in zip(self.members, sd["members"]):
                m.load_state_dict(msd)
                m.eval()
            self.mpd.load_state_dict(sd["mpd"])
            self.mpd.eval()
        else:
            for m, msd in zip(self.members, sd):
                m.load_state_dict(msd)
                m.eval()
