"""Codecs (DeepJSCC, SwinJSCC), image & latent classifiers, and channel.

Both codecs share a flat-K complex-latent interface:
    encode(x) -> z  [B, K] complex, unit average power
    decode(z) -> x_hat  [B, C, H, W]
so attacks/defences operate identically regardless of codec.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import power_normalize, to_real, to_complex


# ============================================================ channel
class Channel(nn.Module):
    def __init__(self, snr_db=10.0, kind="awgn"):
        super().__init__()
        self.snr_db = snr_db
        self.kind = kind

    def forward(self, z):  # z: [B, K] complex, unit power
        if self.kind == "rayleigh":
            h = torch.randn(*z.shape, 2, device=z.device) / math.sqrt(2)
            h = torch.complex(h[..., 0], h[..., 1])
            z = h * z
        snr = 10 ** (self.snr_db / 10.0)
        n_std = (1.0 / snr) ** 0.5
        noise = (torch.randn_like(z.real) + 1j * torch.randn_like(z.imag)) * (n_std / math.sqrt(2))
        y = z + noise
        if self.kind == "rayleigh":
            y = y * h.conj() / h.abs().square().clamp_min(1e-6)
        return y


# ============================================================ DeepJSCC (conv, residual)
class ResBlock(nn.Module):
    """Pre-activation residual block with GroupNorm (batch-independent, stable
    under channel noise)."""
    def __init__(self, ch, groups=8):
        super().__init__()
        g = min(groups, ch)
        self.n1 = nn.GroupNorm(g, ch)
        self.c1 = nn.Conv2d(ch, ch, 3, 1, 1)
        self.n2 = nn.GroupNorm(g, ch)
        self.c2 = nn.Conv2d(ch, ch, 3, 1, 1)
        self.a = nn.GELU()

    def forward(self, x):
        h = self.c1(self.a(self.n1(x)))
        h = self.c2(self.a(self.n2(h)))
        return x + h


class ConvEncoder(nn.Module):
    def __init__(self, in_ch, lat_hw, K, base=96):
        super().__init__()
        h, w = lat_hw
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, base, 4, 2, 1), nn.GELU(), ResBlock(base),
            nn.Conv2d(base, base * 2, 4, 2, 1), nn.GELU(), ResBlock(base * 2),
            nn.AdaptiveAvgPool2d((h, w)),
            nn.Conv2d(base * 2, base * 2, 3, 1, 1), nn.GELU(), ResBlock(base * 2),
        )
        self.ln = nn.LayerNorm(base * 2 * h * w)
        self.proj = nn.Linear(base * 2 * h * w, 2 * K)
        self.K = K

    def forward(self, x):
        f = self.body(x).flatten(1)
        return power_normalize(to_complex(self.proj(self.ln(f))))


class ConvDecoder(nn.Module):
    def __init__(self, out_ch, img_hw, lat_hw, K, base=96):
        super().__init__()
        self.h, self.w = lat_hw
        self.base = base * 2
        self.img_hw = img_hw
        self.unproj = nn.Linear(2 * K, self.base * self.h * self.w)
        self.body = nn.Sequential(
            ResBlock(self.base), nn.Conv2d(self.base, base * 2, 3, 1, 1), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="nearest"), ResBlock(base * 2),
            nn.Conv2d(base * 2, base, 3, 1, 1), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="nearest"), ResBlock(base),
            nn.Conv2d(base, out_ch, 3, 1, 1), nn.Sigmoid(),
        )

    def forward(self, z):
        f = self.unproj(to_real(z)).view(-1, self.base, self.h, self.w)
        x = self.body(f)
        return F.interpolate(x, size=self.img_hw, mode="bilinear", align_corners=False)


# ============================================================ SwinJSCC (compact)
def window_partition(x, ws):
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, C)


def window_reverse(win, ws, H, W):
    B = int(win.shape[0] / (H * W / ws / ws))
    x = win.view(B, H // ws, W // ws, ws, ws, -1)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, -1)


def _build_shift_mask(H, W, ws, shift):
    if shift == 0:
        return None
    img_mask = torch.zeros((1, H, W, 1))
    h_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
    w_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
    cnt = 0
    for h in h_slices:
        for w in w_slices:
            img_mask[:, h, w, :] = cnt
            cnt += 1
    mask_windows = window_partition(img_mask, ws).squeeze(-1)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)


class SwinBlock(nn.Module):
    """Compact Swin block: (shifted) window MSA with cyclic mask + MLP."""
    def __init__(self, dim, hw, ws=4, shift=0, heads=4):
        super().__init__()
        self.hw, self.ws, self.shift, self.heads = hw, ws, shift, heads
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        mask = _build_shift_mask(hw[0], hw[1], ws, shift)
        self.register_buffer("attn_mask", mask, persistent=False)

    def attn(self, win, nW):
        B_, N, C = win.shape
        qkv = self.qkv(win).reshape(B_, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        a = (q @ k.transpose(-2, -1)) * (C // self.heads) ** -0.5
        if self.attn_mask is not None:
            B = B_ // nW
            a = a.view(B, nW, self.heads, N, N) + self.attn_mask.unsqueeze(1).unsqueeze(0)
            a = a.view(-1, self.heads, N, N)
        a = a.softmax(-1)
        o = (a @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj(o)

    def forward(self, x):            # x: [B, H*W, C]
        H, W = self.hw
        B, L, C = x.shape
        nW = (H // self.ws) * (W // self.ws)
        s = x
        x = self.n1(x).view(B, H, W, C)
        if self.shift:
            x = torch.roll(x, (-self.shift, -self.shift), dims=(1, 2))
        win = window_partition(x, self.ws)
        win = self.attn(win, nW)
        x = window_reverse(win, self.ws, H, W)
        if self.shift:
            x = torch.roll(x, (self.shift, self.shift), dims=(1, 2))
        x = s + x.view(B, L, C)
        x = x + self.mlp(self.n2(x))
        return x


class SwinEncoder(nn.Module):
    def __init__(self, in_ch, lat_hw, K, dim=128, depth=6, ws=4):
        super().__init__()
        h, w = lat_hw
        self.h, self.w = h, w
        self.patch = nn.Sequential(nn.Conv2d(in_ch, dim, 4, 2, 1), nn.GELU(),
                                   nn.AdaptiveAvgPool2d((h, w)))
        self.blocks = nn.ModuleList([
            SwinBlock(dim, (h, w), ws=ws, shift=(ws // 2 if i % 2 else 0)) for i in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim * h * w, 2 * K)

    def forward(self, x):
        f = self.patch(x)
        B, C, h, w = f.shape
        t = f.flatten(2).transpose(1, 2)
        for blk in self.blocks:
            t = blk(t)
        t = self.norm(t).reshape(B, -1)
        z = to_complex(self.proj(t))
        return power_normalize(z)


class SwinDecoder(nn.Module):
    def __init__(self, out_ch, img_hw, lat_hw, K, dim=128, depth=6, ws=4):
        super().__init__()
        h, w = lat_hw
        self.h, self.w, self.dim, self.img_hw = h, w, dim, img_hw
        self.unproj = nn.Linear(2 * K, dim * h * w)
        self.blocks = nn.ModuleList([
            SwinBlock(dim, (h, w), ws=ws, shift=(ws // 2 if i % 2 else 0)) for i in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(dim, dim // 2, 3, 1, 1), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(dim // 2, out_ch, 3, 1, 1), nn.Sigmoid(),
        )

    def forward(self, z):
        t = self.unproj(to_real(z)).view(-1, self.h * self.w, self.dim)
        for blk in self.blocks:
            t = blk(t)
        t = self.norm(t).transpose(1, 2).reshape(-1, self.dim, self.h, self.w)
        x = self.head(t)
        return F.interpolate(x, size=self.img_hw, mode="bilinear", align_corners=False)


# ============================================================ classifiers
class ResClassifierBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 1, 1), nn.BatchNorm2d(out_ch), nn.ReLU(True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1), nn.BatchNorm2d(out_ch),
        )
        self.skip = nn.Identity() if in_ch == out_ch else nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, 1, 0), nn.BatchNorm2d(out_ch)
        )
        self.act = nn.ReLU(True)

    def forward(self, x):
        return self.act(self.conv(x) + self.skip(x))


class SmallResNet(nn.Module):
    """Image-domain classifier sitting after the JSCC decoder."""
    def __init__(self, in_ch, n_classes=10, base=64):
        super().__init__()
        self.net = nn.Sequential(
            ResClassifierBlock(in_ch, base), nn.MaxPool2d(2),
            ResClassifierBlock(base, base * 2), nn.MaxPool2d(2),
            ResClassifierBlock(base * 2, base * 4), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(base * 4, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class LatentClassifier(nn.Module):
    """Channel-symbol classifier for ROME (operates directly on received symbols Zc)."""
    def __init__(self, K, n_classes=10, ch=128):
        super().__init__()
        self.unproj = nn.Sequential(
            nn.Linear(2 * K, ch * 16),
            nn.LayerNorm(ch * 16),
            nn.GELU(),
        )
        self.ch = ch
        self.body = nn.Sequential(
            ResBlock(ch),
            ResBlock(ch),
            nn.Conv2d(ch, ch * 2, 3, 1, 1),
            nn.GELU(),
            ResBlock(ch * 2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch * 2, n_classes),
        )

    def forward(self, zc):
        f = self.unproj(to_real(zc)).view(-1, self.ch, 4, 4)
        return self.body(f)


# ============================================================ factory
class Codec(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c, h, w = cfg.img
        if cfg.codec == "deepjscc":
            self.enc = ConvEncoder(c, cfg.latent_hw, cfg.K)
            self.dec = ConvDecoder(c, (h, w), cfg.latent_hw, cfg.K)
        else:
            self.enc = SwinEncoder(c, cfg.latent_hw, cfg.K)
            self.dec = SwinDecoder(c, (h, w), cfg.latent_hw, cfg.K)
        self.channel = Channel(cfg_snr(cfg), channel_kind())

    def encode(self, x): return self.enc(x)
    def decode(self, z): return self.dec(z)

    def forward(self, x):            # full pass through channel (for training)
        z = self.enc(x)
        y = self.channel(z)
        return self.dec(y), z


def cfg_snr(cfg):
    import config as C
    return C.SNR_DB


def channel_kind():
    import config as C
    return C.CHANNEL


def build_codec(cfg):
    return Codec(cfg)


def build_classifier(cfg):
    return SmallResNet(cfg.img[0], cfg.n_classes)


def build_latent_classifier(cfg):
    return LatentClassifier(cfg.K, cfg.n_classes)
