"""Generate the 10-class per-symbol latent importance figure from any trained checkpoint.

Usage (on the machine holding checkpoints/):
    python plot_importance_from_ckpt.py --tag deepjscc_mnist_r12_s0 --n-per-class 100
"""
import argparse
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import Config
from models import build_codec, build_classifier
from data import get_loaders
from utils import to_real, to_complex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="deepjscc_mnist_r12_s0")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--n-per-class", type=int, default=100)
    ap.add_argument("--out", default="plots/latent_importance_10classes.png")
    args = ap.parse_args()

    codec_name, ds, r_str, s_str = args.tag.split("_")
    cfg = Config(codec=codec_name, rate=int(r_str[1:]), dataset=ds, seed=int(s_str[1:]))
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    codec = build_codec(cfg).to(dev)
    clf = build_classifier(cfg).to(dev)
    codec.load_state_dict(torch.load(os.path.join(args.ckpt_dir, f"{args.tag}_codec.pt"), map_location=dev, weights_only=True))
    clf.load_state_dict(torch.load(os.path.join(args.ckpt_dir, f"{args.tag}_clf.pt"), map_location=dev, weights_only=True))
    codec.eval()
    clf.eval()

    _, test_loader = get_loaders(cfg.dataset, 128)
    xs_by_c = {c: [] for c in range(10)}
    for x, y in test_loader:
        for xi, yi in zip(x, y):
            c = int(yi.item())
            if len(xs_by_c[c]) < args.n_per_class:
                xs_by_c[c].append(xi)
        if all(len(v) >= args.n_per_class for v in xs_by_c.values()):
            break

    def score_fn(zc):
        return clf(codec.decode(zc))

    fig, axes = plt.subplots(10, 1, figsize=(10.5, 12.0), sharex=True)
    colors = plt.cm.tab10.colors
    K = cfg.K
    ks = np.arange(K)

    for c in range(10):
        xc = torch.stack(xs_by_c[c]).to(dev)
        yb = torch.full((len(xc),), c, device=dev, dtype=torch.long)
        with torch.no_grad():
            z = codec.channel(codec.encode(xc))
        zr = to_real(z).detach().requires_grad_(True)
        scores = score_fn(to_complex(zr))
        oh = torch.nn.functional.one_hot(yb, 10).bool()
        margin = scores[torch.arange(len(yb), device=dev), yb] - scores.masked_fill(oh, -1e9).max(1).values
        g, = torch.autograd.grad(margin.sum(), zr)
        attrib = (g[:, :K] * zr[:, :K] + g[:, K:] * zr[:, K:]).abs().detach().cpu().numpy()

        mean_curve = attrib.mean(axis=0)
        ax = axes[c]
        for row in attrib:
            ax.plot(ks, row, color=colors[c], alpha=0.07, lw=0.7)
        ax.plot(ks, mean_curve, color="black", lw=1.25)

        thresh = 0.5 * mean_curve.max()
        above = mean_curve >= thresh
        in_seg, start = False, 0
        for i, flag in enumerate(above):
            if flag and not in_seg:
                start, in_seg = i, True
            elif not flag and in_seg:
                ax.axvspan(start - 0.5, i - 0.5, color="gray", alpha=0.22, lw=0)
                in_seg = False
        if in_seg:
            ax.axvspan(start - 0.5, K - 0.5, color="gray", alpha=0.22, lw=0)

        ax.set_ylabel(f"class {c}", rotation=0, ha="right", va="center", fontsize=8.5, labelpad=8)
        ax.set_yticks([])
        ax.set_xlim(0, K - 1)

    axes[0].set_title(
        f"Per-symbol latent importance ({args.n_per_class} samples/class; shaded >= 0.5x class-mean peak; "
        f"{cfg.codec}, {cfg.dataset.upper()}, 1/{cfg.rate})",
        fontsize=10.5,
    )
    axes[-1].set_xlabel(f"Latent symbol index (0..{K-1})")
    fig.text(0.015, 0.5, "|margin contribution|", va="center", rotation="vertical", fontsize=10)
    plt.tight_layout(rect=[0.03, 0, 1, 1])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
