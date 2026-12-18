"""Per-config training: codec + classifier, SecDiff source prior, ROME + MPD.
Every artifact is checkpointed atomically and skipped if already present."""
import os
import math
import torch
import torch.nn.functional as F
from models import build_codec, build_classifier
from defences import SecDiff, RomeEnsemble
from data import get_loaders
from utils import set_seed, atomic_torch_save
import config as C


def _ck(ckpt_dir, tag, name):
    return os.path.join(ckpt_dir, f"{tag}_{name}.pt")


@torch.no_grad()
def _test_acc(codec, clf, el, device, n=2000):
    codec.eval()
    clf.eval()
    correct = seen = 0
    mse_sum = 0.0
    for x, y in el:
        x, y = x.to(device), y.to(device)
        xhat, _ = codec(x)
        correct += (clf(xhat).argmax(1) == y).sum().item()
        mse_sum += F.mse_loss(xhat, x, reduction="sum").item() / x[0].numel()
        seen += len(y)
        if seen >= n:
            break
    return correct / max(seen, 1), mse_sum / max(seen, 1)


def train_codec_clf(cfg, device, budget, ckpt_dir, log):
    codec = build_codec(cfg).to(device)
    clf = build_classifier(cfg).to(device)
    cpath, clpath = _ck(ckpt_dir, cfg.tag, "codec"), _ck(ckpt_dir, cfg.tag, "clf")
    tl, el = get_loaders(cfg.dataset, budget.batch)
    if os.path.exists(cpath) and os.path.exists(clpath):
        codec.load_state_dict(torch.load(cpath, map_location=device, weights_only=True))
        clf.load_state_dict(torch.load(clpath, map_location=device, weights_only=True))
        codec.eval()
        clf.eval()
        log(f"  [codec/clf] loaded {cfg.tag}")
        return codec, clf, el

    # End-to-end JSCC training: classification + pixel reconstruction so D_phi ~= (H o E_theta)^+
    params = list(codec.parameters()) + list(clf.parameters())
    opt = torch.optim.Adam(params, budget.lr)
    warm = max(1, budget.warmup_epochs)
    total = max(warm + 1, budget.train_epochs)

    def _lr(ep):                                    # linear warmup -> cosine decay
        if ep < warm:
            return (ep + 1) / warm
        t = (ep - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * t))

    sch = torch.optim.lr_scheduler.LambdaLR(opt, _lr)
    codec.train()
    clf.train()
    for ep in range(budget.train_epochs):
        tot_ce = tot_mse = 0.0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            xhat, _ = codec(x)                 # dec(channel(enc(x)))
            ce = F.cross_entropy(clf(xhat), y)
            mse = F.mse_loss(xhat, x)
            loss = ce + budget.mse_weight * mse
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, budget.grad_clip)
            opt.step()
            tot_ce += ce.item()
            tot_mse += mse.item()
        sch.step()
        if ep % 20 == 0 or ep == budget.train_epochs - 1:
            log(f"  [train] {cfg.tag} ep{ep} ce {tot_ce/len(tl):.4f} mse {tot_mse/len(tl):.4f}")

    acc, mse = _test_acc(codec, clf, el, device)
    log(f"  [codec/clf] trained {cfg.tag}  clean acc={acc:.3f}  mse={mse:.4f}")
    codec.eval()
    clf.eval()
    atomic_torch_save(codec.state_dict(), cpath)
    atomic_torch_save(clf.state_dict(), clpath)
    return codec, clf, el


def train_secdiff(cfg, codec, device, budget, ckpt_dir, log):
    sd = SecDiff(cfg.img, device)
    path = _ck(ckpt_dir, cfg.tag, "secdiff")
    if os.path.exists(path):
        sd.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        log(f"  [secdiff] loaded {cfg.tag}")
        return sd
    tl, _ = get_loaders(cfg.dataset, budget.batch)
    sd.calibrate_power(codec, tl)
    sd.train_on(tl, budget.diff_epochs, log=log)
    atomic_torch_save(sd.state_dict(), path)
    log(f"  [secdiff] trained+saved {cfg.tag}")
    return sd


def train_rome(cfg, codec, device, budget, ckpt_dir, log):
    rome = RomeEnsemble(cfg, device, C.ROME_JSR_BANDS)
    path = _ck(ckpt_dir, cfg.tag, "rome")
    if os.path.exists(path):
        rome.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        rome.eval()
        log(f"  [rome] loaded {cfg.tag}")
        return rome
    tl, _ = get_loaders(cfg.dataset, budget.batch)
    rome.train_all(codec, tl, budget.rome_epochs, lr=budget.lr, log=log)
    rome.eval()
    atomic_torch_save(rome.state_dict(), path)
    log(f"  [rome] trained+saved {cfg.tag}")
    return rome


def build_all(cfg, device, budget, ckpt_dir, log):
    set_seed(cfg.seed)
    codec, clf, test_loader = train_codec_clf(cfg, device, budget, ckpt_dir, log)
    secdiff = train_secdiff(cfg, codec, device, budget, ckpt_dir, log)
    rome = train_rome(cfg, codec, device, budget, ckpt_dir, log)
    return codec, clf, secdiff, rome, test_loader
