"""Evaluate: every attack swept over JSR, through every defence stack -> ASR rows."""
import csv
import os
import numpy as np
import torch
from attacks import REGISTRY
from utils import signal_power, jsr_db_to_energy, energy_to_jsr_db
import config as C


@torch.no_grad()
def _asr(pred, y):
    return (pred != y).float().mean().item()


@torch.no_grad()
def _predict_img(clf, x_img, bs):
    return torch.cat([clf(x_img[i:i + bs]).argmax(1) for i in range(0, len(x_img), bs)], dim=0)


@torch.no_grad()
def _predict_latent_clf(clf, dec, Zc, bs):
    return torch.cat([clf(dec(Zc[i:i + bs])).argmax(1) for i in range(0, len(Zc), bs)], dim=0)


@torch.no_grad()
def _encode_chunked(codec, x_img, bs):
    return torch.cat([codec.encode(x_img[i:i + bs]) for i in range(0, len(x_img), bs)], dim=0)


def evaluate_config(cfg, codec, clf, secdiff, rome, test_loader, device, budget, log):
    from data import extract_latents
    codec.eval()
    clf.eval()
    secdiff.eps.eval()
    rome.eval()

    Z, Y, _ = extract_latents(codec, test_loader, device, n_max=budget.n_eval)
    p_sig = signal_power(Z)

    with torch.no_grad():
        Z_rx = codec.channel(Z)

    score_clf = lambda zc: clf(codec.decode(zc))
    score_rome = rome.log_probs

    jsr_grid = np.linspace(C.JSR_DB_RANGE[0], C.JSR_DB_RANGE[1], C.SWEEP_POINTS)
    rows = []

    for atk_name in C.ATTACKS:
        atk = REGISTRY[atk_name]
        is_adaptive = atk_name in ("fgsm", "pgd", "selective")
        atk_cache = {}
        secdiff_cache = {}

        for stack_name, stages in C.STACKS.items():
            keyed = "keyed" in stages
            use_secdiff = "secdiff" in stages
            use_rome = "rome" in stages
            score_fn = score_rome if use_rome else score_clf

            for jsr_target_db in jsr_grid:
                tgt_e = jsr_db_to_energy(float(jsr_target_db), p_sig)
                cache_key = (keyed, use_rome if is_adaptive else False, float(jsr_target_db))

                if cache_key not in atk_cache:
                    atk_kwargs = dict(
                        n_classes=cfg.n_classes,
                        keyed=keyed,
                        key_seed=C.KEY_SEED,
                        bs=budget.batch,
                    )
                    if atk_name == "partial":
                        atk_kwargs["rho"] = C.PARTIAL_RHO
                    elif atk_name == "pgd":
                        atk_kwargs["steps"] = C.PGD_STEPS
                    elif atk_name == "selective":
                        atk_kwargs["stages"] = C.SELECTIVE_STAGES
                    atk_cache[cache_key] = atk(Z_rx, Y, tgt_e, score_fn, **atk_kwargs)

                Zc, energy = atk_cache[cache_key]

                if use_secdiff:
                    if cache_key not in secdiff_cache:
                        secdiff_cache[cache_key] = secdiff.recover(
                            Zc, codec, steps=C.SECDIFF_STEPS, w=C.SECDIFF_MASK_W, bs=budget.batch
                        )
                    x_rec = secdiff_cache[cache_key]
                    if use_rome:
                        Z_rec = _encode_chunked(codec, x_rec, budget.batch)
                        pred = rome.predict(Z_rec, bs=budget.batch)
                    else:
                        pred = _predict_img(clf, x_rec, bs=budget.batch)
                else:
                    if use_rome:
                        pred = rome.predict(Zc, bs=budget.batch)
                    else:
                        pred = _predict_latent_clf(clf, codec.decode, Zc, bs=budget.batch)

                rows.append(dict(
                    codec=cfg.codec, dataset=cfg.dataset, rate=cfg.rate, seed=cfg.seed,
                    attack=atk_name, stack=stack_name,
                    jsr_target_db=float(jsr_target_db),
                    jsr_db=float(energy_to_jsr_db(energy, p_sig)),
                    energy=float(energy), asr=_asr(pred, Y)))
        log(f"  [eval] {cfg.tag} attack={atk_name} done")
    return rows


def write_rows(rows, path):
    if not rows:
        return
    keys = list(rows[0].keys())
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
