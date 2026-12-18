"""8-GPU launcher. Shards the 36-config grid across GPUs, one worker per GPU.
Each worker trains + evaluates its configs and writes one CSV per config.
Re-running resumes: finished configs (CSV present) and trained checkpoints are skipped.

Usage:
    python launch.py                 # full grid on all visible GPUs
    python launch.py --gpus 8
    python launch.py --smoke         # 1 tiny config on GPU 0 (or CPU if no CUDA)
    python launch.py --codec deepjscc --dataset mnist   # filter the grid
"""
import os
import argparse
import datetime
import torch
import torch.multiprocessing as mp

from config import all_configs, FULL, SMOKE
from train import build_all
from evaluate import evaluate_config, write_rows

CKPT = "checkpoints"
RES = "results"
LOGS = "logs"


def _logger(path):
    def log(msg):
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        print(line, flush=True)
        with open(path, "a") as f:
            f.write(line + "\n")
    return log


def worker_entry(rank, shards, budget):
    worker(rank, shards[rank], budget)


def worker(gpu_id, cfgs, budget):
    use_cuda = torch.cuda.is_available() and gpu_id < torch.cuda.device_count()
    if use_cuda:
        torch.cuda.set_device(gpu_id)
        device = f"cuda:{gpu_id}"
        log_name = f"gpu{gpu_id}.log"
    else:
        device = "cpu"
        log_name = "cpu.log"
    log = _logger(os.path.join(LOGS, log_name))
    log(f"worker on {device}: {len(cfgs)} configs")
    failures = []
    for cfg in cfgs:
        res_path = os.path.join(RES, f"{cfg.tag}.csv")
        if os.path.exists(res_path):
            log(f"skip {cfg.tag} (result exists)")
            continue
        try:
            codec, clf, secdiff, rome, test_loader = build_all(cfg, device, budget, CKPT, log)
            rows = evaluate_config(cfg, codec, clf, secdiff, rome, test_loader, device, budget, log)
            write_rows(rows, res_path)
            log(f"DONE {cfg.tag} -> {res_path}")
            del codec, clf, secdiff, rome
            if use_cuda:
                torch.cuda.empty_cache()
        except Exception as e:
            import traceback
            failures.append(cfg.tag)
            log(f"FAILED {cfg.tag}: {e}\n{traceback.format_exc()}")
    if failures:
        raise RuntimeError(f"Configs failed on {device}: {failures}")


def main():
    avail_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=max(1, avail_gpus))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--codec", default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--rate", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    for d in (CKPT, RES, LOGS):
        os.makedirs(d, exist_ok=True)

    cfgs = all_configs()
    if args.codec:
        cfgs = [c for c in cfgs if c.codec == args.codec]
    if args.dataset:
        cfgs = [c for c in cfgs if c.dataset == args.dataset]
    if args.rate is not None:
        cfgs = [c for c in cfgs if c.rate == args.rate]
    if args.seed is not None:
        cfgs = [c for c in cfgs if c.seed == args.seed]

    if not cfgs:
        raise SystemExit("No configs matched the specified filters.")

    budget = SMOKE if args.smoke else FULL
    if args.smoke:
        cfgs = cfgs[:1]

    # Pre-download every needed dataset ONCE, serially, before spawning workers.
    from data import get_loaders
    for ds in sorted(set(c.dataset for c in cfgs)):
        print(f"preparing dataset: {ds} ...", flush=True)
        get_loaders(ds, 64)
    print("datasets ready", flush=True)

    if args.smoke:
        dev_label = "cuda:0" if avail_gpus > 0 else "cpu"
        print(f"SMOKE: {cfgs[0].tag} on {dev_label}")
        worker(0, cfgs, budget)
        return

    ngpu = min(max(1, args.gpus), avail_gpus, len(cfgs)) if avail_gpus > 0 else 1
    shards = [cfgs[i::ngpu] for i in range(ngpu)]
    dev_kind = "GPUs" if avail_gpus > 0 else "CPU"
    print(f"Launching {len(cfgs)} configs across {ngpu} {dev_kind} "
          f"({[len(s) for s in shards]} per worker)")
    if ngpu == 1:
        worker_entry(0, shards, budget)
    else:
        mp.spawn(worker_entry, args=(shards, budget), nprocs=ngpu, join=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
