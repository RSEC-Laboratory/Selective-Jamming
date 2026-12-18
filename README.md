# Selective Jamming of Semantic Communication

Reproduces the attack and defence evaluation across **two codecs** (`DeepJSCC`, `SwinJSCC`), **three compression rates** (`CBR = 1/6, 1/12, 1/24`), **two datasets** (`MNIST`, `CIFAR-10`), and **three random seeds** (`0, 1, 2`) for a total of 36 base configurations.

Each configuration trains a JSCC encoder-decoder and classifier (`cross-entropy + 5.0 * pixel MSE` over `10 dB` AWGN), a `SecDiff` source-domain VP-DDPM prior, and a 4-member latent-domain `ROME` ensemble with Multi-Level Perturbation Detector (`MPD`), then evaluates five attacks across all eight defence stack combinations (`2^3`).

## Attacks (Common JSR Energy Axis)
- **uniform** — isotropic complex Gaussian barrage noise across all symbols.
- **partial** — contiguous-block complex Gaussian interference ($\rho = 0.2$).
- **fgsm** — single-step $\ell_2$-normalized gradient attack.
- **pgd** — 20-step iterative $\ell_2$ projected gradient descent with random initialization and best-loss tracking.
- **selective** — 4-stage progressive destructive symbol cancellation ranked by path-integrated margin attribution per unit symbol power.

Both additive perturbations ($\|\delta\|_2^2$) and cancelled symbol energy ($\sum (1-m_k)|z_k|^2$) are reported on a unified **JSR (dB)** scale relative to clean transmitted signal power.

## Defences (Three-Stage Receiver Framework)
- **keyed** — secret-key symbol permutation at mapping stage.
- **secdiff** — calibrated power-anomaly masking (`> 5.5*med` or `<= 1e-3`) + 25-step DDIM with $\Pi$GDM hybrid guidance (`w = 0.8`).
- **rome** — 4 sequentially $\ell_2$-PGD trained latent classifiers weighted adaptively by `MPD` with $L_p$-Pooling Group (`LPPG`).

Stacks evaluated: `undefended`, `keyed`, `secdiff`, `rome`, `keyed+secdiff`, `keyed+rome`, `secdiff+rome`, `full_stack`.

## Quick Start

```bash
pip install -r requirements.txt
chmod +x run.sh status.sh stop.sh

# 1. Single-config sanity check (1 epoch)
bash run.sh --smoke
bash status.sh

# 2. Full 36-config grid across 8 GPUs (detached, resumable)
bash run.sh --gpus 8
bash status.sh

# 3. Aggregate results & plot from raw CSVs
python aggregate.py
python plot_results.py --dir results --out plots

# 4. (Optional) Generate 10-class latent importance plots from any trained checkpoint
python plot_importance_from_ckpt.py --tag deepjscc_mnist_r12_s0
```

## Included Outputs
- `results/*.csv` — per-configuration evaluation CSVs (`36` files).
- `all_results.csv`, `aggregated.csv`, `summary.csv` — merged and seed-aggregated metrics across all `36 / 36` runs.
