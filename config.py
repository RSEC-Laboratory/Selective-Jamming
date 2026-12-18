"""
Central configuration for the selective-jamming experiment grid.

Grid:  codec (2) x compression rate (3) x dataset (2) x seed (3) = 36 base configs.
Each base config trains: a codec+classifier, a SecDiff source-domain diffusion prior,
and a ROME latent-domain adversarially-trained ensemble + MPD. Evaluation runs every
attack through every defence stack and records ASR vs JSR.
"""
from dataclasses import dataclass
from itertools import product
import math

# ---------------------------------------------------------------- grid axes
CODECS   = ["deepjscc", "swinjscc"]
RATES    = [6, 12, 24]            # compression denominator: CBR = 1/denom
DATASETS = ["mnist", "cifar10"]
SEEDS    = [0, 1, 2]

# ---------------------------------------------------------------- channel
SNR_DB      = 10.0               # link SNR during train + eval
CHANNEL     = "awgn"             # "awgn" or "rayleigh"

# ---------------------------------------------------------------- defences
# ROME: N=4 latent-domain base classifiers (clean + 3 JSR bands in dB) + MPD
ROME_MEMBERS      = 4
ROME_JSR_BANDS    = [None, (-15.0, -9.0), (-9.0, -3.0), (-3.0, 3.0)]
ROME_AT_PGD_STEPS = 5

# SecDiff: source-domain VP-DDPM + PiGDM hybrid masked pseudoinverse guidance
DIFFUSION_T     = 200
SECDIFF_STEPS   = 25             # strided DDIM inference steps
SECDIFF_MASK_W  = 0.8            # hybrid guidance weight w in Eq. (40)
KEY_SEED        = 1234           # interleaver key (receiver-known, attacker-unknown)

# Defence stacks, by receiver stage:
#   mapping = keyed interleaving, recovery = secdiff, classifier = rome(base+MPD)
STACKS = {
    "undefended":        [],
    "keyed":             ["keyed"],
    "secdiff":           ["secdiff"],
    "rome":              ["rome"],
    "keyed+secdiff":     ["keyed", "secdiff"],
    "keyed+rome":        ["keyed", "rome"],
    "secdiff+rome":      ["secdiff", "rome"],
    "full_stack":        ["keyed", "secdiff", "rome"],
}

# ---------------------------------------------------------------- attacks
ATTACKS          = ["uniform", "partial", "fgsm", "pgd", "selective"]
PARTIAL_RHO      = 0.2           # fraction of (contiguous) symbols jammed (SecDiff default)
PGD_STEPS        = 20            # full iterative L2 PGD steps
SELECTIVE_STAGES = 4             # progressive importance-recomputed cancellation stages
SWEEP_POINTS     = 8             # points per attack sweep
JSR_DB_RANGE     = (-20.0, 6.0)  # eval JSR range in dB (shared x-axis)

# ---------------------------------------------------------------- training budget
@dataclass
class Budget:
    train_epochs: int = 80       # end-to-end CE + MSE training of enc -> channel -> dec -> clf
    mse_weight:   float = 5.0    # pixel reconstruction weight so dec(enc(x)) ~= x (SecDiff Eq. 31)
    diff_epochs:  int = 50       # source-domain DDPM epochs
    rome_epochs:  int = 25       # per base classifier & MPD epochs
    batch:        int = 128      # 12 GB cards (RTX 4070)
    n_eval:       int = 512      # test images used for attack evaluation (chunked by batch)
    lr:           float = 4e-4   # peak LR (with warmup + grad clip)
    warmup_epochs: int = 5
    grad_clip:    float = 1.0

FULL  = Budget()
SMOKE = Budget(train_epochs=1, diff_epochs=1, rome_epochs=1, batch=128, n_eval=128)


@dataclass
class Config:
    codec:   str
    rate:    int
    dataset: str
    seed:    int

    @property
    def tag(self) -> str:
        return f"{self.codec}_{self.dataset}_r{self.rate}_s{self.seed}"

    @property
    def img(self):
        return (1, 28, 28) if self.dataset == "mnist" else (3, 32, 32)

    @property
    def source_dims(self) -> int:
        c, h, w = self.img
        return c * h * w

    @property
    def K(self) -> int:
        """Number of complex channel symbols (CBR = K / source_dims = 1/rate)."""
        return max(1, round(self.source_dims / self.rate))

    @property
    def latent_hw(self):
        """Encoder feature-map spatial size feeding the K-projection."""
        return (8, 8) if self.dataset == "mnist" else (16, 16)

    @property
    def n_classes(self) -> int:
        return 10


def all_configs():
    return [Config(c, r, d, s) for c, d, r, s in product(CODECS, DATASETS, RATES, SEEDS)]


def grid_square(K: int):
    """Most-square (H, W) factorization of K."""
    h = int(math.isqrt(K))
    while h > 1 and K % h != 0:
        h -= 1
    return (h, K // h)
