"""Plot ASR vs. realized JSR across all attacks and defence stacks.

Works with partial results (whatever is currently in results/*.csv) or the full
36-config grid. Outputs high-DPI PNGs to plots/.

Usage:
    python plot_results.py                  # reads results/*.csv -> plots/*.png
    python plot_results.py --dir path/to/csvs --out plots
    python plot_results.py --jsr-ref -1.4   # reference JSR (dB) for before/after delta plot
"""
import argparse
import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ATTACK_ORDER = ["uniform", "partial", "fgsm", "pgd", "selective"]
STACK_ORDER = [
    "undefended",
    "keyed",
    "secdiff",
    "rome",
    "keyed+secdiff",
    "keyed+rome",
    "secdiff+rome",
    "full_stack",
]

ATTACK_STYLES = {
    "uniform":   dict(color="#6c757d", ls=":",  marker="o", lw=1.8, label="Uniform"),
    "partial":   dict(color="#1f77b4", ls="-.", marker="s", lw=1.8, label="Partial (ρ=0.2)"),
    "fgsm":      dict(color="#ff7f0e", ls="--", marker="^", lw=2.0, label="FGSM"),
    "pgd":       dict(color="#2ca02c", ls="-",  marker="D", lw=2.0, label="PGD-20"),
    "selective": dict(color="#d62728", ls="-",  marker="*", lw=2.5, ms=8, label="Selective (Ours)"),
}

STACK_STYLES = {
    "undefended":    dict(color="#111111", ls="--", marker="o", lw=2.3, label="Undefended"),
    "keyed":         dict(color="#1f77b4", ls="-",  marker="s", lw=1.8, label="Keyed"),
    "secdiff":       dict(color="#9467bd", ls="-",  marker="^", lw=1.8, label="SecDiff"),
    "rome":          dict(color="#2ca02c", ls="-",  marker="D", lw=1.8, label="ROME"),
    "keyed+secdiff": dict(color="#17becf", ls="-.", marker="v", lw=1.7, label="Keyed+SecDiff"),
    "keyed+rome":    dict(color="#ff7f0e", ls="-.", marker="P", lw=1.9, label="Keyed+ROME"),
    "secdiff+rome":  dict(color="#8c564b", ls=":",  marker="X", lw=1.9, label="SecDiff+ROME"),
    "full_stack":    dict(color="#d62728", ls="-",  marker="*", lw=2.3, ms=8, label="Full Stack"),
}


def load_aggregated(res_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(res_dir, "*.csv")))
    if not files:
        raise SystemExit(f"No CSV files found in {res_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "jsr_target_db" in df.columns:
        df["jsr_key"] = df["jsr_target_db"].round(4)
    else:
        df["jsr_key"] = (df["jsr_db"] / 2).round() * 2

    grp = (
        df.groupby(["codec", "dataset", "rate", "attack", "stack", "jsr_key"])
        .agg(
            jsr_mean=("jsr_db", "mean"),
            asr_mean=("asr", "mean"),
            asr_std=("asr", "std"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
    )
    grp["asr_std"] = grp["asr_std"].fillna(0.0)
    return grp


def _clean_curve(sub: pd.DataFrame) -> pd.DataFrame:
    """Sort by realized JSR and collapse duplicate saturated points (e.g. selective >0 dB)."""
    s = sub.sort_values("jsr_key").copy()
    # Keep first occurrence when realized JSR saturates at the exact same energy
    s["jsr_round"] = s["jsr_mean"].round(3)
    s = s.drop_duplicates(subset=["jsr_round"], keep="first")
    return s.sort_values("jsr_mean")


def plot_all_attacks_per_defence(grp: pd.DataFrame, codec: str, dataset: str, rate: int, out_dir: str):
    """For one (codec, dataset, rate): 2x4 grid, each panel = one defence with all attacks."""
    sub = grp[(grp["codec"] == codec) & (grp["dataset"] == dataset) & (grp["rate"] == rate)]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), sharex=True, sharey=True)
    axes = axes.flatten()

    for ax, stack in zip(axes, STACK_ORDER):
        s_stk = sub[sub["stack"] == stack]
        for atk in ATTACK_ORDER:
            s_atk = _clean_curve(s_stk[s_stk["attack"] == atk])
            if s_atk.empty:
                continue
            st = dict(ATTACK_STYLES[atk])
            x, y, e = s_atk["jsr_mean"].values, s_atk["asr_mean"].values, s_atk["asr_std"].values
            ax.plot(x, y, **st)
            if (e > 0).any():
                ax.fill_between(x, np.clip(y - e, 0, 1), np.clip(y + e, 0, 1),
                                color=st["color"], alpha=0.14)
        ax.set_title(stack, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlim(-21, 7)

    for ax in axes[4:]:
        ax.set_xlabel("Realized JSR (dB)", fontsize=10)
    for ax in (axes[0], axes[4]):
        ax.set_ylabel("Attack Success Rate (ASR)", fontsize=10)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True,
               bbox_to_anchor=(0.5, 0.99), fontsize=10)
    fig.suptitle(f"All Attacks on Same Plot by Defence — {codec.upper()} | {dataset.upper()} | CBR=1/{rate}",
                 fontsize=13, fontweight="bold", y=1.04)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(out_dir, f"{codec}_{dataset}_r{rate}_attacks_by_defence.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_defences_per_attack(grp: pd.DataFrame, codec: str, dataset: str, rate: int, out_dir: str):
    """For one (codec, dataset, rate): 1x5 grid, each panel = one attack under all defences."""
    sub = grp[(grp["codec"] == codec) & (grp["dataset"] == dataset) & (grp["rate"] == rate)]
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.4), sharex=True, sharey=True)

    for ax, atk in zip(axes, ATTACK_ORDER):
        s_atk = sub[sub["attack"] == atk]
        for stack in STACK_ORDER:
            s_stk = _clean_curve(s_atk[s_atk["stack"] == stack])
            if s_stk.empty:
                continue
            st = dict(STACK_STYLES[stack])
            x, y, e = s_stk["jsr_mean"].values, s_stk["asr_mean"].values, s_stk["asr_std"].values
            ax.plot(x, y, **st)
            if (e > 0).any() and stack in ("undefended", "keyed+rome", "full_stack"):
                ax.fill_between(x, np.clip(y - e, 0, 1), np.clip(y + e, 0, 1),
                                color=st["color"], alpha=0.12)
        ax.set_title(ATTACK_STYLES[atk]["label"], fontsize=11, fontweight="bold")
        ax.set_xlabel("Realized JSR (dB)", fontsize=10)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlim(-21, 7)

    axes[0].set_ylabel("Attack Success Rate (ASR)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True,
               bbox_to_anchor=(0.5, 1.02), fontsize=9.5)
    fig.suptitle(f"Attacks Under All Defences (Before vs. After) — {codec.upper()} | {dataset.upper()} | CBR=1/{rate}",
                 fontsize=13, fontweight="bold", y=1.12)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out_path = os.path.join(out_dir, f"{codec}_{dataset}_r{rate}_defences_per_attack.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_before_after_bars(grp: pd.DataFrame, codec: str, dataset: str, rate: int, jsr_ref: float, out_dir: str):
    """Grouped bar chart of ASR before (undefended) vs. after each defence at closest target JSR."""
    sub = grp[(grp["codec"] == codec) & (grp["dataset"] == dataset) & (grp["rate"] == rate)]
    keys = np.sort(sub["jsr_key"].unique())
    if len(keys) == 0:
        return
    ref_key = float(keys[np.argmin(np.abs(keys - jsr_ref))])
    s_ref = sub[sub["jsr_key"] == ref_key]

    piv = s_ref.pivot(index="attack", columns="stack", values="asr_mean").reindex(
        index=ATTACK_ORDER, columns=STACK_ORDER
    )

    fig, ax = plt.subplots(figsize=(13, 5.2))
    x = np.arange(len(ATTACK_ORDER))
    width = 0.82 / len(STACK_ORDER)

    for idx, stack in enumerate(STACK_ORDER):
        vals = piv[stack].values
        offset = (idx - (len(STACK_ORDER) - 1) / 2) * width
        ax.bar(x + offset, vals, width, label=STACK_STYLES[stack]["label"],
               color=STACK_STYLES[stack]["color"], edgecolor="white", linewidth=0.5,
               hatch=("//" if stack == "undefended" else None))

    ax.set_xticks(x)
    ax.set_xticklabels([ATTACK_STYLES[a]["label"] for a in ATTACK_ORDER], fontsize=10.5)
    ax.set_ylabel("Mean ASR", fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    ax.legend(ncol=4, loc="upper left", frameon=True, fontsize=9)
    ax.set_title(
        f"Before vs. After Defence ASR at Target JSR ≈ {ref_key:.2f} dB — "
        f"{codec.upper()} | {dataset.upper()} | CBR=1/{rate}",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"{codec}_{dataset}_r{rate}_before_after_bar.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results", help="Directory containing per-config CSV files")
    ap.add_argument("--out", default="plots", help="Output directory for PNG plots")
    ap.add_argument("--jsr-ref", type=float, default=-1.4, help="Reference target JSR (dB) for before/after bar chart")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    grp = load_aggregated(args.dir)

    combos = grp[["codec", "dataset", "rate"]].drop_duplicates().sort_values(["codec", "dataset", "rate"])
    for _, row in combos.iterrows():
        codec, dataset, rate = row["codec"], row["dataset"], int(row["rate"])
        plot_all_attacks_per_defence(grp, codec, dataset, rate, args.out)
        plot_defences_per_attack(grp, codec, dataset, rate, args.out)
        plot_before_after_bars(grp, codec, dataset, rate, args.jsr_ref, args.out)


if __name__ == "__main__":
    main()
