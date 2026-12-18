"""Merge per-config result CSVs and emit aggregated CSVs (no plots).

    python aggregate.py     # reads results/*.csv ->
                            #   all_results.csv   (raw merge)
                            #   aggregated.csv    (seed mean/std per JSR point)
                            #   summary.csv       (JSR to reach ASR 0.5 / 0.8)
"""
import os
import glob
import numpy as np
import pandas as pd

RES = "results"


def _atomic_to_csv(df, path):
    tmp = f"{path}.tmp.{os.getpid()}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load():
    files = sorted(glob.glob(os.path.join(RES, "*.csv")))
    if not files:
        raise SystemExit("no results/*.csv yet")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "jsr_target_db" in df.columns:
        df["jsr_bin"] = df["jsr_target_db"].round(4)
    else:
        df["jsr_bin"] = (df["jsr_db"] / 2).round() * 2
    return df


def jsr_at(df_sub, thr):
    g = df_sub.sort_values("jsr_bin")
    x = g["jsr_db_mean"].values if "jsr_db_mean" in g.columns else g["jsr_bin"].values
    y = g["asr_mean"].values
    hit = np.where(y >= thr)[0]
    return float(x[hit[0]]) if len(hit) else np.nan


def main():
    df = load()
    _atomic_to_csv(df, "all_results.csv")
    print(f"wrote all_results.csv ({len(df)} rows)")

    grp = (df.groupby(["codec", "dataset", "rate", "attack", "stack", "jsr_bin"])
             .agg(jsr_db_mean=("jsr_db", "mean"),
                  asr_mean=("asr", "mean"),
                  asr_std=("asr", "std"),
                  energy_mean=("energy", "mean"),
                  n_seeds=("seed", "nunique"))
             .reset_index()
             .sort_values(["codec", "dataset", "rate", "attack", "stack", "jsr_bin"]))
    _atomic_to_csv(grp, "aggregated.csv")
    print(f"wrote aggregated.csv ({len(grp)} rows)")

    summ = []
    for (codec, ds, rate, atk, stack), s in grp.groupby(
            ["codec", "dataset", "rate", "attack", "stack"]):
        summ.append(dict(codec=codec, dataset=ds, rate=rate, attack=atk, stack=stack,
                         jsr_asr50=jsr_at(s, 0.5), jsr_asr80=jsr_at(s, 0.8),
                         asr_max=float(s["asr_mean"].max())))
    summ_df = pd.DataFrame(summ).sort_values(
        ["codec", "dataset", "rate", "attack", "stack"])
    _atomic_to_csv(summ_df, "summary.csv")
    print(f"wrote summary.csv ({len(summ)} rows)")


if __name__ == "__main__":
    main()
