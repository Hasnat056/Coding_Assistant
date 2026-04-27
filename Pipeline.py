"""
End-to-end pipeline:
  1. Load up to N .cpp files from `testfiles/`
  2. Run Extractor on each (writes features.csv)
  3. Plot correlation heatmap of RAW features
  4. Run Normalizer on the same data (writes features_normalized.csv)
  5. Plot correlation heatmap of NORMALIZED features
  6. Plot the difference (normalized - raw) correlation heatmap

Usage:
    python Pipeline.py [N] [--folder testfiles] [--out plots]
    python Pipeline.py 50              # default: testfiles/ -> plots/
    python Pipeline.py 50 --skip-extract   # reuse existing features.csv
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from Extractor import Extractor
from Normalizer import Normalizer, ALL_FEATURES


def correlation_matrix(df):
    numeric = df.select_dtypes(include=[np.number])
    nondegenerate = numeric.loc[:, numeric.std() > 1e-9]
    return nondegenerate.corr()


def align(raw_corr, norm_corr):
    common = [c for c in raw_corr.columns if c in norm_corr.columns]
    return raw_corr.loc[common, common], norm_corr.loc[common, common]


def plot_distributions(df, path, title="Raw feature distributions", n_cols=5):
    numeric = df.select_dtypes(include=[np.number])
    cols = list(numeric.columns)
    n_rows = (len(cols) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.2, n_rows * 2.4))
    axes = axes.flatten() if n_rows * n_cols > 1 else [axes]

    for i, col in enumerate(cols):
        ax = axes[i]
        data = numeric[col].dropna()
        if len(data) > 0 and data.std() > 1e-9:
            sns.histplot(data, ax=ax, kde=True, color="steelblue", bins=20)
        else:
            const = data.iloc[0] if len(data) else float("nan")
            ax.text(0.5, 0.5, f"constant\n= {const:.3g}",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=9, color="gray")
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set_title(col, fontsize=8)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(labelsize=6)

    for j in range(len(cols), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(title, fontsize=14, y=1.0)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {path}")


def plot_heatmap(corr, title, path, cmap="coolwarm", vmin=-1, vmax=1, center=0):
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        corr, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, center=center,
        square=True, linewidths=0.3, linecolor="white",
        cbar_kws={"shrink": 0.7},
    )
    ax.set_title(title, fontsize=14, pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int, help="number of files to process")
    parser.add_argument("--folder", default="testfiles",
                        help="folder containing .cpp files (default: testfiles)")
    parser.add_argument("--out", default="plots",
                        help="output folder for plots and CSVs (default: plots)")
    parser.add_argument("--skip-extract", action="store_true",
                        help="skip extraction and reuse existing features.csv")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)

    raw_csv = out / "features.csv"
    norm_csv = out / "features_normalized.csv"

    if not args.skip_extract:
        print(f"[1/6] Extracting features from up to {args.n} files in {args.folder}/")
        Extractor.run_batch(n=args.n, folder=args.folder, output_file=str(raw_csv))
    else:
        print(f"[1/6] Skipping extraction, reusing {raw_csv}")

    if not raw_csv.exists():
        sys.exit(f"No features file at {raw_csv}")

    raw_df = pd.read_csv(raw_csv)
    print(f"[2/6] Loaded {len(raw_df)} rows from {raw_csv}")

    print("[3/6] Plotting raw feature distributions")
    feature_cols = [c for c in ALL_FEATURES if c in raw_df.columns]
    plot_df = raw_df[feature_cols].copy()
    bool_map = {"True": 1, "False": 0, True: 1, False: 0}
    for c in ("D11_compilation_success", "D8_memory_leak_detected"):
        if c in plot_df.columns:
            plot_df[c] = plot_df[c].replace(bool_map).fillna(0).astype(int)
    plot_distributions(plot_df, out / "distributions_raw.png",
                       title="Raw feature distributions (model features only)")

    print("[4/6] Normalizing")
    norm = Normalizer()
    norm_df = norm.fit_transform(raw_df)
    if "file" in raw_df.columns:
        norm_df.insert(0, "file", raw_df["file"].values)
    norm_df.to_csv(norm_csv, index=False)
    print(f"  -> {norm_csv}")

    print("[5/6] Plotting normalized feature distributions")
    norm_cols = [c for c in ALL_FEATURES if c in norm_df.columns]
    plot_distributions(norm_df[norm_cols], out / "distributions_normalized.png",
                       title="Normalized feature distributions (model features only)")

    print("[6/6] Computing correlations and plotting")
    raw_corr = correlation_matrix(raw_df)
    norm_corr = correlation_matrix(norm_df)
    raw_corr, norm_corr = align(raw_corr, norm_corr)
    diff_corr = norm_corr - raw_corr

    plot_heatmap(raw_corr,  "Correlation - Raw features",
                 out / "corr_raw.png")
    plot_heatmap(norm_corr, "Correlation - Normalized features",
                 out / "corr_normalized.png")
    plot_heatmap(diff_corr, "Correlation difference (Normalized - Raw)",
                 out / "corr_diff.png", cmap="RdBu_r")

    max_shift = diff_corr.abs().values.max()
    print(f"\nMax |corr shift| from normalization: {max_shift:.3f}")
    print(f"Done. Outputs in: {out}/")


if __name__ == "__main__":
    main()
