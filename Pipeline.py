"""
End-to-end pipeline:
  1. Load up to N .cpp files from `testfiles/`
  2. Run Extractor on each (writes features.csv)
  3. Run Normalizer on the same data (writes features_normalized.csv)
  4. Plot paired histograms (raw vs normalized) for each feature
  5. Plot paired scatters (raw vs normalized) for each feature
  6. Plot 3 correlation heatmaps: raw, normalized, and the difference

Usage:
    python Pipeline.py [N] [--folder testfiles] [--out plots]
    python Pipeline.py 50                       # process first 50 files
    python Pipeline.py --offset 200 400         # start at file 200, process 400
    python Pipeline.py --offset 200 400 -a      # same, but append to existing CSVs
    python Pipeline.py 50 --no-extract          # reuse existing features.csv
    python Pipeline.py 50 --no-plot             # extract + normalize only, skip plots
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


def _clean_for_plot(df):
    feature_cols = [c for c in ALL_FEATURES if c in df.columns]
    out = df[feature_cols].copy()
    bool_map = {"True": 1, "False": 0, True: 1, False: 0}
    for c in ("D11_compilation_success", "D8_memory_leak_detected"):
        if c in out.columns:
            out[c] = out[c].replace(bool_map).fillna(0).astype(int)
    return out


def plot_paired_hist(raw_df, norm_df, path, n_pairs_per_row=4):
    cols = [c for c in raw_df.columns if c in norm_df.columns]
    n = len(cols)
    n_rows = (n + n_pairs_per_row - 1) // n_pairs_per_row
    n_cols = n_pairs_per_row * 2

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 1.9, n_rows * 1.7))
    axes = np.atleast_2d(axes)

    for i, col in enumerate(cols):
        r = i // n_pairs_per_row
        base = (i % n_pairs_per_row) * 2
        ax_raw = axes[r, base]
        ax_norm = axes[r, base + 1]

        for ax, data, color in (
            (ax_raw, raw_df[col].dropna(), "steelblue"),
            (ax_norm, norm_df[col].dropna(), "seagreen"),
        ):
            if len(data) > 0 and data.std() > 1e-9:
                sns.histplot(data, ax=ax, kde=True, color=color, bins=20)
            else:
                ax.text(0.5, 0.5, "constant", ha="center", va="center",
                        transform=ax.transAxes, color="gray", fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])

        ax_raw.set_title(f"{col} - raw", fontsize=7)
        ax_norm.set_title(f"{col} - norm", fontsize=7)
        for ax in (ax_raw, ax_norm):
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.tick_params(labelsize=6)

    for k in range(n * 2, n_rows * n_cols):
        r, c = divmod(k, n_cols)
        axes[r, c].set_visible(False)

    fig.suptitle("Paired distributions: raw (blue) vs normalized (green)",
                 fontsize=14, y=1.0)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {path}")


def plot_paired_scatter(raw_df, norm_df, path, n_pairs_per_row=4):
    cols = [c for c in raw_df.columns if c in norm_df.columns]
    n = len(cols)
    n_rows = (n + n_pairs_per_row - 1) // n_pairs_per_row
    n_cols = n_pairs_per_row * 2

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 1.9, n_rows * 1.7))
    axes = np.atleast_2d(axes)

    for i, col in enumerate(cols):
        r = i // n_pairs_per_row
        base = (i % n_pairs_per_row) * 2
        ax_raw = axes[r, base]
        ax_norm = axes[r, base + 1]

        for ax, data, color in (
            (ax_raw, raw_df[col].dropna(), "steelblue"),
            (ax_norm, norm_df[col].dropna(), "seagreen"),
        ):
            if len(data) > 0 and data.std() > 1e-9:
                x = np.arange(len(data))
                ax.scatter(x, data.values, s=6, color=color, alpha=0.6,
                           edgecolors="none")
            else:
                ax.text(0.5, 0.5, "constant", ha="center", va="center",
                        transform=ax.transAxes, color="gray", fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])

        ax_raw.set_title(f"{col} - raw", fontsize=7)
        ax_norm.set_title(f"{col} - norm", fontsize=7)
        for ax in (ax_raw, ax_norm):
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.tick_params(labelsize=6)

    for k in range(n * 2, n_rows * n_cols):
        r, c = divmod(k, n_cols)
        axes[r, c].set_visible(False)

    fig.suptitle("Paired scatter: raw (blue) vs normalized (green); "
                 "x = sample index, y = feature value",
                 fontsize=14, y=1.0)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int, nargs="?",
                        help="number of files to process (start from index 0). "
                             "Ignored if --offset is given.")
    parser.add_argument("--offset", type=int, nargs=2, metavar=("START", "COUNT"),
                        help="start at file index START and process COUNT files "
                             "(e.g. --offset 200 400)")
    parser.add_argument("-a", "--append", action="store_true",
                        help="append rows to existing features.csv instead of "
                             "overwriting; features_normalized.csv is rebuilt "
                             "from the combined data so previous batches are "
                             "preserved")
    parser.add_argument("--folder", default="testfiles",
                        help="folder containing .cpp files (default: testfiles)")
    parser.add_argument("--out", default="plots",
                        help="output folder for plots and CSVs (default: plots)")
    parser.add_argument("--no-extract", action="store_true",
                        help="skip extraction and reuse existing features.csv")
    parser.add_argument("--no-plot", action="store_true",
                        help="skip all plotting; only write features.csv and "
                             "features_normalized.csv")
    parser.add_argument("--workers", type=int, default=1,
                        help="parallel extraction processes (default: 1). "
                             "Row order in features.csv is preserved regardless. "
                             "On an 8-core machine, 4 is a safe choice.")
    args = parser.parse_args()

    if args.offset is not None:
        offset, count = args.offset
    elif args.n is not None:
        offset, count = 0, args.n
    else:
        parser.error("must provide either positional N or --offset START COUNT")

    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)

    raw_csv = out / "features.csv"
    norm_csv = out / "features_normalized.csv"

    if not args.no_extract:
        action = "Appending" if args.append else "Extracting"
        print(f"[1/6] {action} features from {count} files in {args.folder}/ "
              f"(offset={offset})")
        Extractor.run_batch(n=count, offset=offset, folder=args.folder,
                            output_file=str(raw_csv), append=args.append,
                            workers=args.workers)
    else:
        print(f"[1/6] Skipping extraction, reusing {raw_csv}")

    if not raw_csv.exists():
        sys.exit(f"No features file at {raw_csv}")

    raw_df = pd.read_csv(raw_csv)
    print(f"[2/6] Loaded {len(raw_df)} rows from {raw_csv}")

    raw_plot = _clean_for_plot(raw_df)

    print("[3/6] Normalizing")
    norm = Normalizer()
    norm_df = norm.fit_transform(raw_df)
    if "file" in raw_df.columns:
        norm_df.insert(0, "file", raw_df["file"].values)
    norm_df.to_csv(norm_csv, index=False)
    print(f"  -> {norm_csv}")

    if args.no_plot:
        print("[4/6] Skipping paired histograms (--no-plot)")
        print("[5/6] Skipping paired scatters (--no-plot)")
        print("[6/6] Skipping correlation plots (--no-plot)")
        print(f"Done. Outputs in: {out}/")
        return

    norm_plot = _clean_for_plot(norm_df)

    print("[4/6] Plotting paired histograms (raw vs normalized)")
    plot_paired_hist(raw_plot, norm_plot, out / "paired_hist.png")

    print("[5/6] Plotting paired scatters (raw vs normalized)")
    plot_paired_scatter(raw_plot, norm_plot, out / "paired_scatter.png")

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
