from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SIGNIFICANT_COL = "Significant_FDR_BH"
AVAILABLE_RESULTS_LABEL = "Available results per method"
UPSET_METHODS = {
    "z-aggregate": "z-aggregate",
    "viper": "VIPER",
    "ulm": "ULM",
    "zscore": "zscore",
    "AUCell(+)": "AUCell(+)",
    "AUCell(-)": "AUCell(-)",
}
UPSET_COLOR = "#41484D"


class UpSetView(NamedTuple):
    figure: Figure
    membership: pd.DataFrame
    intersections: pd.DataFrame
    coverage: pd.DataFrame


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def build_method_sets(frame: pd.DataFrame) -> dict[str, set[str]]:
    return {
        label: set(frame.loc[frame["Method"].eq(key), "Dataset_TF"])
        for key, label in UPSET_METHODS.items()
    }


def load_method_sets(results_dir: Path, alpha: float):
    path = results_dir / "methods_comparison" / "statistics" / "mwu_tests.tsv"
    frame = pd.read_csv(path, sep="\t")
    frame.columns = frame.columns.astype(str).str.strip()
    tested_columns = ["Dataset", "TF", "Method", "Adjusted_P_Value"]
    required = tested_columns + [SIGNIFICANT_COL]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    frame = frame[required].copy()
    for column in ["Dataset", "TF", "Method"]:
        frame[column] = (
            frame[column]
            .astype("string")
            .str.strip()
            .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
        )
    frame["Adjusted_P_Value"] = pd.to_numeric(
        frame["Adjusted_P_Value"], errors="coerce"
    )
    frame = frame.loc[frame["Method"].isin(UPSET_METHODS)]
    valid = frame[tested_columns].notna().all(axis=1) & np.isfinite(
        frame["Adjusted_P_Value"]
    )
    if (~valid).any():
        print(
            f"Excluded {(~valid).sum():,} rows without a valid pair "
            "or adjusted p-value."
        )
    frame = frame.loc[valid].copy()
    if not frame["Adjusted_P_Value"].between(0, 1).all():
        raise ValueError("Adjusted MWU p-values must be between 0 and 1.")
    if frame.duplicated(["Dataset", "TF", "Method"]).any():
        raise ValueError("Duplicate dataset–TF–method MWU results need review.")
    missing_methods = sorted(set(UPSET_METHODS) - set(frame["Method"]))
    if missing_methods:
        print(
            f"No valid MWU results for: {missing_methods}; showing zero tested pairs."
        )

    # Keep dataset–TF identifiers consistent across saved reports.
    if any(
        frame[column].str.contains(" | ", regex=False).any()
        for column in ("Dataset", "TF")
    ):
        raise ValueError("The pair identifier separator occurs in Dataset or TF.")
    frame["Dataset_TF"] = frame["Dataset"].astype(str) + " | " + frame["TF"].astype(str)
    significant = as_bool(frame[SIGNIFICANT_COL]) & frame["Adjusted_P_Value"].le(alpha)
    significant_frame = frame.loc[significant]
    print(
        f"Methods ({path.name}): {len(significant_frame):,} significant rows "
        f"from {len(frame):,} total rows at FDR <= {alpha}"
    )
    return build_method_sets(significant_frame), build_method_sets(frame)


def _plot_count_bars(axis, counts):
    bars = axis.bar(
        np.arange(len(counts)), counts, width=0.68, color=UPSET_COLOR, zorder=3
    )
    axis.bar_label(bars, fmt="{:,.0f}", padding=4, fontsize=8)

    locator = MaxNLocator(nbins=5, integer=True, steps=[1, 2, 2.5, 5, 10])
    ticks = locator.tick_values(0, max(max(counts), 1) * 1.15 + 1)
    axis.set_yticks(ticks)
    axis.set_ylim(0, ticks[-1])
    axis.spines["left"].set_bounds(0, ticks[-1])
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#E6EAED", linewidth=0.7, linestyle=(0, (1, 3)), zorder=0)
    return bars


def _round_rectangle_corners(axis, rectangles, radius_points: float = 1.2):
    radius_pixels = radius_points * axis.figure.dpi / 72
    for rectangle in rectangles:
        transform = rectangle.get_data_transform()
        corners = transform.transform(rectangle.get_bbox().get_points())
        left, bottom = corners.min(axis=0)
        width, height = corners.max(axis=0) - corners.min(axis=0)
        if width == 0 or height == 0:
            continue

        # Small bars retain nearly square corners rather than becoming capsules.
        radius = min(radius_pixels, min(width, height) * 0.2)
        rounded = FancyBboxPatch(
            (left, bottom),
            width,
            height,
            boxstyle=f"round,pad=0,rounding_size={radius}",
        )
        path = rounded.get_path().transformed(transform.inverted())
        rectangle.set_clip_path(path, transform)


def plot_method_upset(
    sets,
    *,
    alpha: float = 0.1,
):
    # Rank rows by set size; preserve configuration order for tied sizes.
    labels = sorted(sets, key=lambda label: len(sets[label]), reverse=True)
    union = sorted(set().union(*sets.values()))
    if not union:
        raise ValueError("No significant dataset–TF pairs to plot at this threshold.")

    membership = pd.DataFrame(
        {label: [pair in sets[label] for pair in union] for label in labels},
        index=pd.Index(union, name="Dataset_TF"),
        dtype=bool,
    )
    pattern_counts = Counter(membership.itertuples(index=False, name=None))
    patterns = sorted(
        pattern_counts,
        key=lambda pattern: (-pattern_counts[pattern], -sum(pattern), pattern),
    )
    intersections = pd.DataFrame(patterns, columns=labels)
    intersections["Intersection_Size"] = [pattern_counts[p] for p in patterns]
    intersections["Number_of_Methods"] = [sum(p) for p in patterns]
    intersections.index = pd.RangeIndex(1, len(intersections) + 1, name="Intersection")

    # Verify that exclusive intersections partition the union and recover totals.
    counts = intersections["Intersection_Size"].to_numpy()
    active = intersections[labels].to_numpy(dtype=bool).T
    set_sizes = membership.sum().to_numpy(dtype=int)
    if counts.sum() != len(union) or not np.array_equal(active @ counts, set_sizes):
        raise AssertionError("Intersection counts do not reconstruct the input sets.")

    n_methods, n_intersections = active.shape
    x = np.arange(n_intersections)
    y = np.arange(n_methods)
    matrix_width = max(7.5, 0.34 * n_intersections)

    # Keep all style changes local so later Venn cells retain their appearance.
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "font.weight": "normal",
        "axes.labelsize": 11,
        "axes.labelweight": "normal",
        "axes.titleweight": "normal",
        "axes.edgecolor": "#9AA4AA",
        "axes.linewidth": 0.7,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.color": "#45545D",
        "ytick.color": "#45545D",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "text.color": "#263238",
        "axes.labelcolor": "#263238",
        "figure.dpi": 120,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
    with plt.rc_context(style):
        fig = plt.figure(figsize=(1.1 * (1.8 + matrix_width), 6.6), facecolor="white")
        grid = fig.add_gridspec(
            2,
            2,
            width_ratios=[1.4, matrix_width],
            height_ratios=[3.5, 2.1],
            left=0.07,
            right=0.985,
            bottom=0.14,
            top=0.81,
            wspace=0.035,
            hspace=0.04,
        )
        ax_counts = fig.add_subplot(grid[0, 1])
        ax_matrix = fig.add_subplot(grid[1, 1], sharex=ax_counts)
        ax_labels = fig.add_subplot(grid[1, 0], sharey=ax_matrix)

        # Top bars: disjoint intersections, ranked by size; no top-N truncation.
        bars = _plot_count_bars(ax_counts, counts)
        ax_counts.set_ylabel("Significant dataset-TF pairs", labelpad=12)
        ax_counts.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax_counts.tick_params(axis="x", bottom=False, labelbottom=False)
        ax_counts.spines["bottom"].set_visible(False)

        # Matrix: dark connected dots are members; pale dots are nonmembers.
        row_bands = {axis: [] for axis in (ax_labels, ax_matrix)}
        for row in y[1::2]:
            for axis, bands in row_bands.items():
                band = Rectangle(
                    (0, row - 0.5),
                    1,
                    1,
                    transform=axis.get_yaxis_transform(),
                    facecolor="#F5F7F8",
                    edgecolor="none",
                    zorder=0,
                )
                axis.add_patch(band)
                bands.append(band)
        ax_matrix.scatter(
            np.repeat(x, n_methods),
            np.tile(y, n_intersections),
            s=78,
            color="#E0E4E7",
            edgecolors="none",
            zorder=1,
        )
        for column in x:
            members = np.flatnonzero(active[:, column])
            if len(members) > 1:
                ax_matrix.plot(
                    [column, column],
                    [members.min(), members.max()],
                    color=UPSET_COLOR,
                    linewidth=1.7,
                    zorder=2,
                )
            ax_matrix.scatter(
                np.full(len(members), column),
                members,
                s=110,
                color=UPSET_COLOR,
                edgecolors="none",
                zorder=3,
            )
        ax_matrix.set_xlim(-0.65, n_intersections - 0.35)
        ax_matrix.set_ylim(n_methods - 0.5, -0.5)
        ax_matrix.set_axis_off()

        ax_labels.set_xlim(0, 1)
        for row, label in enumerate(labels):
            ax_labels.text(
                0.96,
                row,
                label,
                ha="right",
                va="center",
                fontsize=10,
                fontweight="bold" if row == 0 else "normal",
            )
        ax_labels.set_axis_off()

        fig.text(
            ax_labels.get_position().x0,
            ax_counts.get_position().y1 + 0.04,
            "Exact overlap among methods",
            ha="left",
            fontsize=11,
            fontweight="normal",
            color="black",
        )
        fig.set_label(f"{AVAILABLE_RESULTS_LABEL} | BH-adjusted MWU p ≤ {alpha:g}")
        _round_rectangle_corners(ax_counts, bars)
        for axis, bands in row_bands.items():
            _round_rectangle_corners(axis, bands, radius_points=2.5)

    return fig, membership, intersections


def show_upset_view(
    sets,
    tested_sets,
    *,
    output_dir: Path,
    alpha: float = 0.1,
    show: bool = True,
) -> UpSetView:
    if any(not sets[label].issubset(tested_sets[label]) for label in sets):
        raise ValueError(
            "A significant pair is missing from its method's tested pairs."
        )
    tested_counts = {label: len(tested_sets[label]) for label in sets}
    fig, membership, intersections = plot_method_upset(
        sets,
        alpha=alpha,
    )
    single_method = membership.sum(axis=1).eq(1)
    coverage = pd.DataFrame(
        {
            "Tested pairs": tested_counts,
            "Significant pairs": membership.sum(),
            "Method-only significant pairs": membership.loc[single_method].sum(),
        },
        index=membership.columns,
    ).rename_axis("Method")

    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "methods_upset_available.svg"
    with plt.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        fig.savefig(
            output,
            dpi=300,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0,
        )
    print(f"Saved: {output}")
    if show:
        with plt.rc_context({"savefig.bbox": "tight", "savefig.pad_inches": 0}):
            plt.show()

        display(
            Markdown(
                f"{AVAILABLE_RESULTS_LABEL}. Each column counts unique dataset–TF pairs "
                "significant in exactly the methods marked by dark dots. "
                "All nonempty intersections appear; "
                "rows and columns are sorted by size. "
                f"Significance requires a true BH flag and adjusted MWU p ≤ {alpha:g}."
            )
        )
        display(
            Markdown(
                "An unmarked method may be nonsignificant or untested. "
                "Method-only counts do not imply that other methods were tested. "
                "Coverage table: tested pairs include nonsignificant "
                "results and require a finite adjusted p-value. "
                "Method-only significant "
                "pairs belong to exactly one significance set in this view."
            )
        )
        display(
            coverage.style.format("{:,}")
            .set_properties(**{"text-align": "right", "font-weight": "normal"})
            .set_table_styles(
                [{"selector": "th", "props": [("font-weight", "normal")]}]
            )
        )
    else:
        plt.close(fig)
    return UpSetView(fig, membership, intersections, coverage)


def run_analysis(
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    *,
    output_dir: Path | str | None = None,
    alpha: float = 0.1,
    show: bool = True,
) -> UpSetView | None:
    results_dir = Path(results_dir)
    output_dir = (
        results_dir / "significance_summary_plots"
        if output_dir is None
        else Path(output_dir)
    )
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("The adjusted p-value threshold must be between 0 and 1.")

    significant_sets, tested_sets = load_method_sets(results_dir, alpha)
    if not any(significant_sets.values()):
        print("No significant dataset–TF pairs to plot at this threshold.")
        return None

    return show_upset_view(
        significant_sets,
        tested_sets,
        output_dir=output_dir,
        alpha=alpha,
        show=show,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--alpha", type=float, default=0.1)
    args = parser.parse_args()
    run_analysis(
        results_dir=args.results_dir,
        output_dir=args.output_dir,
        alpha=args.alpha,
        show=False,
    )


if __name__ == "__main__":
    main()
