import argparse
import logging
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator

log = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DB = PROJECT_ROOT / "data" / "paper_01_results.db"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "figures"

SIGNAL_LEVELS = {
    5: "Very Strong",
    4: "Strong",
    3: "Moderate",
    2: "Weak",
    1: "Very Weak",
}

LEVEL_ORDER = list(SIGNAL_LEVELS)

PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "grid.color": "#dddddd",
    "grid.linewidth": 0.6,
    "grid.linestyle": "--",
    "legend.frameon": False,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
}

MODEL_STYLES = {
    "chull": {
        "label": "Convex Hull",
        "color": "#c4c4c4",
        "edgecolor": "#555555",
        "hatch": "//",
    },
    "svm": {
        "label": "OC-SVM",
        "color": "#555555",
        "edgecolor": "#333333",
        "hatch": "",
    },
}


def load_metrics(input_db: Path) -> pd.DataFrame:
    """Load selected cell-level classification metrics from SQLite."""

    if not input_db.exists():
        raise FileNotFoundError(f"Results database not found: {input_db}")

    with sqlite3.connect(input_db) as connection:
        df = pd.read_sql_query(
            """
            SELECT unique_cell, signal_level, model, f1
            FROM paper_01_results
            WHERE is_selected = 1
            """,
            connection,
        )

    df = df.rename(
        columns={
            "signal_level": "level",
        }
    )
    df["level"] = pd.to_numeric(df["level"], errors="raise")
    df = (
        df.pivot_table(
            index=["unique_cell", "level"],
            columns="model",
            values="f1",
            aggfunc="first",
        )
        .reset_index()
        .rename(
            columns={
                "convex_hull": "chull",
                "svm": "svm",
            }
        )
    )

    required_columns = {
        "unique_cell",
        "level",
        "chull",
        "svm",
    }
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.dropna(subset=["chull", "svm"]).copy()

    df = df[df["level"].isin(LEVEL_ORDER)].copy()

    if df.empty:
        raise ValueError("No valid paired model results found")

    if df.duplicated(["unique_cell", "level"]).any():
        raise ValueError("Duplicate cell-level results found")

    df["diff"] = df["svm"] - df["chull"]

    log.info(
        "Loaded %s observations across %s cells",
        len(df),
        df["unique_cell"].nunique(),
    )

    return df


def summarise_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate paired model statistics by signal level."""

    return (
        df.groupby("level")
        .agg(
            n_cells=("unique_cell", "nunique"),
            chull_mean=("chull", "mean"),
            chull_std=("chull", "std"),
            svm_mean=("svm", "mean"),
            svm_std=("svm", "std"),
            diff_mean=("diff", "mean"),
            diff_median=("diff", "median"),
            diff_std=("diff", "std"),
            svm_win_rate=("diff", lambda x: (x > 0).mean()),
        )
        .reindex(LEVEL_ORDER)
        .dropna(subset=["n_cells"])
        .reset_index()
    )


def save_figure(
    fig: Figure,
    output_dir: Path,
    filename: str,
) -> None:
    """Export figures in raster and vector formats."""

    output_dir.mkdir(parents=True, exist_ok=True)

    for extension in ("png", "pdf", "svg"):
        path = output_dir / f"{filename}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

        log.info("Saved figure: %s", path)


def plot_metric_improvement(
    df: pd.DataFrame,
    metric: str = "f1",
) -> tuple[Figure, Axes]:
    """
    Plot the distribution of paired classification score
    differences between OC-SVM and Convex Hull.
    """

    levels = [level for level in LEVEL_ORDER if level in df["level"].unique()]

    distributions = [
        df.loc[df["level"] == level, "diff"].to_numpy() for level in levels
    ]

    labels = [
        f"{level}. {SIGNAL_LEVELS[level]}\n(n={len(values):,})"
        for level, values in zip(levels, distributions, strict=True)
    ]

    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(
            figsize=(9, 5),
            layout="constrained",
        )

        ax.boxplot(
            distributions,
            tick_labels=labels,
            widths=0.55,
            patch_artist=True,
            showmeans=True,
            showfliers=True,
            boxprops={
                "facecolor": "#d9d9d9",
                "edgecolor": "#444444",
                "linewidth": 1,
            },
            medianprops={
                "color": "#222222",
                "linewidth": 1.8,
            },
            whiskerprops={
                "color": "#666666",
                "linewidth": 0.9,
            },
            capprops={
                "color": "#666666",
                "linewidth": 0.9,
            },
            meanprops={
                "marker": "D",
                "markerfacecolor": "white",
                "markeredgecolor": "#222222",
                "markersize": 5,
            },
            flierprops={
                "marker": "o",
                "markerfacecolor": "none",
                "markeredgecolor": "#888888",
                "markersize": 3,
                "alpha": 0.4,
            },
        )

        # Positive values favour OC-SVM.
        ax.axhline(
            0,
            color="#333333",
            linestyle="--",
            linewidth=1,
        )

        ax.set_title(
            "Classification Performance Improvement",
            loc="left",
            pad=15,
        )

        ax.set_xlabel("Signal Strength")
        ax.set_ylabel(f"Difference in {metric.upper()} Score\n(OC-SVM − Convex Hull)")

        ax.grid(axis="y")

        ax.text(
            0.99,
            0.98,
            "Positive values favour OC-SVM",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color="#555555",
        )

        return fig, ax


def plot_model_comparison(
    summary: pd.DataFrame,
    metric: str = "f1",
    n_cells: int | None = None,
    show_error_bars: bool = True,
) -> tuple[Figure, Axes]:
    """Compare mean model scores across signal levels."""

    positions = np.arange(len(summary))
    bar_height = 0.32

    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(
            figsize=(8, 5),
            layout="constrained",
        )

        for model, offset in (
            ("chull", -bar_height / 2),
            ("svm", bar_height / 2),
        ):
            means = summary[f"{model}_mean"]

            errors = summary[f"{model}_std"].fillna(0) if show_error_bars else None

            ax.barh(
                positions + offset,
                means,
                height=bar_height,
                xerr=errors,
                linewidth=0.8,
                error_kw={
                    "ecolor": "#333333",
                    "elinewidth": 0.8,
                    "capsize": 3,
                    "capthick": 0.8,
                },
                **MODEL_STYLES[model],
            )

        labels = [
            f"{int(row.level)}. "
            f"{SIGNAL_LEVELS[int(row.level)]}\n"
            f"(n={int(row.n_cells):,})"
            for row in summary.itertuples()
        ]

        ax.set_yticks(positions)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()

        ax.set_xlabel(f"Mean {metric.upper()} Score")
        ax.set_ylabel("Signal Strength")

        title = "Classification Performance by Signal Strength"

        if n_cells is not None:
            title += f"\n(N = {n_cells:,} unique cells)"

        ax.set_title(title, loc="left", pad=15)

        # Include the full extent of the error bars.
        if show_error_bars:
            upper = max(
                (summary["chull_mean"] + summary["chull_std"].fillna(0)).max(),
                (summary["svm_mean"] + summary["svm_std"].fillna(0)).max(),
            )
        else:
            upper = 1.0

        ax.set_xlim(0, max(1.0, upper * 1.05))
        ax.xaxis.set_major_locator(MultipleLocator(0.2))

        ax.grid(axis="x")

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=2,
        )

        if show_error_bars:
            ax.text(
                1,
                1.01,
                "Error bars: ±1 SD",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=9,
                color="#555555",
            )

        return fig, ax


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Generate coverage experiment figures."
    )

    parser.add_argument(
        "--input-db",
        type=Path,
        default=DEFAULT_INPUT_DB,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--metric",
        choices=["accuracy", "precision", "recall", "f1"],
        default="f1",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display figures interactively.",
    )

    args = parser.parse_args()

    df = load_metrics(args.input_db)
    summary = summarise_metrics(df)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary.to_csv(
        args.output_dir / f"summary_{args.metric}.csv",
        index=False,
    )

    log.info("\n%s", summary.round(4).to_string(index=False))

    figures = [
        (
            plot_metric_improvement(
                df=df,
                metric=args.metric,
            )[0],
            f"metric_improvement_{args.metric}",
        ),
        (
            plot_model_comparison(
                summary=summary,
                metric=args.metric,
                n_cells=df["unique_cell"].nunique(),
            )[0],
            f"model_comparison_{args.metric}",
        ),
    ]

    for fig, filename in figures:
        save_figure(
            fig=fig,
            output_dir=args.output_dir,
            filename=filename,
        )

    if args.show:
        plt.show()

    plt.close("all")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    main()
