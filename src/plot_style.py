"""Shared matplotlib style: one method -> one color everywhere (validated palette).

Categorical slots follow the validated reference order (blue, orange, aqua) and are
capped at three for all-pairs forms. Ordered parameter sweeps use a single-hue blue
ramp (light->dark). Every series also gets a distinct marker/linestyle so identity is
never carried by color alone.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # validated slots 1-4 (light surface); slot 4 needs markers/labels
BLUE_RAMP_3 = ["#86b6ef", "#2a78d6", "#104281"]  # ordinal ramp: steps 250 / 450 / 650
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#d9d8d4"
SURFACE = "#ffffff"

METHOD_STYLE = {
    "NLS (3-start)": dict(color=SERIES[0], marker="o", ls="-"),
    "MLP (L_param)": dict(color=SERIES[1], marker="s", ls="--"),
    "MLP (L_param + λ L_phys)": dict(color=SERIES[2], marker="^", ls="-."),
    # names used by the grid scripts (same colour = same kind of method everywhere)
    "NLS": dict(color=SERIES[0], marker="o", ls="-"),
    "NLS (+U)": dict(color=SERIES[0], marker="o", ls="-"),
    "MLP": dict(color=SERIES[1], marker="s", ls="--"),
    "MLP + physics loss": dict(color=SERIES[2], marker="^", ls="-."),
    "MAP-NLS": dict(color=SERIES[3], marker="D", ls=":"),
}


def apply():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.edgecolor": TEXT_2,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "legend.frameon": False,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def save(fig, stem):
    """Save vector PDF + 300-dpi PNG next to each other."""
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png")
