"""Matplotlib style for the figures of the paper.

Sans-serif type (Arial metrics), bold lower-case panel letters outside the axes, a muted colour set in which every
estimator keeps one colour and one marker in every figure, full frames with outward ticks on the left and bottom, and
values written next to the marks where that saves the reader a look at the axis. Figures are sized for the printed
text width (7.2 in) or a single column (3.5 in) and saved as vector PDF and 300 dpi PNG.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL_W = 3.5      # in, one column
TEXT_W = 7.2     # in, full text width

# One colour per role. OKABE_ITO is a second name for the same palette, used by the figure code.
PALETTE = dict(black="#222222", orange="#D9822B", sky="#8DB9E0", green="#16877F", yellow="#E3BC3C",
               blue="#3F6FB0", vermillion="#C24A35", purple="#8866B0", grey="#8C8C8C")
OKABE_ITO = PALETTE
SOFT = dict(green="#CFE8E5", orange="#F6E0C8", blue="#D6E2F2", purple="#E4DBEF", grey="#EFEFEF", vermillion="#F3D5CE",
            yellow="#F7EDC9")

# method -> (colour, marker, linestyle, label used in the paper)
METHOD = {
    "nls": (PALETTE["blue"], "o", "-", "Least squares (LS)"),
    "map": (PALETTE["orange"], "D", "--", "MAP fit"),
    "net": (PALETTE["grey"], "s", ":", "Network, no physics term"),
    "netphys": (PALETTE["green"], "^", "-.", "Network"),
    "crlb": (PALETTE["black"], None, "-", "Cramér–Rao bound"),
}
SANS = ["Arial", "Liberation Sans", "Arimo", "Nimbus Sans", "DejaVu Sans"]


def _sans():
    from matplotlib import font_manager as fm
    for name in SANS:
        try:
            fm.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    return "DejaVu Sans"


def apply():
    face = _sans()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": SANS,
        "mathtext.fontset": "custom",
        "mathtext.rm": face,
        "mathtext.it": f"{face}:italic",
        "mathtext.bf": f"{face}:bold",
        "mathtext.fallback": "stixsans",
        "font.size": 8,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.2,
        "lines.markersize": 4.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.top": False,
        "ytick.right": False,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.minor.size": 1.7,
        "ytick.minor.size": 1.7,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.borderaxespad": 0.3,
        "errorbar.capsize": 1.5,
        "axes.grid": False,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_letter(ax, s, dx=-26.0, dy=7.0):
    """Bold lower-case panel letter above the top-left corner of the axes (offsets in points)."""
    ax.annotate(s, xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy), textcoords="offset points",
                fontsize=11, fontweight="bold", ha="left", va="bottom", annotation_clip=False)


def title(ax, letter, text="", dx=-26.0):
    """Panel letter (bold, outside the frame) and a short title, left-aligned above the axes."""
    panel_letter(ax, letter, dx=dx)
    if text:
        ax.set_title(text, loc="left", fontsize=8.5, pad=5)


def pct(v, _pos=None):
    """Tick label for a fraction on a log axis: 0.003 -> 0.3%, 0.02 -> 2%, 3 -> 300%."""
    return f"{100 * v:.3g}%"


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
