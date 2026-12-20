"""Plot style matching the slide deck (navy text, deck blue, slate grey, deck gold)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

INK = "#0B1A33"       # titles, labels, ticks
SLATE = "#3C4E6B"     # secondary text
HAIR = "#D5DDEA"      # grid lines and connectors
BLUE = "#1D5F8A"      # pooled (hierarchical) estimates
DECK_BLUE = "#2E8BC0" # deck accent blue
DECK_RED = "#D9534F"  # deck accent red (fails)
DECK_GREEN = "#3BA57A" # deck accent green (passes)
DECK_LIGHT = "#C9D3E3" # deck light grey-blue
GREY = "#6E7B8F"      # unpooled estimates
GOLD = "#F2B33D"      # deck gold: population band, Radial Velocity Model
GOLD_DARK = "#CC8A0E" # deck gold darkened (same hue): thin lines and text on white
GOLD_TINT = "#FBE8C5" # deck gold, 30% tint

# one colour per model, used wherever the three models appear together
MODEL_COLOURS = {"distance": "#1D5F8A", "rv": GOLD, "metallicity": "#8C5A9E"}
MODEL_NAMES = {"distance": "Distance Model", "rv": "Radial Velocity Model", "metallicity": "Metallicity Model"}


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Calibri", "Carlito", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.labelsize": 11.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK, "ytick.color": INK,
        "legend.frameon": False, "legend.fontsize": 10.5,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white",
    })


def plain_log_axis(axis, subs=(1.0, 2.0, 5.0)):
    """Log axis with plain number labels (1, 2, 5, 10, ...) instead of powers of ten."""
    axis.set_major_locator(LogLocator(base=10, subs=subs))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())
