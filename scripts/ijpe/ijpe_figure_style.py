"""Common publication style for IJPE figures (Matplotlib)."""
import matplotlib as mpl
INK = "#263238"
GRAY = "#65717A"
RULE = "#B3BDC3"
LIGHT = "#F2F4F5"
BLUE = "#32658C"
BLUE_LIGHT = "#DCE8F0"
AMBER = "#A96A22"
AMBER_LIGHT = "#F5E5D2"
WHITE = "#FFFFFF"
# Reference full text width in the Elsevier CAS single-column class, in inches.
WIDTH = 6.05

def apply_style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 9.5,
        "axes.labelcolor": INK, "axes.edgecolor": GRAY,
        "axes.linewidth": .65, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "xtick.color": GRAY, "ytick.color": GRAY,
        "text.color": INK, "legend.fontsize": 8.3, "legend.frameon": False,
        "figure.facecolor": WHITE, "axes.facecolor": WHITE,
        "savefig.facecolor": WHITE, "savefig.transparent": False,
        "grid.color": RULE, "grid.linewidth": .45, "grid.alpha": .5,
        "lines.linewidth": 1.4, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
