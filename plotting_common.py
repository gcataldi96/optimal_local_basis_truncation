from __future__ import annotations

import colorsys
import logging
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache"
CACHE_DIR.mkdir(exist_ok=True)
MPLCONFIG_DIR = CACHE_DIR / "matplotlib"
MPLCONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

import matplotlib
import numpy as np
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, to_rgb
from matplotlib.ticker import FuncFormatter


def _in_ipykernel() -> bool:
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and hasattr(shell, "kernel")


if not _in_ipykernel() and "MPLBACKEND" not in os.environ:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

logging.getLogger("fontTools").setLevel(logging.ERROR)  # font-subsetting chatter in mathtext mode

DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "figures"

TEXTWIDTH_PT = 510.0
COLUMNWIDTH_PT = 246.0
FONTSIZE = 10

SAVE_PLOT_KWARGS = {"bbox_inches": "tight", "transparent": False}


def use_tex() -> bool:
    """LaTeX text rendering, as in the published figures, if a TeX installation is found.

    Set the environment variable LBO_USETEX=0 (or 1) to force matplotlib's mathtext
    (or LaTeX). The mathtext fallback uses Computer Modern fonts, so the figures
    differ from the published ones only in minor typographic details.
    """
    forced = os.environ.get("LBO_USETEX")
    if forced is not None:
        return forced.strip().lower() not in {"", "0", "false", "no", "off"}
    return all(shutil.which(exe) for exe in ("latex", "dvipng", "kpsewhich"))


def configure_matplotlib(fontsize: int = FONTSIZE) -> None:
    FIGURES_DIR.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": fontsize,
            "xtick.labelsize": fontsize,
            "ytick.labelsize": fontsize,
            "legend.fontsize": fontsize,
            "legend.title_fontsize": fontsize,
            "legend.borderpad": 0.3,
            "legend.handletextpad": 0.5,
            "legend.borderaxespad": 1.0,
            "legend.columnspacing": 1.0,
            "axes.labelsize": fontsize,
            "axes.titlesize": fontsize,
            "lines.linewidth": 2,
            "lines.color": "k",
            "figure.titlesize": fontsize,
            "savefig.format": "pdf",
            "savefig.dpi": 72.27,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    if use_tex():
        plt.rcParams.update(
            {
                "text.usetex": True,
                "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
                "font.family": "serif",
                "font.serif": ["Computer Modern Roman"],
            }
        )
    else:
        plt.rcParams.update(
            {
                "text.usetex": False,
                "mathtext.fontset": "cm",
                "font.family": "serif",
                "font.serif": ["cmr10", "DejaVu Serif"],
                "axes.formatter.use_mathtext": True,
                "axes.unicode_minus": False,
            }
        )


def save_figure(stem: str, *, fig=None, tight: bool = True, show: bool | None = None, close: bool = True) -> None:
    if fig is None:
        fig = plt.gcf()
    if show is None:
        show = _in_ipykernel() or bool(plt.isinteractive())
    if tight:
        fig.savefig(FIGURES_DIR / f"{stem}.pdf", **SAVE_PLOT_KWARGS)
    else:  # fixed page size (the figure is composed further in a vector-graphics editor)
        fig.savefig(FIGURES_DIR / f"{stem}.pdf")
    if show:
        plt.show()
    if close:
        plt.close(fig)


def load_npz_dataset(name: str) -> dict[str, np.ndarray | float | int]:
    path = DATA_DIR / f"{name}.npz"
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].item() if archive[key].shape == () else archive[key].copy() for key in archive.files}


def set_size(
    width_pt: float,
    fraction: float = 1,
    subplots: tuple[int, int] = (1, 1),
    height_factor: float = 1.0,
) -> tuple[float, float]:
    fig_width_pt = width_pt * fraction
    inches_per_pt = 1 / 72.27
    golden_ratio = (5**0.5 - 1) / 2
    fig_width_in = fig_width_pt * inches_per_pt
    fig_height_in = fig_width_in * golden_ratio * (subplots[0] / subplots[1])
    return (fig_width_in, fig_height_in * height_factor)


def discrete_cmap_from(name: str, n: int, vmin: float = 0.25, vmax: float = 0.95, reverse: bool = False):
    """Return (ListedColormap, BoundaryNorm) with n discrete colors sampled in [vmin, vmax]."""
    base = matplotlib.colormaps[name + ("_r" if reverse else "")]
    cmap = ListedColormap(base(np.linspace(vmin, vmax, n)), name=f"{name}_{n}")
    norm = BoundaryNorm(np.arange(0.5, n + 1.5, 1.0), cmap.N)
    return cmap, norm


def truncated_cmap(name: str, vmin: float = 0.0, vmax: float = 0.85, n: int = 256):
    """Continuous colormap restricted to [vmin, vmax] of the base one (keeps the light end visible)."""
    base = matplotlib.colormaps[name]
    return LinearSegmentedColormap.from_list(f"{name}_{vmin}_{vmax}", base(np.linspace(vmin, vmax, n)))


def lighten_color(color, amount: float = 0.5):
    """Lighten a matplotlib color by scaling (1 - luminosity) by `amount`."""
    h, l, s = colorsys.rgb_to_hls(*to_rgb(color))
    return colorsys.hls_to_rgb(h, 1 - amount * (1 - l), s)


def line_with_light_marker(base, *, ms: float = 3.5, lw: float = 1.0, mew: float = 1.3, face_amt: float = 0.45) -> dict:
    """Line and marker edge in `base`, marker face in a lightened `base`."""
    return {
        "color": base,
        "markeredgecolor": base,
        "markerfacecolor": lighten_color(base, face_amt),
        "markeredgewidth": mew,
        "linewidth": lw,
        "markersize": ms,
    }


@FuncFormatter
def fake_log(x, pos):
    """Tick labels 10^x for axes whose coordinates are already log10 values."""
    return r"$10^{%d}$" % (x)


def panel_label(ax, text: str, xy=(1, 1), fontsize: int = FONTSIZE + 1, offset=(-4, -4), **kwargs) -> None:
    ax.annotate(
        text,
        xy=xy,
        xycoords="axes fraction",
        xytext=offset,
        textcoords="offset points",
        fontsize=fontsize,
        ha=kwargs.pop("ha", "right"),
        va=kwargs.pop("va", "top"),
        **kwargs,
    )
