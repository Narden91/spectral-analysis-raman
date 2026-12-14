"""Centralized Matplotlib design tokens and publication themes for Raman plots."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors


def pastelize_color(color: str, retain: float = 0.58) -> str:
    """Blend a base color with white while keeping its original hue family."""
    rgb = np.asarray(mcolors.to_rgb(color), dtype=float)
    blended = retain * rgb + (1.0 - retain)
    return mcolors.to_hex(np.clip(blended, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Core Color Palettes
# ---------------------------------------------------------------------------

POINT_EDGE_COLOR = "#334155"
SUBJECT_SCATTER_SIZE = 45

# Explicit pastel palettes with strong separation between warm/cool families.
# These replace the previous blue/cyan pairing, which was too close in score
# plots. The hues stay colorblind-aware while remaining easy to separate
# on white backgrounds.
GROUP_COLORS = {
    "female_disease": pastelize_color("#B24C7C", retain=0.73),
    "female_control": pastelize_color("#E69F00", retain=0.74),
    "male_disease": pastelize_color("#009E73", retain=0.74),
    "male_control": pastelize_color("#4C78A8", retain=0.70),
}

# Display labels for groups
GROUP_LABELS = {
    "female_disease": "Female Disease",
    "female_control": "Female Control",
    "male_disease": "Male Disease",
    "male_control": "Male Control",
}

WHOLE_SPECTRA_RANGE_LABELS = {
    "fingerprint_1300": "Fingerprint (1300)",
    "ch_stretch_2850": "CH-stretch (2850)",
}

WHOLE_SPECTRA_RANGE_COLORS = {
    "fingerprint_1300": pastelize_color("#0072B2"),
    "ch_stretch_2850": pastelize_color("#E69F00"),
}

WHOLE_SPECTRA_NEUTRAL = "#4B5563"

# Band-category tokens shared across spectral summary and manuscript plots.
# Drawn as translucent axvspans, so hues sit a step deeper than legend-only pastels.
BAND_CATEGORY_COLORS = {
    "nucleic_acids": "#8FC5EC",
    "proteins": "#96CE9E",
    "lipids": "#F0BE83",
    "carotenoids": "#F7E381",
    "mixed": "#BFBFBF",
}
BAND_CATEGORY_LABELS = {
    "nucleic_acids": "Nucleic acids",
    "proteins": "Proteins",
    "lipids": "Lipids",
    "carotenoids": "Carotenoids",
    "mixed": "Mixed",
}


def finalize_axis(
    ax: plt.Axes,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float] | None = None,
    legend: bool = True,
    grid_alpha: float = 0.4,
) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if legend:
        ax.legend(frameon=False)
    ax.grid(True, linestyle="-", linewidth=0.6, alpha=grid_alpha)
    if not ax.figure.get_constrained_layout():
        ax.figure.tight_layout()


# Distinct sequential/categorical palette for up to 8 exploratory clusters.
CLUSTER_COLORS = [
    "#264653",
    "#2a9d8f",
    "#e9c46a",
    "#f4a261",
    "#e76f51",
    "#6d597a",
    "#b56576",
    "#eaac8b",
]


def set_gallery_theme():
    """Apply clean, high-contrast scientific Matplotlib rcParams on white surfaces."""
    mpl.rcParams.update(
        {
            # Figure properties
            "figure.facecolor": "#ffffff",
            "figure.edgecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
            # Embed TrueType fonts so vector PDFs satisfy journal submission
            # checks rather than shipping Type 3 outlines.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            # Typography
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "legend.title_fontsize": 10,
            # Axes properties (crisp white surface with 1px-equivalent hairline frame)
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=CLUSTER_COLORS),
            # Spines (remove top and right borders)
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
            # Subtle hairline grid
            "grid.color": "#e2e8f0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            # Tick properties
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            # Line properties
            "lines.linewidth": 1.5,
            "lines.markersize": 5.5,
            "lines.antialiased": True,
            # Frameless legends reduce box clutter on dense spectral axes
            "legend.frameon": False,
        }
    )


# ---------------------------------------------------------------------------
# Manuscript figure style
# ---------------------------------------------------------------------------

# elsarticle[preprint,12pt] leaves \jtype=0, so its own geometry blocks are
# skipped and size12.clo fixes \textwidth at 390pt.  Figures authored at this
# width are placed with \includegraphics[width=\textwidth] at scale 1.0, so
# the point sizes below are the sizes that actually reach the page.
MANUSCRIPT_WIDTH_PT = 390.0
MANUSCRIPT_WIDTH_IN = MANUSCRIPT_WIDTH_PT / 72.27

# Manuscript floats are placed at 0.8\textwidth, so figures are authored at
# that printed width and included at scale 1.0: the point sizes below stay the
# point sizes on the page.
FIGURE_SCALE = 0.8
FIGURE_WIDTH_IN = MANUSCRIPT_WIDTH_IN * FIGURE_SCALE


def panel_width_in(textwidth_fraction: float) -> float:
    r"""Printed width, in inches, of a float spanning this fraction of the text block.

    Used for side-by-side panels saved as separate PDFs: each is authored at the
    exact width its \includegraphics will request, so neither is rescaled and
    the two keep a common type size and a common baseline.
    """
    return MANUSCRIPT_WIDTH_IN * textwidth_fraction


def set_manuscript_theme() -> None:
    """Journal-submission rcParams: on-page point sizes, no scaling assumed."""
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "legend.fontsize": 8.5,
            "legend.title_fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.linewidth": 0.8,
            # Keep panels strictly white for print fidelity.
            "axes.facecolor": "#ffffff",
            "figure.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
            # Tight padding keeps saved PDFs within \textwidth at scale 1.0.
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.01,
            # TrueType outlines for Elsevier's PDF preflight.
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
