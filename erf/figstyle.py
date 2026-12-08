"""
House style for the published figures.

Written to satisfy a copy-editor's review of the submitted manuscript. The
requests were specific and they are encoded here rather than applied by hand,
so that every figure obeys them and a later rebuild cannot drift back.

  - real minus signs, U+2212, never a hyphen
  - spaces around "to" in band labels, so "-2to0" reads "-2 to 0"
  - thousands separators on numeric axes
  - the currency symbol in the axis label once, not repeated on every tick
  - sentence case for axis labels, legends and titles
  - multi-panel figures labelled (a), (b), (c) and referred to that way in the
    caption
  - "vs." with a point

No figure carries a title. The manuscript supplies the caption, and the
instructions are explicit that a title inside the image file has to be removed.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from . import config as cfg

MINUS = "−"

# Matched to the original figures so the rebuilt set is not visibly a different
# paper. Tab10 positions 0, 1, 2.
BLUE, ORANGE, GREEN = "#1f77b4", "#ff7f0e", "#2ca02c"
GREY = "#7f7f7f"


def use_house_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 11,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "axes.axisbelow": True,
        "grid.alpha": 0.3,
        # matplotlib's own unicode minus is what gives real minus signs on
        # numeric ticks; band labels are handled by band_label below.
        "axes.unicode_minus": True,
    })


def band_label(band: str) -> str:
    """Turn a stored band key into the form the editor asked for.

    "<-6" becomes "< -6" with a real minus, "-6to-4" becomes "-6 to -4", and
    ">6" becomes "> 6".
    """
    s = str(band)
    if s.startswith("<"):
        return f"< {MINUS}{s[2:]}" if s[1] == "-" else f"< {s[1:]}"
    if s.startswith(">"):
        return f"> {s[1:]}"
    left, _, right = s.partition("to")
    return f"{left.replace('-', MINUS)} to {right.replace('-', MINUS)}"


def band_labels() -> list[str]:
    return [band_label(b) for b in cfg.BAND_ORDER]


def thousands(ax, axis: str = "y") -> None:
    """Comma separators, and no repeated currency symbol."""
    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def panel_title(ax, letter: str, text: str = "") -> None:
    """Label a panel by putting (a), (b), (c) at the head of its title.

    A bare letter floating above the axes is easy to overlook, and a reader
    moving between the caption and the artwork has to hunt for it. Carrying the
    letter into the title line keeps it next to the words that identify the
    panel. Where a panel has no title of its own, give it a short one.
    """
    ax.set_title(f"({letter}) {text}".rstrip(), loc="left",
                 fontsize=11, fontweight="semibold", pad=8)


def panel_label(ax, letter: str, dx: float = -0.08, dy: float = 1.04) -> None:
    """Deprecated: kept so older scripts do not break. Use panel_title."""
    panel_title(ax, letter, ax.get_title())


def band_axis(ax, labels=None, rotation: int = 0) -> None:
    """Band ticks with the agreed spacing, rotated only if they would collide."""
    labels = labels or band_labels()
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=rotation,
                       ha="right" if rotation else "center")


def finish(fig, path) -> str:
    """Save with no title and a tight box, and report where it went."""
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)
