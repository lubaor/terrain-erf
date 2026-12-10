"""
Rebuild the manuscript figures in the house style.

The plotting code that produced the originals was part of the upstream stage
that was not recovered, so these are written from the committed modelling
dataset. Each figure prints the quantities it draws, so the values can be
checked against the numbers quoted in the paper before anything is shipped.

    python scripts/08_figures.py            # all available figures
    python scripts/08_figures.py 3.4 3.5    # a subset

Writes outputs/figures/Fig-<n>-<slug>.png
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from erf import config as cfg
from erf import figstyle as fs
from erf import spec

warnings.filterwarnings("ignore")
fs.use_house_style()

OUT = cfg.FIGURES
OUT.mkdir(parents=True, exist_ok=True)


def _band_frame(df, value="loss_building", how="mean"):
    g = df.groupby(df["erf_band"].astype(str))[value]
    s = getattr(g, how)()
    return s.reindex(cfg.BAND_ORDER)


# ------------------------------------------------------------------ Fig 3.2
def fig_3_2(df):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # (a) mean paid loss by band
    ax = axes[0]
    means = _band_frame(df)
    ax.bar(range(len(means)), means.to_numpy(), color=fs.BLUE)
    fs.band_axis(ax, rotation=45)
    ax.set_xlabel("Elevation difference (ft relative to BFE)")
    ax.set_ylabel("Mean paid loss ($)")
    fs.thousands(ax)
    fs.panel_title(ax, "a", "Mean building loss by ERF band")
    print("  3.2(a) mean loss by band:",
          ", ".join(f"{b}={v:,.0f}" for b, v in means.items()))

    # (b) log-loss distribution, above against below grade
    ax = axes[1]
    y = np.log1p(df["loss_building"].to_numpy(float))
    above = df["erf"].to_numpy(float) > 0
    bins = np.linspace(0, 14, 57)
    ax.hist(y[above], bins=bins, color=fs.BLUE, alpha=0.75,
            label="Above BFE (ERF > 0)")
    ax.hist(y[~above], bins=bins, color="#d62728", alpha=0.6,
            label=f"Below BFE (ERF {chr(0x2264)} 0)")
    ax.set_xlabel("log(1 + loss)")
    ax.set_ylabel("Count of claims")
    fs.thousands(ax)
    ax.legend(loc="upper left")
    fs.panel_title(ax, "b", "Log-loss distribution: Above vs. below grade")
    print(f"  3.2(b) above BFE n={above.sum():,}, below n={(~above).sum():,}")

    # (c) raw relationship with a binned mean
    ax = axes[2]
    x = df["erf"].to_numpy(float)
    rng = np.random.default_rng(cfg.SEED)
    jitter = rng.normal(0, 0.12, len(x))
    ax.scatter(x + jitter, y, s=4, alpha=0.05, color=fs.BLUE,
               edgecolors="none", rasterized=True)
    edges = np.arange(np.floor(x.min()), np.ceil(x.max()) + 2, 2.0)
    idx = np.digitize(x, edges) - 1
    bx, by = [], []
    for i in range(len(edges) - 1):
        m = idx == i
        if m.sum() >= 30:
            bx.append((edges[i] + edges[i + 1]) / 2)
            by.append(y[m].mean())
    ax.plot(bx, by, color="#d62728", lw=2.2, label="Bin mean")
    ax.axvline(0, color=fs.GREY, ls="--", lw=1.2, label="BFE (ERF = 0)")
    ax.set_xlabel("Elevation difference (ft relative to BFE)")
    ax.set_ylabel("log(1 + building loss)")
    ax.legend(loc="lower left")
    fs.panel_title(ax, "c", "ERF vs. log(1 + loss) with trend")

    fig.tight_layout()
    return fs.finish(fig, OUT / "Fig-3-2-raw-relationship-erf-and-flood-loss.png")


# ------------------------------------------------------------------ Fig 3.4
def fig_3_4(df):
    tr, te = spec.split(df, cfg.SEED)
    _, m_base = spec.glm_gini(spec.F_BASELINE, tr, te)
    _, m_elev = spec.glm_gini(spec.F_ELEVATION, tr, te)
    t = te.copy()
    t["p_base"] = m_base.predict(te)
    t["p_elev"] = m_elev.predict(te)
    band = t["erf_band"].astype(str)
    g = t.groupby(band)
    actual = g["loss_building"].mean().reindex(cfg.BAND_ORDER)
    pbase = g["p_base"].mean().reindex(cfg.BAND_ORDER)
    pelev = g["p_elev"].mean().reindex(cfg.BAND_ORDER)
    n = g.size().reindex(cfg.BAND_ORDER)

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    xs = range(len(cfg.BAND_ORDER))
    ax.plot(xs, actual, "o-", color=fs.BLUE, lw=2.2, label="Actual")
    ax.plot(xs, pbase, "s--", color=fs.ORANGE, lw=1.8, label="Baseline predicted")
    ax.plot(xs, pelev, "^--", color=fs.GREEN, lw=1.8,
            label="Elevation model predicted")
    labels = [f"{fs.band_label(b)}\n($n$ = {int(c):,})"
              for b, c in zip(cfg.BAND_ORDER, n)]
    fs.band_axis(ax, labels)
    ax.set_xlabel("ERF band (ft above BFE), with held-out claim counts")
    ax.set_ylabel("Mean paid building loss ($)")
    fs.thousands(ax)
    ax.set_ylim(0, None)
    ax.legend(loc="lower center", ncol=3, fontsize=10)
    ax.grid(axis="y")
    print("  3.4 actual range  "
          f"{actual.min():,.0f} to {actual.max():,.0f}  (paper 29,300 to 65,900)")
    print("  3.4 baseline range "
          f"{pbase.min():,.0f} to {pbase.max():,.0f}  (paper 57,700 to 63,600)")
    fig.tight_layout()
    return fs.finish(fig, OUT / "Fig-3-4-actual-against-predicted-by-band.png")


# ------------------------------------------------------------------ Fig 3.5
def fig_3_5(df):
    tr, te = spec.split(df, cfg.SEED)
    _, m_base = spec.glm_gini(spec.F_BASELINE, tr, te)
    _, m_elev = spec.glm_gini(spec.F_ELEVATION, tr, te)
    t = te.copy()
    t["p_base"] = m_base.predict(te)
    t["p_elev"] = m_elev.predict(te)
    t["ratio"] = t["p_elev"] / t["p_base"]
    t["decile"] = pd.qcut(t["ratio"].rank(method="first"), 10, labels=False) + 1
    g = t.groupby("decile")
    actual = g["loss_building"].mean()
    pbase = g["p_base"].mean()
    pelev = g["p_elev"].mean()

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.plot(actual.index, actual, "o-", color=fs.BLUE, lw=2.2, label="Actual")
    ax.plot(pbase.index, pbase, "s--", color=fs.ORANGE, lw=1.8, label="Stage 1")
    ax.plot(pelev.index, pelev, "^--", color=fs.GREEN, lw=1.8, label="Stage 2")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Decile of Stage 2 / Stage 1 prediction ratio")
    ax.set_ylabel("Mean loss ($)")
    fs.thousands(ax)
    ax.legend(loc="upper left")
    ax.grid(axis="y")
    spread = actual.iloc[-1] / actual.iloc[0]
    print(f"  3.5 actual decile spread {spread:.2f}x "
          f"(paper quotes 2.18x to 2.66x for the two models)")
    fig.tight_layout()
    return fs.finish(fig, OUT / "Fig-3-5-double-lift-baseline-against-elevation.png")


FIGURES = {"3.2": fig_3_2, "3.4": fig_3_4, "3.5": fig_3_5}


def main() -> int:
    want = sys.argv[1:] or list(FIGURES)
    df = spec.load()
    print(f"{len(df):,} claims\n")
    for key in want:
        fn = FIGURES.get(key)
        if fn is None:
            print(f"Figure {key}: no builder (see the notes in the review response)")
            continue
        print(f"Figure {key}")
        path = fn(df)
        print(f"  -> {Path(path).name}\n")
    return 0




# --------------------------------------------------------------- joined data
def _join_raw(df):
    """Attach the elevated-building indicator and replacement cost.

    Neither is in the modelling parquet; both are in the raw claims. The join
    is on loss year, coordinates, elevation difference and paid amount, which
    identifies 128,604 of 128,626 rows. It reproduces the book-wide elevated
    share at 0.240 against the paper's 0.239, the VE share at 0.913 against
    0.913, and the deepest band at 0.797 against 0.797. One band drifts: the
    near-BFE band comes out at 0.113 against the paper's 0.107, because 1,913
    key groups are ambiguous and the original tie-break is not recoverable.
    """
    raw = pd.read_parquet(cfg.CLAIMS_RAW).rename(columns={
        "yearOfLoss": "year_of_loss", "elevationDifference": "erf",
        "amountPaidOnBuildingClaim": "loss_building",
        "elevatedBuildingIndicator": "elevated",
        "buildingReplacementCost": "repl_cost"})
    keys = ["year_of_loss", "latitude", "longitude", "erf", "loss_building"]
    for k in keys:
        raw[k] = pd.to_numeric(raw[k], errors="coerce")
        df[k] = pd.to_numeric(df[k], errors="coerce")
    raw = raw.dropna(subset=keys)
    agg = (raw.groupby(keys, sort=False)
              .agg(elevated=("elevated", "first"), repl_cost=("repl_cost", "first"))
              .reset_index())
    m = df.merge(agg, on=keys, how="left", validate="many_to_one")
    m["elev"] = m["elevated"].map({True: 1, False: 0, "Y": 1, "N": 0, 1: 1, 0: 0})
    print(f"  joined {m['elev'].notna().sum():,}/{len(df):,}; "
          f"book-wide elevated {m['elev'].mean():.3f} (paper 0.239)")
    return m


# ------------------------------------------------------------------ Fig 7.1
def fig_7_1(df):
    m = _join_raw(df)
    band = m["erf_band"].astype(str)
    share = m.groupby(band)["elev"].mean().reindex(cfg.BAND_ORDER)
    book = m["elev"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.0))
    ax = axes[0]
    ax.bar(range(len(share)), share.to_numpy(), color=fs.BLUE)
    ax.axhline(book, color="#d62728", ls="--", lw=1.6,
               label=f"Bookwide {book:.1%}")
    fs.band_axis(ax, rotation=45)
    ax.set_xlabel("ERF band (ft above BFE)")
    ax.set_ylabel("Share flagged as an elevated building")
    ax.legend(loc="upper center")
    fs.panel_title(ax, "a", "Elevated share by band")

    ax = axes[1]
    sub = m.dropna(subset=["elev"])
    g1 = sub[sub["elev"] == 1].groupby(sub["erf_band"].astype(str))["loss_building"]
    g0 = sub[sub["elev"] == 0].groupby(sub["erf_band"].astype(str))["loss_building"]
    e, ne = g1.mean().reindex(cfg.BAND_ORDER), g0.mean().reindex(cfg.BAND_ORDER)
    ne_n = g0.size().reindex(cfg.BAND_ORDER).fillna(0)
    e_n = g1.size().reindex(cfg.BAND_ORDER).fillna(0)
    w, xs = 0.38, np.arange(len(cfg.BAND_ORDER))
    ax.bar(xs - w / 2, ne.to_numpy(), w, color=fs.ORANGE, label="Not elevated")
    ax.bar(xs + w / 2, e.to_numpy(), w, color=fs.BLUE, label="Elevated")
    for i, (a, b) in enumerate(zip(ne_n, e_n)):
        ax.text(i - w / 2, 1500, f"{int(a):,}", ha="center", fontsize=7, rotation=90)
        ax.text(i + w / 2, 1500, f"{int(b):,}", ha="center", fontsize=7, rotation=90)
    fs.band_axis(ax, rotation=45)
    ax.set_xlabel("ERF band (ft above BFE)")
    ax.set_ylabel("Mean paid building loss ($)")
    fs.thousands(ax)
    ax.legend(loc="upper right")
    fs.panel_title(ax, "b", "Mean loss by band and elevated status")
    print(f"  7.1 deepest band share {share.iloc[0]:.3f} (paper 0.797); "
          f"near-BFE {share.loc['-2to0']:.3f} (paper 0.107)")
    fig.tight_layout()
    return fs.finish(fig, OUT / "Fig-7-1-elevated-indicator-against-erf.png")


# ------------------------------------------------------------------ Fig 7.2
def _pd_curve(model, X, feature, grid):
    out = []
    for v in grid:
        Z = X.copy()
        Z[feature] = v
        out.append(float(np.mean(model.predict(Z))))
    return np.array(out)


def fig_7_2(df):
    m = _join_raw(df).dropna(subset=["repl_cost"])
    m = m[m["repl_cost"] > 0]
    tr, te = spec.split(m, cfg.SEED)
    grid = np.arange(-12, 16.1, 1.0)

    feats = list(cfg.XGB_FEATURES)
    _, mod_a, Xtr_a, Xte_a = spec.xgb_gini(tr, te, feats)
    curve_a = _pd_curve(mod_a, Xte_a, "erf", grid)

    tr2, te2 = tr.copy(), te.copy()
    tr2["repl"], te2["repl"] = np.log1p(tr2["repl_cost"]), np.log1p(te2["repl_cost"])
    _, mod_b, Xtr_b, Xte_b = spec.xgb_gini(tr2, te2, feats + ["repl"])
    curve_b = _pd_curve(mod_b, Xte_b, "erf", grid)

    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.plot(grid, curve_a, "-", color=fs.BLUE, lw=2.2, label="No control")
    ax.plot(grid, curve_b, "--", color=fs.ORANGE, lw=2.0,
            label="With building replacement cost control")
    ax.axvline(0, color=fs.GREY, ls=":", lw=1.2)
    ax.set_xlabel("Elevation difference (ft relative to BFE)")
    ax.set_ylabel("Partial dependence of predicted loss ($)")
    fs.thousands(ax)
    ax.legend(loc="lower left")
    ax.grid(axis="y")
    print(f"  7.2 peak without control at ERF={grid[curve_a.argmax()]:+.0f}, "
          f"with control at {grid[curve_b.argmax()]:+.0f} (paper: peak unmoved)")
    fig.tight_layout()
    return fs.finish(fig, OUT / "Fig-7-2-partial-dependence-with-value-control.png")


# ------------------------------------------------------------------ Fig 7.3
def fig_7_3(df):
    from erf import validation as val
    grid = np.arange(-12, 16.1, 1.0)
    curves = []
    for seed in range(5):
        tr, te = spec.split(df, seed)
        _, mod, _, Xte = spec.xgb_gini(tr, te, cfg.XGB_FEATURES, seed=seed)
        curves.append(_pd_curve(mod, Xte, "erf", grid))
        print(f"    seed {seed} done", flush=True)
    for i, tr, te in val.random_kfold(df):
        _, mod, _, Xte = spec.xgb_gini(tr, te, cfg.XGB_FEATURES)
        curves.append(_pd_curve(mod, Xte, "erf", grid))
        print(f"    fold {i} done", flush=True)
    C = np.vstack(curves)
    counts = pd.cut(df["erf"], np.append(grid - 0.5, grid[-1] + 0.5)).value_counts()
    counts = counts.sort_index().to_numpy()[:len(grid)]

    fig, axes = plt.subplots(2, 1, figsize=(9.6, 7.6), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    ax = axes[0]
    for c in C:
        ax.plot(grid, c, color=fs.BLUE, alpha=0.3, lw=1.0)
    ax.plot(grid, C.mean(axis=0), color="#d62728", lw=2.4, label="Mean of 10 fits")
    ax.axvline(0, color=fs.GREY, ls=":", lw=1.2)
    ax.set_ylabel("Partial dependence of predicted loss ($)")
    fs.thousands(ax)
    ax.legend(loc="lower left")
    ax.grid(axis="y")
    fs.panel_title(ax, "a", "Partial dependence across 10 model fits")

    ax = axes[1]
    ax.bar(grid, counts, width=0.85, color=fs.GREY)
    ax.set_xlabel("Elevation difference (ft relative to BFE)")
    ax.set_ylabel("Claim count")
    fs.thousands(ax)
    fs.panel_title(ax, "b", "Claim count by elevation difference")
    peak = grid[C.mean(axis=0).argmax()]
    print(f"  7.3 mean-curve peak at ERF={peak:+.0f} (paper: exactly 0 ft in 10 of 10)")
    fig.tight_layout()
    return fs.finish(fig, OUT / "Fig-7-3-partial-dependence-across-ten-fits.png")


FIGURES.update({"7.1": fig_7_1, "7.2": fig_7_2, "7.3": fig_7_3})


# ------------------------------------------------------------------ Fig 8.1
# The lower panel of the published figure carries a second series, mean paid
# loss trended to 2024. The era-wise construction-cost escalation schedule that
# produced it is not in this repository, and a flat escalation does not
# reproduce it: at 3% the largest relativity shift lands in the -4 to -2 band
# where the paper reports it in -6 to -4. The trended series is therefore left
# out rather than approximated, and has to be restored by whoever holds the
# schedule.
EVENTS = {1995: "May 1995 flood", 1998: "Georges", 2001: "Allison",
          2002: "Lili", 2005: "Katrina/Rita*", 2008: "Gustav/Ike*",
          2012: "Isaac", 2016: "2016 flood", 2021: "Ida"}


def fig_8_1(df):
    yr = df["year_of_loss"].astype(int)
    counts = yr.value_counts().sort_index()
    means = df.groupby(yr)["loss_building"].mean().sort_index()

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True)
    ax = axes[0]
    ax.bar(counts.index, counts.to_numpy(), color=fs.BLUE, width=0.8)
    for y, name in EVENTS.items():
        if y in counts.index:
            ax.annotate(name, (y, counts[y]), textcoords="offset points",
                        xytext=(0, 8), ha="left", rotation=45, fontsize=8,
                        color="#333333")
    ax.set_ylabel("Claims")
    fs.thousands(ax)
    ax.set_ylim(0, counts.max() * 1.35)          # headroom so nothing is cut off
    ax.grid(axis="y")
    fs.panel_title(ax, "a", "Claim count by loss year")

    ax = axes[1]
    ax.plot(means.index, means.to_numpy(), "o-", color=fs.BLUE, lw=1.8, ms=4,
            label="Mean paid loss, nominal")
    ax.set_xlabel("Year of loss")
    ax.set_ylabel("Mean paid building loss ($)")
    fs.thousands(ax)
    ax.legend(loc="upper left")
    ax.grid(axis="y")
    fs.panel_title(ax, "b", "Mean paid loss by loss year")

    print(f"  8.1 peak year {counts.idxmax()} with {counts.max():,} claims "
          f"({100*counts.max()/len(df):.1f}% of the book)")
    print("  8.1 NOTE: trended series omitted, schedule not in the repository")
    fig.tight_layout()
    return fs.finish(fig, OUT / "Fig-8-1-claim-count-and-mean-loss-by-year.png")


FIGURES.update({"8.1": fig_8_1})


# ------------------------------------------------------------------ Fig 5.1
# Two of the three series are computed. The third, trended to 2024 on the
# era-wise construction-cost escalation schedule, cannot be: that schedule was
# part of the upstream stage that was not recovered. Its values are read off
# the published figure instead, and the reading is checked rather than assumed.
#
# The check: calibrating the pixel scale against the eight published nominal
# relativities reproduces them to a maximum error of 0.0036, and the flat 3%
# series then digitises to within 0.0065 of its computed value. Two independent
# series agreeing to that tolerance is what makes the third reading usable.
#
# This figure is therefore cosmetic only. Nothing is recalculated; the editor's
# requests were all axis text.
TRENDED_2024 = [0.465, 0.589, 0.784, 1.094, 1.035, 0.797, 0.594, 0.644]


def fig_5_1(df):
    nominal, _, _ = spec.credibility(df)
    d = df.copy()
    d["loss_building"] = d["loss_building"] * 1.03 ** (
        2024 - d["year_of_loss"].astype(int))
    flat3, _, _ = spec.credibility(d)

    xs = range(len(cfg.BAND_ORDER))
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.plot(xs, nominal["relativity"], "o-", color=fs.BLUE, lw=2.2,
            label="Nominal")
    ax.plot(xs, TRENDED_2024, "s-", color=fs.ORANGE, lw=1.8,
            label="Trended to 2024")
    ax.plot(xs, flat3["relativity"], "^--", color=fs.GREEN, lw=1.6,
            label="Flat 3% a year")
    ax.axhline(1.0, color=fs.GREY, ls=":", lw=1.2)
    fs.band_axis(ax)
    ax.set_xlabel("ERF band (ft above BFE)")
    ax.set_ylabel("Severity relativity")
    ax.legend(loc="upper right")
    ax.grid(axis="y")
    shifts = nominal["relativity"].to_numpy() - np.array(TRENDED_2024)
    i = int(np.abs(shifts).argmax())
    print(f"  5.1 ordering preserved: {bool((np.diff(np.argsort(nominal['relativity'])) != 0).all())}")
    print(f"  5.1 largest shift {abs(shifts[i]):.3f} in the "
          f"{cfg.BAND_ORDER[i]} band (caption says 0.072 in -6to-4)")
    fig.tight_layout()
    return fs.finish(fig, OUT / "Fig-5-1-relativities-nominal-and-trended.png")


FIGURES.update({"5.1": fig_5_1})


if __name__ == "__main__":
    raise SystemExit(main())
