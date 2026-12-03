"""Render the implemented Energy pipeline and the proposed next architecture."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parents[1] / "outputs" / "energy_model_architecture"
COLORS = {
    "input": ("#eef2f7", "#5e7085"),
    "price": ("#eaf3fc", "#275e91"),
    "margin": ("#edf7f2", "#357455"),
    "change": ("#fff2dc", "#965b17"),
    "proposed": ("#f2edfa", "#6e5299"),
}


def canvas(title, subtitle, height=5):
    fig, ax = plt.subplots(figsize=(14, height))
    ax.set(xlim=(0, 14), ylim=(0, height))
    ax.axis("off")
    ax.text(0.3, height - 0.27, title, fontsize=19, weight="bold", color="#182637", va="top")
    ax.text(0.3, height - 0.72, subtitle, fontsize=10.5, color="#526170", va="top")
    return fig, ax


def box(ax, x, y, w, h, title, detail, kind="input"):
    fill, edge = COLORS[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.025,rounding_size=0.08",
                                facecolor=fill, edgecolor=edge, linewidth=1.3))
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
            fontsize=11, weight="bold", color="#182637")
    ax.text(x + w / 2, y + h * 0.32, detail, ha="center", va="center",
            fontsize=9, color="#34465a", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, kind="input"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                                 color=COLORS[kind][1], linewidth=1.35))


def foot(ax, text):
    ax.text(0.3, 0.25, text, fontsize=9.2, color="#526170")


def save(fig, name):
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=200, bbox_inches="tight", pad_inches=0.13)
    plt.close(fig)


def before_and_after():
    fig, ax = canvas("Before and after | Energy point forecast",
                     "The price and margin TCNs were trained separately. The new candidate changes their wiring.", 7.1)
    for top, before in ((5.75, True), (2.8, False)):
        ax.text(0.35, top + 0.18, "BEFORE  ·  FOUR-VERSION PIPELINE" if before
                else "AFTER  ·  BEST OBSERVED ENERGY COMBINATION",
                fontsize=10.5, weight="bold", color="#526170")
        upper, lower, mid = top - 1.14, top - 2.27, top - 1.69
        box(ax, 0.35, upper, 2.7, 0.86, "Four forecast versions",
            "3h, 2h, 1h, 0.5h  ·  F = 18")
        box(ax, 0.35, lower, 2.7, 0.86,
            "Four forecast versions" if before else "Three forecast versions",
            "3h, 2h, 1h, 0.5h  ·  F = 18" if before else "3h, 2h, 1h  ·  F = 15",
            "input" if before else "change")
        box(ax, 3.62, upper, 2.45, 0.86, "Price TCN",
            "4 heads  ·  select Energy", "price")
        box(ax, 3.62, lower, 2.45, 0.86, "Margin TCN",
            "1 head  ·  margin in MW", "margin")
        box(ax, 6.62, upper, 2.42, 0.86, "Energy base price",
            r"Inverse transform → S$/MWh", "price")
        box(ax, 6.62, lower, 2.42, 0.86, "Scarcity decision",
            "Predicted margin < 0 MW", "margin")
        box(ax, 9.78, mid, 2.15, 0.86, "Price switch",
            "Scarcity: training median\nOtherwise: base price", "input" if before else "change")
        box(ax, 12.35, mid, 1.25, 0.86, "Energy",
            "Point price", "price")
        for y, kind in ((upper, "price"), (lower, "margin")):
            arrow(ax, 3.05, y + 0.43, 3.62, y + 0.43, kind)
            arrow(ax, 6.07, y + 0.43, 6.62, y + 0.43, kind)
            arrow(ax, 9.04, y + 0.43, 9.78, mid + 0.43, kind)
        arrow(ax, 11.93, mid + 0.43, 12.35, mid + 0.43, "price")
    foot(ax, "October Energy MAE: 18.40 → 17.16 S$/MWh. Auxiliary markets retain their existing 1h outputs.")
    save(fig, "01_before_after")


def tcn_details():
    fig, ax = canvas("Inside each temporal convolutional network",
                     "History and target-period features follow separate paths until the prediction head.", 4.6)
    box(ax, 0.35, 2.13, 2.22, 0.96, "History",
        "Previous 48 half-hours\n[B, 48, F]")
    box(ax, 3.05, 2.13, 3.1, 0.96, "Four causal residual blocks",
        "32 channels  ·  kernel = 3\nDilations 1, 2, 4, 8", "price")
    box(ax, 6.58, 2.13, 2.15, 0.96, "Last hidden state",
        "Select last time step\n[B, 32]", "price")
    box(ax, 6.58, 0.85, 2.15, 0.96, "Current features",
        "Target half-hour\n[B, F]")
    box(ax, 9.19, 1.65, 1.65, 0.96, "Concatenate",
        "[B, 32 + F]", "price")
    box(ax, 11.3, 1.65, 2.35, 0.96, "Prediction heads",
        "Linear → ReLU → Linear\n16 hidden units per head", "price")
    arrow(ax, 2.57, 2.61, 3.05, 2.61)
    arrow(ax, 6.15, 2.61, 6.58, 2.61)
    arrow(ax, 8.73, 2.61, 9.19, 2.3)
    arrow(ax, 8.73, 1.33, 9.19, 1.96)
    arrow(ax, 10.84, 2.13, 11.3, 2.13)
    foot(ax, "Price heads: Energy, Primary, Contingency, Regulation. Each block uses two causal convolutions and a residual skip.")
    save(fig, "02_tcn_details")


def residual():
    fig, ax = canvas("Tested alternative | Independent 0.5h price correction",
                     "Both Energy correction variants preserve the existing 1h scarcity switch.", 4.9)
    box(ax, 0.35, 2.63, 3.15, 0.94, "1h backbone",
        "3h, 2h, 1h history and current\nEnergy and predicted margin", "price")
    box(ax, 0.35, 1.22, 3.15, 0.94, "Latest forecast update",
        "0.5h levels + (0.5h − 1h) revisions\nLoad, solar, known outage")
    box(ax, 4.27, 1.22, 2.7, 0.94, "Small MLP",
        "8 inputs → 16 (Tanh) → 1\nOptional sigmoid weight", "price")
    box(ax, 7.72, 2.63, 2.42, 0.94, "Price branch",
        "1h price + learned correction", "price")
    box(ax, 7.72, 1.22, 2.42, 0.94, "Scarcity branch",
        "Existing 1h margin rule", "margin")
    box(ax, 11.05, 1.89, 2.56, 0.94, "Energy output",
        "Scarcity: protected 1h price\nOtherwise: corrected price", "price")
    arrow(ax, 3.5, 3.1, 7.72, 3.1, "price")
    arrow(ax, 3.5, 1.69, 4.27, 1.69)
    arrow(ax, 3.5, 2.8, 4.27, 2.04, "price")
    arrow(ax, 6.97, 1.85, 7.72, 2.8, "price")
    ax.plot([3.95, 7.42], [2.34, 2.34], color=COLORS["margin"][1], lw=1.1, ls="--")
    arrow(ax, 3.5, 2.65, 3.95, 2.34, "margin")
    arrow(ax, 7.42, 2.34, 7.72, 1.86, "margin")
    arrow(ax, 10.14, 3.1, 11.05, 2.53, "price")
    arrow(ax, 10.14, 1.69, 11.05, 2.15, "margin")
    foot(ax, "October Energy MAE: additive 18.378; learned gate 18.379; best price-switch combination 17.164.")
    save(fig, "03_tested_correction")


def proposed_risk_update():
    fig, ax = canvas("Proposed | Update predicted scarcity with the latest forecast",
                     "Keep the tested Energy price path. Test whether 0.5h updates improve the margin decision.", 5.1)
    box(ax, 0.35, 3.03, 3.05, 0.88, "Four-version price TCN", "Energy base price", "price")
    box(ax, 0.35, 1.93, 3.05, 0.88, "Three-version margin TCN", "Frozen 1h margin in MW", "margin")
    box(ax, 0.35, 0.82, 3.05, 0.88, "0.5h update features", "Current levels and revisions")
    box(ax, 4.05, 0.82, 2.43, 0.88, "Revision encoder", "Small MLP", "proposed")
    box(ax, 7.08, 1.65, 2.78, 1.0, "Margin residual",
        "1h margin + predicted correction\nSupervise with realized margin", "proposed")
    box(ax, 10.71, 2.54, 2.82, 0.98, "Energy price switch",
        "Updated margin < 0 MW\nChoose base or scarcity price", "price")
    arrow(ax, 3.4, 3.47, 10.71, 3.24, "price")
    arrow(ax, 3.4, 2.37, 7.08, 2.37, "margin")
    arrow(ax, 3.4, 1.26, 4.05, 1.26)
    arrow(ax, 6.48, 1.26, 7.08, 1.93, "proposed")
    arrow(ax, 9.86, 2.15, 10.71, 2.8, "margin")
    foot(ax, "Untested. Use rolling predictions for training and hold out entire scarcity events for evaluation.")
    save(fig, "04_proposed_risk_update")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    before_and_after()
    tcn_details()
    residual()
    proposed_risk_update()
