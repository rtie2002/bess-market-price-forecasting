"""Draw the implemented calendar-conditioned BESS forecasting pipeline."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as PlotPath


OUT = Path(__file__).resolve().parent / "calendar_conditioning"
INK = "#192938"
MUTED = "#46586a"
PALETTE = {
    "data": ("#e8f1f6", "#426c83"),
    "temporal": ("#e4edf2", "#3a647b"),
    "calendar": ("#eee7f6", "#76548f"),
    "update": ("#faeedb", "#9a6326"),
    "heads": ("#e9f2ed", "#42735c"),
    "decision": ("#e1efeb", "#3e786d"),
    "neutral": ("#f0f3f6", "#65798b"),
}


def card(ax, x, y, w, h, title, body="", kind="neutral", *, size=9.0, heading=10.5):
    """Place a labelled operation at explicit diagram coordinates."""
    fill, edge = PALETTE[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=fill, edgecolor=edge, linewidth=1.0, zorder=3))
    ax.text(x + w / 2, y + h * (0.73 if body else 0.5), title, ha="center", va="center",
            fontsize=heading, weight="bold", color=INK, zorder=4)
    if body:
        ax.text(x + w / 2, y + h * 0.35, body, ha="center", va="center",
                fontsize=size, linespacing=1.2, color=MUTED, zorder=4)


def panel(ax, x, y, w, h, title, kind, *, header=0.38):
    fill, edge = PALETTE[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor="#fafcfd", edgecolor="#c6d0da", linewidth=0.85, zorder=0))
    ax.add_patch(FancyBboxPatch((x + 0.12, y + h - header - 0.12), w - 0.24, header,
                                boxstyle="round,pad=0,rounding_size=0.065",
                                facecolor=fill, edgecolor="none", zorder=0))
    ax.text(x + 0.25, y + h - header / 2 - 0.12, title, va="center", fontsize=11.5,
            weight="bold", color=edge)


def route(ax, points, kind="neutral", *, arrow=True, dashed=False, z=2):
    """Draw a routed connection with an arrow only at its destination."""
    path = PlotPath(points, [PlotPath.MOVETO] + [PlotPath.LINETO] * (len(points) - 1))
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>" if arrow else "-",
                                mutation_scale=11, linewidth=1.14, color=PALETTE[kind][1],
                                linestyle="--" if dashed else "-", zorder=z))


def bridge(ax, x, y, kind):
    """Mark a line crossing where the two paths have no shared input."""
    arc = PlotPath([(x - 0.16, y), (x - 0.12, y + 0.18), (x + 0.12, y + 0.18), (x + 0.16, y)],
                   [PlotPath.MOVETO, PlotPath.CURVE4, PlotPath.CURVE4, PlotPath.CURVE4])
    ax.plot([x - 0.16, x + 0.16], [y, y], color="#fafcfd", lw=3.0, zorder=2.1)
    ax.add_patch(FancyArrowPatch(path=arc, arrowstyle="-", linewidth=3.1, color="#fafcfd", zorder=2.2))
    ax.add_patch(FancyArrowPatch(path=arc, arrowstyle="-", linewidth=1.14, color=PALETTE[kind][1], zorder=2.3))


def inputs(ax):
    panel(ax, 0.43, 3.20, 5.58, 9.23, "Input alignment and features", "data")
    x, w = 1.12, 4.55
    card(ax, x, 10.98, w, 0.76, "Pre-dispatch forecasts", "Match by target half-hour t (Singapore time)", "data")
    panel(ax, x, 9.37, w, 1.42, "Ten market channels per half-hour", "data", header=0.23)
    channel_positions = (3.08, 4.02, 4.96)
    for position, label in zip(channel_positions, ("3h ahead", "2h ahead", "1h ahead")):
        ax.text(position, 10.36, label, ha="center", va="center", fontsize=8.0, weight="bold", color=INK)
    for row, name in enumerate(("Load forecast", "Solar forecast", "Known outage")):
        y = 10.17 - 0.19 * row
        ax.text(1.38, y, name, va="center", fontsize=8.3, color=INK)
        for i, position in enumerate(channel_positions):
            ax.text(position, y, rf"$x_{{{3 * row + i + 1}}}$", ha="center", va="center",
                    fontsize=9.6, color=MUTED)
    ax.text(1.38, 9.54, r"$x_{10}$ = 1h net demand = $x_3-x_6$", va="center", fontsize=8.7, color=INK)
    card(ax, x, 8.36, w, 0.84, "Previous half-hours", r"$X_{\mathrm{hist}}\in\mathbb{R}^{B\times48\times10}$  ·  24 h, ends at t − 30 min", "data")
    card(ax, x, 7.38, w, 0.78, "Target half-hour", r"$x_t\in\mathbb{R}^{B\times10}$  ·  available by t − 1 h", "data")
    card(ax, x, 5.89, w, 1.03, "Two IDs from the target time",
         "Slot = 2 × hour + minute // 30 (0–47)\nWeekday: Monday = 0, …, Sunday = 6", "calendar")
    card(ax, x, 3.94, w, 1.35, "Energy-only 0.5h update",
         "Levels: 0.5h load, solar, known outage\nRevisions: subtract the matching 1h values", "update")
    route(ax, [(3.40, 10.98), (3.40, 10.79)], "data")
    route(ax, [(3.40, 9.37), (3.40, 9.20)], "data")
    route(ax, [(x, 10.08), (0.94, 10.08), (0.94, 7.77), (x, 7.77)], "data")
    route(ax, [(x, 11.42), (0.74, 11.42), (0.74, 6.41), (x, 6.41)], "calendar")
    route(ax, [(x, 11.21), (0.56, 11.21), (0.56, 4.58), (x, 4.58)], "update")
    ax.text(3.39, 3.57, "Continuous inputs use training-fold median / IQR scaling.",
            ha="center", va="center", fontsize=8.6, color=MUTED)
    route(ax, [(5.67, 8.78), (6.16, 8.78), (6.16, 10.72), (6.75, 10.72)], "data")
    route(ax, [(5.67, 7.77), (14.04, 7.77)], "data")
    route(ax, [(5.67, 6.41), (6.60, 6.41), (6.60, 6.05), (6.78, 6.05)], "calendar")
    route(ax, [(5.67, 4.58), (6.13, 4.58), (6.13, 2.97), (16.91, 2.97), (16.91, 6.76)], "update")
    ax.text(10.86, 2.99, r"0.5h branch · $u_t\in\mathbb{R}^{B\times6}$", ha="center", va="bottom",
            fontsize=8.9, color=PALETTE["update"][1], backgroundcolor="white", zorder=3)


def encoder(ax):
    panel(ax, 6.48, 8.07, 6.84, 4.36, "Shared causal temporal encoder", "temporal")
    card(ax, 6.75, 10.20, 1.12, 1.04, "Transpose", r"$B\times10\times48$", "temporal", heading=9.4)
    for x, label, dilation, channels in [(8.06, "TCN 1", 1, "10→32"), (8.96, "TCN 2", 2, "32→32"),
                                          (9.86, "TCN 3", 4, "32→32"), (10.76, "TCN 4", 8, "32→32")]:
        card(ax, x, 10.20, 0.75, 1.04, label, f"d = {dilation}\n{channels}", "temporal", size=8.2, heading=9.2)
    card(ax, 11.73, 10.20, 1.20, 1.04, "Last step", r"$h\in\mathbb{R}^{B\times32}$", "temporal", heading=9.5)
    for start, end in [(7.87, 8.06), (8.81, 8.96), (9.71, 9.86), (10.61, 10.76), (11.51, 11.73)]:
        route(ax, [(start, 10.72), (end, 10.72)], "temporal")
    ax.text(9.87, 10.02, r"TCN sequence $B\times32\times48$  ·  kernel 3  ·  stride 1  ·  left pad $2d$",
            ha="center", va="center", fontsize=8.7, color=MUTED)

    panel(ax, 6.73, 8.37, 5.25, 1.48, "Inside a residual block", "temporal", header=0.27)
    card(ax, 7.10, 8.89, 1.37, 0.47, "Causal Conv1D", "ReLU · Dropout 0.1", "temporal", heading=8.2, size=6.8)
    card(ax, 8.63, 8.89, 1.37, 0.47, "Causal Conv1D", "ReLU · Dropout 0.1", "temporal", heading=8.2, size=6.8)
    card(ax, 10.21, 8.89, 0.52, 0.47, "+", kind="temporal", heading=12)
    card(ax, 10.94, 8.89, 0.82, 0.47, "ReLU", kind="temporal", heading=8.6)
    for start, end in [(6.87, 7.10), (8.47, 8.63), (10.0, 10.21), (10.73, 10.94)]:
        route(ax, [(start, 9.12), (end, 9.12)], "temporal")
    route(ax, [(6.94, 9.12), (6.94, 8.55), (10.47, 8.55), (10.47, 8.89)], "temporal")
    ax.text(8.63, 8.71, "1×1 projection in TCN 1 · identity in TCN 2–4",
            ha="center", va="center", fontsize=7.5, color=MUTED)
    route(ax, [(12.33, 10.20), (12.33, 7.06)], "temporal")


def conditioning(ax):
    panel(ax, 6.48, 3.20, 6.84, 4.37, "Calendar enters once, through AdaLN", "calendar")
    card(ax, 6.78, 5.57, 2.14, 0.96, "Calendar embeddings",
         "48 slots → 4 dimensions\n7 weekdays → 2 dimensions\n" + r"Concatenate to $B\times6$",
         "calendar", heading=9.6, size=8.1)
    card(ax, 9.25, 5.57, 2.06, 0.96, "Generate scale + shift",
         r"Linear $6\to64$; split $\gamma,\beta$" + "\n" + r"Each is $B\times32$",
         "calendar", heading=9.9, size=8.4)
    card(ax, 11.71, 6.60, 1.30, 0.46, "LayerNorm", "32 channels", "temporal", heading=8.7, size=7.2)
    card(ax, 11.71, 5.57, 1.30, 0.79, "Adaptive affine", r"$h_{\mathrm{cal}}:\ B\times32$", "calendar",
         heading=8.8, size=8.1)
    route(ax, [(12.33, 6.60), (12.33, 6.36)], "temporal")
    route(ax, [(8.92, 6.05), (9.25, 6.05)], "calendar")
    route(ax, [(11.31, 6.05), (11.71, 6.05)], "calendar")
    route(ax, [(13.01, 5.98), (13.49, 5.98), (13.49, 7.03), (14.04, 7.03)], "calendar")
    card(ax, 7.02, 4.36, 5.75, 0.95, "AdaLN: normalize h, then apply time-dependent parameters",
         r"$h_{\mathrm{cal}}=(1+\gamma)\odot\mathrm{LayerNorm}(h)+\beta$", "calendar", heading=10.2, size=11.1)
    ax.text(9.91, 3.79, "The 6 calendar values affect the heads through the 32 modulated channels.",
            ha="center", va="center", fontsize=8.5, color=MUTED)
    bridge(ax, 12.33, 7.77, "data")


def heads(ax):
    panel(ax, 13.77, 3.20, 6.66, 9.23, "Five prediction heads across two tasks", "heads")
    card(ax, 14.04, 6.70, 1.52, 1.37, "Concatenate", r"$[h_{\mathrm{cal}},\,x_t]$" + "\n" + r"$B\times42$", "heads", heading=9.3)
    route(ax, [(15.56, 7.39), (15.94, 7.39)], "heads", arrow=False)
    route(ax, [(15.94, 5.82), (15.94, 10.68)], "heads", arrow=False)
    entries = [(10.68, "Primary price"), (9.53, "Contingency price"), (8.38, "Regulation price"),
               (7.22, "Energy price"), (5.82, "Capacity margin")]
    for y, label in entries:
        width = 48 if label == "Energy price" else 42
        kind = "decision" if label == "Capacity margin" else "heads"
        card(ax, 17.76, y - 0.39, 2.34, 0.78, label, f"{width} → 16 → 1  ·  scaled output", kind,
             heading=10.0, size=8.4)
        if width == 42:
            route(ax, [(15.94, y), (17.76, y)], kind)
    card(ax, 16.27, 6.76, 1.28, 0.92, "Concatenate", r"$[B,42]+[B,6]$" + "\n" + r"$B\times48$",
         "update", heading=8.8, size=7.7)
    bridge(ax, 16.91, 5.82, "decision")
    route(ax, [(15.94, 7.22), (16.27, 7.22)], "heads")
    route(ax, [(17.55, 7.22), (17.76, 7.22)], "update")
    ax.text(18.93, 11.45, "Price task · four market scalars", ha="center", va="center",
            fontsize=9.4, weight="bold", color=PALETTE["heads"][1])
    ax.text(18.93, 5.08, "System task · one margin scalar", ha="center", va="center",
            fontsize=9.0, weight="bold", color=PALETTE["decision"][1])
    ax.text(18.53, 4.03, "Each head uses Linear → ReLU → Linear", ha="center", va="center",
            fontsize=9.0, color=MUTED)


def decision(ax):
    panel(ax, 20.86, 3.20, 5.70, 9.23, "Inverse scaling, scarcity rule and export", "decision")
    for y in (7.22, 8.38, 9.53, 10.68):
        route(ax, [(20.10, y), (20.63, y)], "heads", arrow=False)
    route(ax, [(20.63, 7.22), (20.63, 10.68), (21.12, 10.68)], "heads")
    card(ax, 21.12, 10.01, 2.21, 1.34, "Inverse price scaling",
         r"$\hat p_k=c_k+s_k\sinh(\hat z_k)$" + "\n" + r"Base price vector $B\times4$",
         "heads", heading=9.2, size=8.6)
    card(ax, 21.12, 6.12, 2.21, 1.12, "Output 2 · Capacity margin",
         r"$\hat m=c_m+s_m\hat z_m$" + "\n" + r"$B\times1$ in MW",
         "decision", heading=8.6, size=8.8)
    route(ax, [(20.10, 5.82), (20.93, 5.82), (20.93, 6.68), (21.12, 6.68)], "decision")

    card(ax, 21.12, 4.25, 2.21, 1.23, "Scarcity price vector",
         "Per-market training medians\nfor periods with true margin < 0", "neutral", heading=9.4, size=8.4)
    card(ax, 23.74, 8.31, 2.49, 2.54, "Four-price selector",
         r"$\hat m \geq 0$: use base prices" + "\n" + r"$\hat m < 0$: use scarcity medians" + "\n\n"
         "The threshold is in MW", "decision", size=9.1)
    route(ax, [(23.33, 10.68), (23.74, 10.53)], "heads")
    route(ax, [(23.33, 6.68), (23.46, 6.68), (23.46, 9.45), (23.74, 9.45)], "decision")
    route(ax, [(23.33, 4.86), (23.60, 4.86), (23.60, 8.80), (23.74, 8.80)],
          "neutral", dashed=True)
    card(ax, 23.74, 5.85, 2.49, 1.38, "Output 1 · Four prices",
         "Energy, Primary, Contingency,\nRegulation", "decision", heading=10.1, size=8.7)
    route(ax, [(24.98, 8.31), (24.98, 7.23)], "decision")
    card(ax, 23.74, 3.81, 2.49, 1.19, "November prediction CSV",
         "1,440 rows · timestamp + 4 prices\nMargin and flag in diagnostics", "neutral", heading=9.2, size=8.0)
    route(ax, [(24.98, 5.85), (24.98, 5.00)], "decision")


def training(ax):
    panel(ax, 0.43, 0.39, 26.13, 2.21, "Training, retrospective evaluation and deployment", "neutral")
    card(ax, 0.76, 0.71, 7.57, 1.08, "Training supervision",
         "Four clearing prices + observed capacity margin\nTraining data determine scaling and scarcity medians.",
         "neutral", heading=10.1, size=8.9)
    card(ax, 8.76, 0.71, 8.45, 1.08, "Joint optimization",
         "Huber on four asinh-scaled prices + Huber on scaled margin\nAdamW · train Jul–mid Sep · select checkpoint on late Sep",
         "neutral", heading=10.1, size=8.9)
    card(ax, 17.64, 0.71, 8.57, 1.08, "October backtest → November forecast",
         "Score 1,488 October periods in original units.\nRefit on eligible July–October labels before November inference.",
         "neutral", heading=10.1, size=8.9)
    route(ax, [(8.33, 1.25), (8.76, 1.25)], "neutral")
    route(ax, [(17.21, 1.25), (17.64, 1.25)], "neutral")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "svg.fonttype": "path"})
    fig, ax = plt.subplots(figsize=(24, 12.35))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 27), ylim=(0, 13.9))
    ax.axis("off")
    ax.text(0.47, 13.46, "Calendar-conditioned shared TCN for four-market price forecasting",
            fontsize=22, weight="bold", va="center", color=INK)
    ax.text(0.48, 12.98, "AdaLN-only architecture  ·  One shared encoder  ·  Five jointly trained heads  ·  30-minute resolution",
            fontsize=11.4, va="center", color=MUTED)
    inputs(ax)
    encoder(ax)
    conditioning(ax)
    heads(ax)
    decision(ax)
    training(ax)
    OUT.mkdir(exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"adaln_shared_tcn_pipeline.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
