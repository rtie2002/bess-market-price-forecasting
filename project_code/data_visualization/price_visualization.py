"""Open a desktop viewer for synthetic BESS market prices and system conditions.

Run this file normally. The viewer opens in its own window; no web server is used.
"""

from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    try:
        import pandas  # noqa: F401
        import matplotlib  # noqa: F401
        import tkinter  # noqa: F401
    except ImportError:
        # VS Code may select WindowsApps Python even while the terminal says (nilm).
        nilm_python = Path.home() / "anaconda3" / "envs" / "nilm" / "python.exe"
        if nilm_python.is_file() and Path(sys.executable) != nilm_python:
            raise SystemExit(subprocess.call([str(nilm_python), str(Path(__file__).resolve())]))
        raise

import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib as mpl
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure


DATA_PATH = (
    Path(__file__).resolve().parents[2]
    / "(Part 1) Phase_1_Competition_Training_Datasets"
    / "training_market_clearing_prices.csv"
)
FORECAST_PATH = DATA_PATH.with_name("training_pre_dispatch_forecasts.csv")
FEATURES = {
    "Energy price": ("energy_price_sgd_mwh", "#2563eb", "S$/MWh"),
    "Primary price": ("primary_price_sgd_mwh_equiv", "#059669", "S$/MWh equiv."),
    "Contingency price": ("contingency_price_sgd_mwh_equiv", "#d97706", "S$/MWh equiv."),
    "Regulation price": ("regulation_price_sgd_mwh_equiv", "#9333ea", "S$/MWh equiv."),
    "Actual load": ("load_mw", "#dc2626", "MW"),
    "Actual solar": ("solar_mw", "#eab308", "MW"),
    "Actual net demand": ("net_demand_mw", "#b91c1c", "MW"),
    "Contingency requirement": ("contingency_requirement_mw", "#fbbf24", "MW"),
    "Capacity margin": ("raw_capacity_margin_mw", "#64748b", "MW"),
    "Unmet primary": ("unmet_primary_mw", "#065f46", "MW"),
    "Unmet contingency": ("unmet_contingency_mw", "#92400e", "MW"),
    "Unmet regulation": ("unmet_regulation_mw", "#6b21a8", "MW"),
}
VIEWS = ["Price over time", "Scatter / correlation", "Distribution", "Daily pattern",
         "Weekly pattern", "Heatmap"]
RESOLUTIONS = ["Half-hourly", "Hourly mean", "Daily mean", "Daily maximum"]
PRICE_TARGETS = list(FEATURES)[:4]
PREDICTOR_ROWS = {
    "forecast_load_mw": "forecast_load_mw",
    "forecast_solar_mw": "forecast_solar_mw",
    "known_outage_mw_at_issue": "known_outage_mw_at_issue",
    "forecast_net_demand_mw [derived]": "forecast_net_demand_mw",
}
CALENDAR_ROWS = {
    "hour_of_day [0–23]": "hour_of_day",
    "day_of_week [Mon=0, Sun=6]": "day_of_week",
    "is_weekend [0/1]": "is_weekend",
}
FORECAST_FEATURES = {
    "forecast_load_mw [X]": ("forecast_load_mw", "#ef4444", "MW"),
    "forecast_solar_mw [X]": ("forecast_solar_mw", "#ca8a04", "MW"),
    "known_outage_mw_at_issue [X]": ("known_outage_mw_at_issue", "#475569", "MW"),
    "forecast_net_demand_mw [derived X]": ("forecast_net_demand_mw", "#f97316", "MW"),
}
CALENDAR_FEATURES = {
    "Hour of day (0–23) [X]": ("hour_of_day", "#0284c7", "hour"),
    "Day of week (Mon=0) [X]": ("day_of_week", "#7c3aed", "weekday"),
    "Weekend (0/1) [X]": ("is_weekend", "#be185d", "indicator"),
}
GRAPH_FEATURES = {**FEATURES, **FORECAST_FEATURES, **CALENDAR_FEATURES}
CALENDAR_TARGETS = {
    "Forecast load (X)": FORECAST_FEATURES["forecast_load_mw [X]"],
    **{name: FEATURES[name] for name in PRICE_TARGETS},
}
FORECAST_DIAGNOSTIC_ROWS = {
    "synthetic_actual_load_mw [post]": "synthetic_actual_load_mw",
    "synthetic_actual_solar_mw [post]": "synthetic_actual_solar_mw",
}
POST_ROWS = {f"{name} [post]": details[0] for name, details in list(FEATURES.items())[4:]}
CORRELATION_METRICS = ["Spearman rank (recommended)", "Pearson linear", "Pearson changes"]


def load_prices() -> pd.DataFrame:
    frame = pd.read_csv(DATA_PATH, usecols=["period_sgt", *(item[0] for item in FEATURES.values())])
    # Drop timezone only after converting to Singapore time, so labels stay local.
    frame["period_sgt"] = (
        pd.to_datetime(frame["period_sgt"], utc=True)
        .dt.tz_convert("Asia/Singapore")
        .dt.tz_localize(None)
    )
    return frame.sort_values("period_sgt").set_index("period_sgt")


def load_forecasts() -> pd.DataFrame:
    frame = pd.read_csv(
        FORECAST_PATH,
        usecols=["period_sgt", "lead_hours", "forecast_load_mw", "forecast_solar_mw",
                 "known_outage_mw_at_issue",
                 *FORECAST_DIAGNOSTIC_ROWS.values()],
    )
    frame["period_sgt"] = (
        pd.to_datetime(frame["period_sgt"], utc=True)
        .dt.tz_convert("Asia/Singapore")
        .dt.tz_localize(None)
    )
    frame["forecast_net_demand_mw"] = frame.forecast_load_mw - frame.forecast_solar_mw
    return frame


def association_summary(first: pd.Series, second: pd.Series) -> str:
    """Describe aligned observations; avoid p-values on autocorrelated market data."""
    if first.name in CALENDAR_ROWS.values() or second.name in CALENDAR_ROWS.values():
        return "Calendar category: see Calendar effects (η² and group profiles)"
    paired = pd.concat([first, second], axis=1).dropna()
    if len(paired) < 3 or paired.iloc[:, 0].nunique() < 2 or paired.iloc[:, 1].nunique() < 2:
        return "Correlation unavailable: too few points or a constant field"
    pearson = paired.iloc[:, 0].corr(paired.iloc[:, 1])
    spearman = paired.iloc[:, 0].corr(paired.iloc[:, 1], method="spearman")
    changes = paired.diff().dropna()
    change_r = changes.iloc[:, 0].corr(changes.iloc[:, 1]) if (
        len(changes) >= 3 and changes.iloc[:, 0].nunique() > 1
        and changes.iloc[:, 1].nunique() > 1
    ) else float("nan")
    change_label = f"{change_r:+.2f}" if pd.notna(change_r) else "n/a"
    return (f"Pearson r {pearson:+.2f}   |   Spearman ρ {spearman:+.2f}\n"
            f"Change r {change_label}   |   n = {len(paired):,}")


def eta_squared(groups: pd.Series, values: pd.Series) -> float:
    """Share of observed variance described by group means (one-way eta squared)."""
    paired = pd.concat([groups.rename("group"), values.rename("value")], axis=1).dropna()
    if len(paired) < 10 or paired.group.nunique() < 2 or paired.value.nunique() < 2:
        return float("nan")
    overall_mean = paired.value.mean()
    total_ss = ((paired.value - overall_mean) ** 2).sum()
    between_ss = ((paired.groupby("group").value.transform("mean") - overall_mean) ** 2).sum()
    return float(between_ss / total_ss) if total_ss > 0 else float("nan")


class PeriodNavigationToolbar(NavigationToolbar2Tk):
    """Use the toolbar arrows to browse data periods, not zoom history."""

    toolitems = tuple(
        (name, "Previous period" if name == "Back" else "Next period" if name == "Forward" else tooltip,
         image, callback)
        for name, tooltip, image, callback in NavigationToolbar2Tk.toolitems
    )

    def __init__(self, canvas, window, viewer):
        self.viewer = viewer
        super().__init__(canvas, window, pack_toolbar=False)

    def back(self):
        self.viewer.move_period(-1)

    def forward(self):
        self.viewer.move_period(1)


class PriceViewer:
    def __init__(self, root: tk.Tk, data: pd.DataFrame, forecasts: pd.DataFrame) -> None:
        self.root = root
        self.data = data
        self.forecasts = forecasts
        root.title("BESS competition | Price and system conditions")
        root.geometry("1450x850")
        root.minsize(950, 600)

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True)
        self.explorer_tab = ttk.Frame(self.notebook)
        self.correlation_tab = ttk.Frame(self.notebook)
        self.calendar_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.explorer_tab, text="Explore graphs")
        self.notebook.add(self.correlation_tab, text="Training X vs 4 prices")
        self.notebook.add(self.calendar_tab, text="Calendar effects")

        controls = ttk.Frame(self.explorer_tab, padding=10)
        controls.pack(fill="x")
        self.scope = tk.StringVar(value="Overall")
        self.period = tk.StringVar()
        self.view = tk.StringVar(value=VIEWS[0])
        self.resolution = tk.StringVar(value="Daily mean")
        self.forecast_lead = tk.StringVar(value="2.0")
        self.align_trends = tk.BooleanVar(value=False)
        self.period_labels = []
        self.editor_window = None
        self.graphs = [
            ["Energy price", "forecast_load_mw [X]"],
            ["Primary price"],
            ["Contingency price"],
            ["Regulation price"],
        ]
        self.graph_choice = tk.StringVar(value="Graph 1")

        self.scope_box = self._box(controls, "Browse by", self.scope,
                                   ["Overall", "Month", "Week", "Day", "Hour"], 12)
        self.period_box = self._box(controls, "Choose", self.period, [], 25)
        ttk.Button(controls, text="◀ Previous", command=lambda: self.move_period(-1)).pack(side="left", padx=(8, 2))
        ttk.Button(controls, text="Next ▶", command=lambda: self.move_period(1)).pack(side="left", padx=(2, 8))
        self.graph_box = self._box(controls, "Edit", self.graph_choice,
                                   [f"Graph {i + 1}" for i in range(len(self.graphs))], 10)
        ttk.Button(controls, text="+ Graph", command=self.add_graph).pack(side="left", padx=2)
        ttk.Button(controls, text="− Graph", command=self.remove_graph).pack(side="left", padx=2)
        ttk.Button(controls, text="Choose data…",
                   command=lambda: self.open_graph_editor(self.graph_index() + 1)).pack(side="left", padx=(4, 8))
        self.view_box = self._box(controls, "Chart", self.view, VIEWS, 18)
        self.resolution_box = self._box(controls, "Resolution", self.resolution, RESOLUTIONS, 17)
        self.align_checkbox = ttk.Checkbutton(
            controls, text="Align trends (z-score)", variable=self.align_trends,
            command=self.draw,
        )
        self.align_checkbox.pack(side="left", padx=8)

        forecast_controls = ttk.Frame(self.explorer_tab, padding=(10, 0, 10, 4))
        forecast_controls.pack(fill="x")
        forecast_box = self._box(forecast_controls, "Training forecast lead (h)",
                                 self.forecast_lead, ["0.5", "1.0", "2.0", "3.0"], 6)
        ttk.Label(forecast_controls,
                  text="Forecast fields are issued before the period; actual fields are post-clearing.",
                  foreground="#475569").pack(side="left", padx=12)
        forecast_box.bind("<<ComboboxSelected>>", self.draw)

        self.scope_box.bind("<<ComboboxSelected>>", self.update_periods)
        self.graph_box.bind("<<ComboboxSelected>>", self.show_graph_selection)
        self.view_box.bind("<<ComboboxSelected>>", self.change_view)
        for box in (self.period_box, self.resolution_box):
            box.bind("<<ComboboxSelected>>", self.draw)

        self.info = tk.StringVar()
        ttk.Label(self.explorer_tab, textvariable=self.info, padding=(12, 3)).pack(fill="x")
        self.figure = Figure(figsize=(12, 7), dpi=100, constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.explorer_tab)
        self.canvas.mpl_connect("button_press_event", self.select_graph_from_click)
        self.canvas.mpl_connect("pick_event", self.select_legend)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10)
        self.toolbar = PeriodNavigationToolbar(self.canvas, self.explorer_tab, self)
        self.toolbar.update()
        self.toolbar.pack(fill="x", padx=10, pady=(0, 8))
        self.setup_correlation_tab()
        self.setup_calendar_tab()
        self.notebook.bind("<<NotebookTabChanged>>", self.on_tab_changed)
        self.show_graph_selection()
        self.update_periods()
        self.notebook.select(self.calendar_tab)
        self.draw_calendar_effects()

    @staticmethod
    def _box(parent, label, variable, values, width):
        ttk.Label(parent, text=label).pack(side="left", padx=(8, 4))
        box = ttk.Combobox(parent, textvariable=variable, values=values, width=width, state="readonly")
        box.pack(side="left")
        return box

    def setup_correlation_tab(self) -> None:
        ttk.Label(
            self.correlation_tab,
            text=("Rows (X): training_pre_dispatch_forecasts.csv plus known calendar fields  |  "
                  "Columns (Y): training_market_clearing_prices.csv  |  "
                  "One forecast is matched to each half-hour price at the selected lead time."),
            padding=(14, 10), wraplength=1400,
        ).pack(fill="x")
        controls = ttk.Frame(self.correlation_tab, padding=10)
        controls.pack(fill="x")
        self.correlation_metric = tk.StringVar(value=CORRELATION_METRICS[0])
        self.correlation_range = tk.StringVar(value="All training data")
        self.show_post_rows = tk.BooleanVar(value=False)
        metric_box = self._box(controls, "Metric", self.correlation_metric,
                               CORRELATION_METRICS, 29)
        lead_box = self._box(controls, "Forecast lead (h)", self.forecast_lead,
                             ["0.5", "1.0", "2.0", "3.0"], 6)
        range_box = self._box(controls, "Rows", self.correlation_range,
                              ["All training data", "Period selected in Explore"], 25)
        for box in (metric_box, lead_box, range_box):
            box.bind("<<ComboboxSelected>>", self.draw_correlation_table)
        ttk.Checkbutton(
            controls, text="Also show market-clearing outcome fields", variable=self.show_post_rows,
            command=self.draw_correlation_table,
        ).pack(side="left", padx=12)

        self.correlation_note = tk.StringVar()
        ttk.Label(self.correlation_tab, textvariable=self.correlation_note,
                  padding=(14, 5), foreground="#9f1239").pack(fill="x")
        self.correlation_figure = Figure(figsize=(12, 7), dpi=100, constrained_layout=True)
        self.correlation_canvas = FigureCanvasTkAgg(
            self.correlation_figure, master=self.correlation_tab
        )
        self.correlation_canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=8)

    def setup_calendar_tab(self) -> None:
        ttk.Label(
            self.calendar_tab,
            text=("Calendar fields are categories, not continuous measurements. "
                  "The table shows how much variation differs between hours, weekdays or weekend status; "
                  "the charts show the direction and shape of those differences."),
            padding=(14, 10), wraplength=1400,
        ).pack(fill="x")
        controls = ttk.Frame(self.calendar_tab, padding=(10, 0, 10, 6))
        controls.pack(fill="x")
        self.calendar_target = tk.StringVar(value="Forecast load (X)")
        self.calendar_range = tk.StringVar(value="All training data")
        target_box = self._box(controls, "Profile", self.calendar_target,
                               list(CALENDAR_TARGETS), 23)
        lead_box = self._box(controls, "Forecast lead (h)", self.forecast_lead,
                             ["0.5", "1.0", "2.0", "3.0"], 6)
        range_box = self._box(controls, "Rows", self.calendar_range,
                              ["All training data", "Period selected in Explore"], 25)
        for box in (target_box, lead_box, range_box):
            box.bind("<<ComboboxSelected>>", self.draw_calendar_effects)
        self.calendar_note = tk.StringVar()
        ttk.Label(self.calendar_tab, textvariable=self.calendar_note,
                  padding=(14, 5), foreground="#334155", wraplength=1400).pack(fill="x")
        self.calendar_figure = Figure(figsize=(12, 7), dpi=100, constrained_layout=True)
        self.calendar_canvas = FigureCanvasTkAgg(self.calendar_figure, master=self.calendar_tab)
        self.calendar_canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=8)

    def on_tab_changed(self, _event=None) -> None:
        if self.notebook.select() == str(self.correlation_tab):
            self.draw_correlation_table()
        elif self.notebook.select() == str(self.calendar_tab):
            self.draw_calendar_effects()
        else:
            self.draw()

    def training_frame(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Align one issued forecast per trading period with the price outcomes."""
        lead = float(self.forecast_lead.get())
        forecasts = self.forecasts.loc[self.forecasts.lead_hours.eq(lead)]
        columns = [*PREDICTOR_ROWS.values(), *FORECAST_DIAGNOSTIC_ROWS.values()]
        forecasts = forecasts.set_index("period_sgt")[columns]
        joined = prices.join(forecasts, how="left")
        joined["hour_of_day"] = joined.index.hour
        joined["day_of_week"] = joined.index.dayofweek
        joined["is_weekend"] = (joined.index.dayofweek >= 5).astype(int)
        return joined

    def draw_correlation_table(self, _event=None) -> None:
        prices = (self.data if self.correlation_range.get() == "All training data"
                  else self.selected_data())
        lead = float(self.forecast_lead.get())
        joined = self.training_frame(prices)
        rows = {**PREDICTOR_ROWS, **FORECAST_DIAGNOSTIC_ROWS}
        if self.show_post_rows.get():
            rows.update(POST_ROWS)

        metric = self.correlation_metric.get()
        values = np.full((len(rows), len(PRICE_TARGETS)), np.nan)
        for i, feature_column in enumerate(rows.values()):
            for j, target in enumerate(PRICE_TARGETS):
                target_column = FEATURES[target][0]
                paired = joined[[feature_column, target_column]].dropna()
                if metric == "Pearson changes":
                    paired = paired.diff().dropna()
                if (len(paired) >= 10 and paired.iloc[:, 0].nunique() > 1
                        and paired.iloc[:, 1].nunique() > 1):
                    method = "spearman" if metric.startswith("Spearman") else "pearson"
                    values[i, j] = paired.iloc[:, 0].corr(paired.iloc[:, 1], method=method)

        self.correlation_figure.clear()
        ax = self.correlation_figure.subplots()
        cmap = mpl.colormaps["RdBu_r"].copy()
        cmap.set_bad("#e5e7eb")
        image = ax.imshow(np.ma.masked_invalid(values), vmin=-1, vmax=1,
                          cmap=cmap, aspect="auto")
        ax.set_xticks(range(4), ["Energy", "Primary", "Contingency", "Regulation"])
        ax.set_yticks(range(len(rows)), list(rows))
        ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)
        safe_rows = len(PREDICTOR_ROWS)
        for label in ax.get_yticklabels()[safe_rows:]:
            label.set_color("#b91c1c")
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for i in range(len(rows)):
            for j in range(4):
                value = values[i, j]
                ax.text(j, i, f"{value:+.2f}" if np.isfinite(value) else "n/a",
                        ha="center", va="center", fontsize=10,
                        color="white" if np.isfinite(value) and abs(value) >= 0.65 else "#111827")
        ax.axhline(safe_rows - 0.5, color="#111827", linewidth=1.5)
        if self.show_post_rows.get():
            ax.axhline(safe_rows + len(FORECAST_DIAGNOSTIC_ROWS) - 0.5,
                       color="#111827", linewidth=1.5)
        self.correlation_figure.colorbar(image, ax=ax, shrink=0.85,
                                         label="Correlation: −1 opposite · 0 weak · +1 together")
        self.correlation_figure.suptitle(
            f"Training forecast fields vs 4 prices | {metric} | {len(joined):,} periods | "
            f"forecast lead {lead:g} h",
            fontsize=13,
        )
        self.correlation_note.set(
            "Blue = negative; red = positive; grey = undefined. "
            "[derived] = forecast load minus forecast solar. "
            "Hour, weekday and weekend are assessed in Calendar effects using grouped comparisons. "
            "Red-labelled [post] rows are realized values, unavailable for future prediction."
        )
        self.correlation_canvas.draw_idle()

    def draw_calendar_effects(self, _event=None) -> None:
        prices = (self.data if self.calendar_range.get() == "All training data"
                  else self.selected_data())
        frame = self.training_frame(prices)
        targets = list(CALENDAR_TARGETS)
        values = np.array([
            [eta_squared(frame[group_column], frame[CALENDAR_TARGETS[target][0]])
             for target in targets]
            for group_column in CALENDAR_ROWS.values()
        ])

        self.calendar_figure.clear()
        grid = self.calendar_figure.add_gridspec(2, 2, height_ratios=[1, 1.35])
        table_ax = self.calendar_figure.add_subplot(grid[0, :])
        hour_ax = self.calendar_figure.add_subplot(grid[1, 0])
        week_ax = self.calendar_figure.add_subplot(grid[1, 1])
        cmap = mpl.colormaps["YlGnBu"].copy()
        cmap.set_bad("#e5e7eb")
        image = table_ax.imshow(np.ma.masked_invalid(values), cmap=cmap,
                                vmin=0, vmax=1, aspect="auto")
        table_ax.set_xticks(range(len(targets)), ["Forecast load", "Energy", "Primary",
                                                "Contingency", "Regulation"])
        table_ax.set_yticks(range(3), ["Hour (24 groups)", "Mon–Sun (7 groups)",
                                       "Weekday / weekend"])
        table_ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)
        table_ax.set_xticks(np.arange(-0.5, len(targets), 1), minor=True)
        table_ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        table_ax.grid(which="minor", color="white", linewidth=2)
        table_ax.tick_params(which="minor", bottom=False, left=False)
        for row in range(3):
            for column in range(len(targets)):
                value = values[row, column]
                table_ax.text(column, row, f"{value:.1%}" if np.isfinite(value) else "n/a",
                              ha="center", va="center", fontsize=10,
                              color="white" if np.isfinite(value) and value >= 0.55 else "#111827")
        self.calendar_figure.colorbar(image, ax=table_ax, shrink=0.85,
                                      label="η²: share of observed variance (0–100%)")

        target_column, color, unit = CALENDAR_TARGETS[self.calendar_target.get()]
        for weekend, label, style in ((0, "Weekday", "-"), (1, "Weekend", "--")):
            subset = frame.loc[frame.is_weekend.eq(weekend), target_column]
            profile = subset.groupby(subset.index.hour).mean().reindex(range(24))
            if profile.notna().any():
                hour_ax.plot(range(24), profile, color=color, linestyle=style,
                             linewidth=1.8, marker=".", label=label)
        hour_ax.set_xlim(0, 23)
        hour_ax.set_xticks(range(0, 24, 3))
        hour_ax.set_xlabel("Hour of day (SGT)")
        hour_ax.set_ylabel(f"Mean {unit}")
        hour_ax.set_title("Hourly profile: weekday vs weekend")
        hour_ax.grid(alpha=0.2)
        hour_ax.legend(fontsize=8)

        weekly = frame[target_column].groupby(frame.index.dayofweek).mean().reindex(range(7))
        week_ax.axvspan(4.5, 6.5, color="#fce7f3", alpha=0.7)
        week_ax.plot(range(7), weekly, color=color, marker="o", linewidth=1.8)
        week_ax.set_xlim(-0.3, 6.3)
        week_ax.set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        week_ax.set_ylabel(f"Mean {unit}")
        week_ax.set_title("Weekly profile: shaded days are weekends")
        week_ax.grid(alpha=0.2)

        weekday_mean = frame.loc[frame.is_weekend.eq(0), target_column].mean()
        weekend_mean = frame.loc[frame.is_weekend.eq(1), target_column].mean()
        difference = weekend_mean - weekday_mean
        difference_text = (f"Weekend − weekday mean: {difference:+,.1f} {unit}. "
                           if np.isfinite(difference) else "Both day types are needed for a weekend comparison. ")
        self.calendar_note.set(
            "η² compares group means with total observed variation; larger means a stronger "
            "calendar pattern, with no positive/negative direction. " + difference_text
            + "These are descriptive in-sample effects, not causal or incremental model importance."
        )
        self.calendar_figure.suptitle(
            f"Calendar patterns | {len(frame):,} half-hour periods | "
            f"forecast lead {float(self.forecast_lead.get()):g} h",
            fontsize=13,
        )
        self.calendar_canvas.draw_idle()

    def graph_index(self) -> int:
        return int(self.graph_choice.get().split()[-1]) - 1

    def select_graph_from_click(self, event) -> None:
        graph_number = self.graph_axes.get(event.inaxes)
        if graph_number is not None and not self.toolbar.mode:
            self.open_graph_editor(graph_number)

    def select_legend(self, event) -> None:
        graph_number = self.legend_graphs.get(event.artist)
        if graph_number is not None:
            self.open_graph_editor(graph_number)

    def show_graph_selection(self, _event=None) -> None:
        if self.editor_window is not None and self.editor_window.winfo_exists():
            selected = self.graphs[self.graph_index()]
            self.first_choice.set(selected[0] if selected else "(none)")
            self.second_choice.set(selected[1] if len(selected) > 1 else "(none)")
            self.editor_window.title(f"Choose data for {self.graph_choice.get()}")

    def open_graph_editor(self, graph_number: int) -> None:
        self.graph_choice.set(f"Graph {graph_number}")
        if self.editor_window is not None and self.editor_window.winfo_exists():
            self.show_graph_selection()
            self.editor_window.lift()
            self.editor_window.focus_force()
            return

        window = tk.Toplevel(self.root)
        self.editor_window = window
        window.title(f"Choose data for Graph {graph_number}")
        window.transient(self.root)
        window.resizable(False, False)
        window.geometry("440x205")
        window.protocol("WM_DELETE_WINDOW", self.close_graph_editor)
        ttk.Label(window, text="Select one or two fields. The graph updates immediately.",
                  padding=(14, 12)).pack(anchor="w")
        selected = self.graphs[self.graph_index()]
        self.first_choice = tk.StringVar(value=selected[0] if selected else "(none)")
        self.second_choice = tk.StringVar(value=selected[1] if len(selected) > 1 else "(none)")
        choices = ["(none)", *GRAPH_FEATURES]
        for label, variable in (("First field", self.first_choice), ("Compare with", self.second_choice)):
            row = ttk.Frame(window, padding=(14, 3))
            row.pack(fill="x")
            ttk.Label(row, text=label, width=14).pack(side="left")
            box = ttk.Combobox(row, textvariable=variable, values=choices,
                               state="readonly", width=34)
            box.pack(side="left")
            box.bind("<<ComboboxSelected>>", self.apply_editor_selection)
        self.editor_note = tk.StringVar(value="Click another graph or legend to edit it.")
        ttk.Label(window, textvariable=self.editor_note, padding=(14, 8)).pack(anchor="w")
        ttk.Button(window, text="Close", command=self.close_graph_editor).pack(anchor="e", padx=14)
        window.focus_force()

    def apply_editor_selection(self, _event=None) -> None:
        selected = [name for name in (self.first_choice.get(), self.second_choice.get())
                    if name != "(none)"]
        if len(selected) != len(set(selected)):
            self.editor_note.set("Choose two different fields.")
            return
        self.graphs[self.graph_index()] = selected
        self.editor_note.set("Graph updated. Calendar fields use the Calendar effects tab.")
        self.draw()

    def close_graph_editor(self) -> None:
        if self.editor_window is not None:
            self.editor_window.destroy()
            self.editor_window = None

    def change_view(self, _event=None) -> None:
        if self.view.get() == "Scatter / correlation":
            self.resolution_box["values"] = RESOLUTIONS[:-1]
            if self.resolution.get() == "Daily maximum":
                self.resolution.set("Daily mean")
        else:
            self.resolution_box["values"] = RESOLUTIONS
        self.draw()

    def register_legend(self, legend, graph_number: int) -> None:
        for artist in [*legend.get_texts(), *legend.legend_handles]:
            artist.set_picker(True)
            self.legend_graphs[artist] = graph_number

    def add_graph(self) -> None:
        self.graphs.append([])
        self.graph_box["values"] = [f"Graph {i + 1}" for i in range(len(self.graphs))]
        self.graph_choice.set(f"Graph {len(self.graphs)}")
        self.show_graph_selection()
        self.draw()
        self.open_graph_editor(len(self.graphs))

    def remove_graph(self) -> None:
        if len(self.graphs) == 1:
            return
        self.close_graph_editor()
        self.graphs.pop(self.graph_index())
        self.graph_box["values"] = [f"Graph {i + 1}" for i in range(len(self.graphs))]
        self.graph_choice.set(f"Graph {min(self.graph_index() + 1, len(self.graphs))}")
        self.show_graph_selection()
        self.draw()

    def update_periods(self, _event=None) -> None:
        scope = self.scope.get()
        dates = self.data.index
        if scope == "Month":
            labels = sorted(set(dates.strftime("%Y-%m")))
        elif scope == "Week":
            starts = dates.normalize() - pd.to_timedelta(dates.dayofweek, unit="D")
            labels = [f"{day:%Y-%m-%d} to {day + pd.Timedelta(days=6):%Y-%m-%d}"
                      for day in sorted(set(starts))]
        elif scope == "Day":
            labels = sorted(set(dates.strftime("%Y-%m-%d")))
        elif scope == "Hour":
            labels = sorted(set(dates.strftime("%Y-%m-%d %H:00")))
        else:
            labels = ["All dates"]
        self.period_labels = labels
        self.period_box["values"] = labels
        anchor = getattr(self, "anchor", dates[0])
        if scope == "Month":
            preferred = anchor.strftime("%Y-%m")
        elif scope == "Week":
            monday = anchor.normalize() - pd.Timedelta(days=anchor.dayofweek)
            preferred = f"{monday:%Y-%m-%d} to {monday + pd.Timedelta(days=6):%Y-%m-%d}"
        elif scope == "Day":
            preferred = anchor.strftime("%Y-%m-%d")
        elif scope == "Hour":
            preferred = anchor.strftime("%Y-%m-%d %H:00")
        else:
            preferred = labels[0]
        self.period.set(preferred if preferred in labels else labels[0])
        if scope in ("Day", "Hour"):
            self.resolution.set("Half-hourly")
        elif scope == "Week":
            self.resolution.set("Hourly mean")
        elif scope == "Overall":
            self.resolution.set("Daily mean")
        else:
            self.resolution.set("Daily mean")
        self.draw()

    def move_period(self, step: int) -> None:
        """Move one calendar unit without crossing the dataset boundary."""
        position = self.period_labels.index(self.period.get())
        next_position = position + step
        if 0 <= next_position < len(self.period_labels):
            self.period.set(self.period_labels[next_position])
            self.draw()

    def selected_data(self) -> pd.DataFrame:
        scope, label = self.scope.get(), self.period.get()
        if scope == "Month":
            return self.data.loc[label]
        if scope == "Day":
            return self.data.loc[label]
        if scope == "Hour":
            start = pd.Timestamp(label)
            return self.data.loc[start:start + pd.Timedelta(minutes=30)]
        if scope == "Week":
            start = label[:10]
            end = label[-10:]
            return self.data.loc[start:end]
        return self.data

    def format_time_axis(self, ax) -> None:
        """Keep calendar boundaries visible while browsing adjacent periods."""
        scope = self.scope.get()
        label = self.period.get()
        if scope == "Week":
            monday = pd.Timestamp(label[:10])
            days = pd.date_range(monday, periods=8, freq="D")
            ax.set_xlim(days[0], days[-1])
            ax.set_xticks(days[:-1])
            ax.set_xticklabels([day.strftime("%a\n%d %b") for day in days[:-1]], fontsize=8)
            for day in days[1:-1]:
                ax.axvline(day, color="grey", alpha=0.22, linewidth=0.8)
        elif scope == "Day":
            start = pd.Timestamp(label)
            ax.set_xlim(start, start + pd.Timedelta(days=1))
            ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        elif scope == "Hour":
            start = pd.Timestamp(label)
            ax.set_xlim(start, start + pd.Timedelta(hours=1))
            ax.xaxis.set_major_locator(mdates.MinuteLocator(byminute=[0, 30]))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        elif scope == "Month":
            start = pd.Timestamp(label)
            ax.set_xlim(start, start + pd.offsets.MonthBegin(1))
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        else:
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))

    def draw(self, _event=None) -> None:
        frame = self.training_frame(self.selected_data())
        view = self.view.get()
        self.resolution_box.configure(
            state="readonly" if view in ("Price over time", "Scatter / correlation") else "disabled"
        )
        self.align_checkbox.configure(state="normal" if view == "Price over time" else "disabled")
        self.figure.clear()
        self.graph_axes = {}
        self.legend_graphs = {}
        columns = 2 if len(self.graphs) > 1 else 1
        rows = (len(self.graphs) + columns - 1) // columns
        axes = self.figure.subplots(rows, columns, squeeze=False).ravel()
        for unused in axes[len(self.graphs):]:
            self.figure.delaxes(unused)

        for number, (ax, selected) in enumerate(zip(axes, self.graphs), start=1):
            self.graph_axes[ax] = number
            if not selected:
                ax.text(0.5, 0.5, f"Graph {number}: choose data from the menu above",
                        ha="center", va="center", transform=ax.transAxes)
                ax.set_axis_off()
                continue

            first = selected[0]
            first_column, first_color, first_unit = GRAPH_FEATURES[first]
            first_series = frame[first_column]
            second = selected[1] if len(selected) == 2 else None
            if second:
                second_column, second_color, second_unit = GRAPH_FEATURES[second]
            title = f"Graph {number}: " + " + ".join(selected)

            if view in ("Price over time", "Scatter / correlation"):
                resolution = self.resolution.get()
                shown = frame
                if resolution == "Hourly mean":
                    shown = frame.resample("h").mean()
                elif resolution == "Daily mean":
                    shown = frame.resample("D").mean()
                elif resolution == "Daily maximum":
                    shown = frame.resample("D").max()

            if view == "Price over time":
                aligned = self.align_trends.get() and second is not None
                if aligned:
                    first_values = shown[first_column]
                    first_std = first_values.std()
                    first_values = ((first_values - first_values.mean()) / first_std
                                    if first_std > 0 else first_values * 0)
                else:
                    first_values = shown[first_column]
                first_line, = ax.plot(shown.index, first_values, color=first_color,
                                      linewidth=1.5, label=first)
                ax.set_ylabel("Standard deviations" if aligned else first_unit,
                              color=first_color)
                if second:
                    other_ax = ax if aligned or second_unit == first_unit else ax.twinx()
                    self.graph_axes[other_ax] = number
                    if aligned:
                        second_values = shown[second_column]
                        second_std = second_values.std()
                        second_values = ((second_values - second_values.mean()) / second_std
                                         if second_std > 0 else second_values * 0)
                    else:
                        second_values = shown[second_column]
                    second_line, = other_ax.plot(shown.index, second_values,
                                                  color=second_color, linewidth=1.4,
                                                  label=second)
                    if other_ax is not ax:
                        other_ax.set_ylabel(second_unit, color=second_color)
                    lines = [first_line, second_line]
                    legend = ax.legend(lines, [line.get_label() for line in lines],
                                       loc="upper right", fontsize=8)
                    ax.text(0.02, 0.98,
                            association_summary(shown[first_column], shown[second_column]),
                            transform=ax.transAxes, va="top", fontsize=8,
                            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
                else:
                    legend = ax.legend(loc="upper right", fontsize=8)
                self.register_legend(legend, number)
                self.format_time_axis(ax)
                ax.grid(alpha=0.22)
            elif view == "Scatter / correlation":
                if not second:
                    ax.text(0.5, 0.5, "Select two data fields for this graph",
                            ha="center", va="center", transform=ax.transAxes)
                else:
                    paired = shown[[first_column, second_column]].dropna()
                    ax.scatter(paired[first_column], paired[second_column], s=12,
                               alpha=0.35, color=second_color, edgecolors="none")
                    ax.set_xlabel(f"{first} ({first_unit})", color=first_color)
                    ax.set_ylabel(f"{second} ({second_unit})", color=second_color)
                    if first_column == "day_of_week":
                        ax.set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
                    elif first_column == "is_weekend":
                        ax.set_xticks([0, 1], ["Weekday", "Weekend"])
                    elif first_column == "hour_of_day":
                        ax.set_xticks(range(0, 24, 4))
                    if second_column == "day_of_week":
                        ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
                    elif second_column == "is_weekend":
                        ax.set_yticks([0, 1], ["Weekday", "Weekend"])
                    elif second_column == "hour_of_day":
                        ax.set_yticks(range(0, 24, 4))
                    ax.text(0.02, 0.98,
                            association_summary(paired[first_column], paired[second_column]),
                            transform=ax.transAxes, va="top", fontsize=8,
                            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
                    ax.grid(alpha=0.2)
            elif view == "Distribution":
                if second and second_unit != first_unit:
                    ax.text(0.5, 0.5, "Different units: use Time series or Scatter,\n"
                            "or select one field for a histogram.",
                            ha="center", va="center", transform=ax.transAxes)
                else:
                    for name in selected:
                        column, color, unit = GRAPH_FEATURES[name]
                        ax.hist(frame[column], bins="auto", density=True,
                                color=color, alpha=0.55, label=name)
                    ax.set_xlabel(first_unit)
                    ax.set_ylabel("Density")
                    self.register_legend(ax.legend(fontsize=8), number)
            elif view == "Daily pattern":
                axes_for_series = [ax]
                if second:
                    axes_for_series.append(ax if second_unit == first_unit else ax.twinx())
                    self.graph_axes[axes_for_series[-1]] = number
                for name, plot_ax in zip(selected, axes_for_series):
                    column, color, unit = GRAPH_FEATURES[name]
                    grouped = pd.DataFrame({
                        "value": frame[column].to_numpy(),
                        "time": frame.index.hour + frame.index.minute / 60,
                        "day_type": np.where(frame.index.dayofweek >= 5, "Weekend", "Weekday"),
                    })
                    for day_type, linestyle in (("Weekday", "-"), ("Weekend", "--")):
                        daily = grouped[grouped.day_type == day_type].groupby("time").value.median()
                        if not daily.empty:
                            plot_ax.plot(daily.index, daily, color=color, linestyle=linestyle,
                                         label=f"{name} · {day_type}")
                    plot_ax.set_ylabel(f"Median {unit}", color=color)
                ax.set_xlim(0, 24)
                ax.set_xticks(range(0, 25, 4))
                ax.set_xlabel("Hour of day (SGT)")
                ax.grid(alpha=0.22)
                lines = [line for plot_ax in set(axes_for_series) for line in plot_ax.get_lines()]
                if lines:
                    self.register_legend(
                        ax.legend(lines, [line.get_label() for line in lines], fontsize=7),
                        number,
                    )
            elif view == "Weekly pattern":
                ax.axvspan(4.5, 6.5, color="#fce7f3", alpha=0.7, zorder=0)
                axes_for_series = [ax]
                if second:
                    axes_for_series.append(ax if second_unit == first_unit else ax.twinx())
                    self.graph_axes[axes_for_series[-1]] = number
                for name, plot_ax in zip(selected, axes_for_series):
                    column, color, unit = GRAPH_FEATURES[name]
                    weekly = frame[column].groupby(frame.index.dayofweek).median().reindex(range(7))
                    plot_ax.plot(range(7), weekly, marker="o", color=color, linewidth=1.7,
                                 label=name)
                    plot_ax.set_ylabel(f"Median {unit}", color=color)
                ax.set_xlim(-0.3, 6.3)
                ax.set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
                ax.set_xlabel("Day of week (SGT); shaded days are weekends")
                ax.grid(alpha=0.22)
                lines = [line for plot_ax in set(axes_for_series) for line in plot_ax.get_lines()]
                self.register_legend(
                    ax.legend(lines, [line.get_label() for line in lines], fontsize=8), number
                )
            else:
                if second:
                    ax.text(0.5, 0.5, "Heatmap displays one field per graph.\n"
                            "Deselect one field or use Scatter.",
                            ha="center", va="center", transform=ax.transAxes)
                else:
                    grid = pd.DataFrame({
                        "date": first_series.index.normalize(),
                        "slot": first_series.index.hour * 2 + first_series.index.minute // 30,
                        "value": first_series.to_numpy(),
                    })
                    matrix = grid.pivot(index="slot", columns="date", values="value")
                    image = ax.imshow(matrix, origin="lower", aspect="auto", cmap="YlOrRd")
                    positions = np.linspace(0, len(matrix.columns) - 1,
                                            min(5, len(matrix.columns)), dtype=int)
                    ax.set_xticks(positions, [matrix.columns[i].strftime("%d %b") for i in positions])
                    ax.set_yticks([0, 12, 24, 36, 47],
                                  ["00:00", "06:00", "12:00", "18:00", "23:30"])
                    ax.set_xlabel("Date (SGT)")
                    ax.set_ylabel("Time (SGT)")
                    self.figure.colorbar(image, ax=ax, shrink=0.78, label=first_unit)
            ax.set_title(title, fontsize=10)

        start, end = frame.index.min(), frame.index.max()
        self.anchor = start
        self.figure.suptitle(
            f"Synthetic market data  |  {self.scope.get()}: {self.period.get()}  "
            f"|  data {start:%d %b %Y}–{end:%d %b %Y} SGT",
            fontsize=13,
        )
        self.info.set(
            f"{len(frame):,} half-hour periods  |  Click a graph or legend to change its data  |  "
            "Forecast X is issued before the period; actual fields are outcomes  |  Correlation is descriptive"
        )
        self.canvas.draw_idle()


def main() -> None:
    try:
        data = load_prices()
        forecasts = load_forecasts()
    except (OSError, ValueError) as error:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Could not load training data", str(error))
        root.destroy()
        return
    root = tk.Tk()
    PriceViewer(root, data, forecasts)
    root.mainloop()


if __name__ == "__main__":
    main()
