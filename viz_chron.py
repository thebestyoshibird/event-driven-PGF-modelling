# IMPORTS

    # PYTHON LIBRARIES
import sys
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt

    # OTHER CODE FILES

from sim_sweep_v2 import *

MONTH_LEN = 30.44      # days/month (~365/12)
N_MONTHS = 36           # 36-month observation window
DEFAULT_T = 365 * 3

# VISUALIZATION FUNCTIONS

def set_style():
    sns.set_theme(style="whitegrid", font_scale=1.3)
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.titleweight"] = "bold"

METRIC_LABELS = {
    "# Ever Homeless": "Ever homeless (count)",
    "# Consecutive": "Ever consecutively chronic (count)",
    "# Episodic": "Ever episodically chronic (count)",
    "Episodic as % Chronic": "Episodic (% of all chronic)",
    # Status conversions (lost chronic status, later regained it)
    "CtoE": "Consecutive → Episodic (count)",
    "CtoC": "Consecutive → Consecutive (count)",
    "EtoC": "Episodic → Consecutive (count)",
    "EtoE": "Episodic → Episodic (count)",
    "CtoE %": "Consecutive → Episodic (% of ever consecutive)",
    "CtoC %": "Consecutive → Consecutive (% of ever consecutive)",
    "EtoC %": "Episodic → Consecutive (% of ever episodic)",
    "EtoE %": "Episodic → Episodic (% of ever episodic)",
}

def plot_heatmap_grid(summary_df, x_param, y_param, pu, metrics=None, agg="mean",
                       fixed_params_note=None, save_path=None, cmap="crest", title=None):
    set_style()
    SUPTITLE_SIZE = 36      # was 48 originally; panel letters (A-D) use the same size
    TICK_SIZE = 18          # tick labels on both axes
    AXLABEL_SIZE = 22       # "P exit" / "P homeless" axis labels
    if metrics is None:
        metrics = ["# Ever Homeless", "# Consecutive", "# Episodic", "Episodic as % Chronic"]
    ncols = 2
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(9 * ncols, 8 * nrows))
    axes = np.atleast_1d(axes).flatten()
    x_vals = sorted(summary_df[x_param].unique())
    y_vals = sorted(summary_df[y_param].unique(), reverse = True)
    cbar_axes = []
    for i, metric in enumerate(metrics):
        pivot = summary_df.pivot_table(index=y_param, columns=x_param, values=metric, aggfunc=agg)
        pivot = pivot.reindex(index=y_vals, columns=x_vals)
        n_axes_before = len(fig.axes)
        sns.heatmap(pivot, ax=axes[i], annot=True, fmt='.2f', cmap=cmap,
                    linewidths=0.5, linecolor="white",
                    annot_kws={"size": 11, "weight": "bold"}, cbar_kws={"label": metric})
        cbar_axes.append(fig.axes[n_axes_before] if len(fig.axes) > n_axes_before else None)
        panel_title = METRIC_LABELS.get(metric, metric)
        if len(panel_title) > 36 and " (" in panel_title:   # wrap long titles so neighbors don't overlap
            panel_title = panel_title.replace(" (", "\n(", 1)
        axes[i].set_title(panel_title, fontsize=26)
        axes[i].set_xlabel(x_param, fontsize=AXLABEL_SIZE, fontweight="bold")
        axes[i].set_ylabel(y_param, fontsize=AXLABEL_SIZE, fontweight="bold")
        axes[i].tick_params(axis="both", labelsize=TICK_SIZE)
        for lbl in axes[i].get_xticklabels() + axes[i].get_yticklabels():
            lbl.set_fontweight("bold")
    for j in range(len(metrics), len(axes)):
        axes[j].axis("off")
    if title is None:
        title = f"Chronicity outcomes averaged across simulations ({agg})\n"
    title = title + "P undetected = " + str(pu)
    if fixed_params_note:
        title += f"\n{fixed_params_note}"
    fig.suptitle(title, y=1.02, fontsize=SUPTITLE_SIZE, fontfamily="serif", fontweight="bold")
    fig.tight_layout()

    # PANEL LETTERS: A upper-left, B upper-right (above colorbar),
    # C lower-left, D lower-right. Placed just outside each panel's
    # outer edge (including tick labels and colorbar) so they never cover data.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    corners = ["upper left", "upper right", "lower left", "lower right"]
    for i in range(min(len(metrics), 4)):
        bbox = axes[i].get_tightbbox(renderer)
        if cbar_axes[i] is not None:
            bbox = bbox.union([bbox, cbar_axes[i].get_tightbbox(renderer)])
        (x0, y0), (x1, y1) = to_fig.transform([[bbox.x0, bbox.y0], [bbox.x1, bbox.y1]])
        corner = corners[i]
        x, ha = (x0, "right") if "left" in corner else (x1, "left")
        y, va = (y1, "top") if "upper" in corner else (y0, "bottom")
        fig.text(x, y, "ABCD"[i], fontsize=SUPTITLE_SIZE, fontweight="bold",
                 fontfamily="serif", ha=ha, va=va)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig

def plot_undetected_heatmap_grid(summary_df, x_param="P homeless", y_param="P exit",
                                 facet_param="P undetected", metric="Frac Undetected Chronic",
                                 agg="mean", cmap="rocket_r", annot=True, fmt=".2f",
                                 share_scale=True, facet_order=None, panel_size=4.5,
                                 fixed_params_note=None, save_path=None):
    set_style()

    facet_vals = facet_order or sorted(summary_df[facet_param].unique())
    x_vals = sorted(summary_df[x_param].unique())
    y_vals = sorted(summary_df[y_param].unique(), reverse=True)

    ncols = len(facet_vals)
    fig, axes = plt.subplots(1, ncols, figsize=(panel_size * ncols + 1.5, panel_size + 0.5),
                             sharey=True)
    axes = np.atleast_1d(axes).flatten()

    vmin, vmax = (None, None)
    if share_scale:
        vmin, vmax = summary_df[metric].min(), summary_df[metric].max()

    for i, (ax, fval) in enumerate(zip(axes, facet_vals)):
        sub = summary_df.loc[summary_df[facet_param] == fval]
        pivot = sub.pivot_table(index=y_param, columns=x_param, values=metric, aggfunc=agg)
        pivot = pivot.reindex(index=y_vals, columns=x_vals)
        sns.heatmap(pivot, ax=ax, annot=annot, fmt=fmt, cmap=cmap,
                    vmin=vmin, vmax=vmax, annot_kws={"size": 10},
                    cbar=(i == ncols - 1),
                    cbar_kws={"label": METRIC_LABELS.get(metric, metric)} if i == ncols - 1 else None)
        ax.set_title(f"{facet_param} = {fval}", fontsize=16)
        ax.set_xlabel(x_param)
        if i == 0:
            ax.set_ylabel(y_param)
        else:
            ax.set_ylabel("")

    title = f"{METRIC_LABELS.get(metric, metric)}\nfaceted by {facet_param} (agg={agg})"
    if fixed_params_note:
        title += f"\n{fixed_params_note}"
    fig.suptitle(title, y=1.05, fontsize=20)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig

def plot_timeseries(timeseries, keys, title=None, save_path=None, logy=False):
    set_style()
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = {"Ever_homeless": "#1f77b4", "Consecutive_counts": "#2ca02c", "Episodic_counts": "#7f7f7f"}
    labels_used = set()
    for key in keys:
        if key not in timeseries:
            continue
        series = timeseries[key]
        for col, label in [("Ever_homeless", "Ever homeless"), ("Consecutive_counts", "Ever consecutive"),
                            ("Episodic_counts", "Ever episodic")]:
            lbl = label if label not in labels_used else None
            ax.plot(series["Times"], series[col], color=colors[col], alpha=0.5, label=lbl)
            labels_used.add(label)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("Timestep (days)"); ax.set_ylabel("Count")
    ax.set_title(title or "System-wide chronicity counts over time")
    ax.legend()
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig

def plot_timeseries_ax(timeseries, keys, ax, title=None, save_path=None, logy=False,
                        xlabel="", ylabel="", show_legend=False, count="cumulative",
                       summary_df = pd.DataFrame(), ylim=None):
    set_style()
    if count == "cumulative":
        plot_labels = {"Ever_consecutive": "Ever consecutive", "Ever_episodic": "Ever episodic"}
        plot_labels_sorted = ["Ever_consecutive", "Ever_episodic"]
        colors = {"Ever_consecutive": "#2ca02c", "Ever_episodic": "#1f77b4"}
        markers = {"Ever_consecutive": "o", "Ever_episodic": "x"}
    else:
        plot_labels = {"Consecutive_counts": "Currently consecutive", "Episodic_counts": "Currently episodic"}
        plot_labels_sorted = ["Consecutive_counts", "Episodic_counts"]
        colors = {"Consecutive_counts": "#2ca02c", "Episodic_counts": "#1f77b4"}
        markers = {"Consecutive_counts": "o", "Episodic_counts": "x"}
    # Circles (solid fill) vs. X's, so the two series are distinguishable in black and white too
    MARKER_SIZE = 250
    labels_used = set()
    ax.tick_params(axis='both', labelsize=32)
    line_width = 1.5 * plt.rcParams["lines.linewidth"]
    for key in keys:
        if key not in timeseries:
            continue
        series = timeseries[key]
        for col in plot_labels_sorted:
            label = plot_labels[col]
            lbl = label if label not in labels_used else None
            ax.scatter(range(0, 36), series[col], color=colors[col], marker=markers[col],
                       s=MARKER_SIZE, alpha=1.0, label=lbl,
                       linewidth=4 if markers[col] == "x" else line_width)
            labels_used.add(label)
            if count == "PIT":
                this_df = summary_df.loc[(summary_df['P homeless'] == key[1]) &
                                         (summary_df['P exit'] == key[2]) &
                                         (summary_df['P undetected'] == key[3])]
                ave_per_und_ep = np.average(this_df['# Undetected Chronic'] / this_df['# Episodic'])
                ax.annotate(f"Average undetected\nepisodic: {round(ave_per_und_ep*100, 1)}%", xy=(0.02, 0.95), xycoords="axes fraction",
                            ha="left", va="top", fontsize=48)
    if logy:
        ax.set_yscale("log")
    if ylim is not None:      # (ymin, ymax) shared by every panel when same_scale=True
        ax.set_ylim(ylim)
    if title:
        ax.set_title(title, fontsize=52)
    ax.set_xlabel(xlabel, fontsize=64)
    ax.set_ylabel(ylabel, fontsize=64)
    if show_legend:
        ax.legend(loc="best", prop={"size": 42, "weight": "bold"}, labelcolor="black")
    return ax


def plot_undetected_stripplot(summary_df, x_param, hue_param, pu, same_scale = False, save_path=None):
    set_style()
    fig, ax = plt.subplots(figsize=(9, 6))
    # Each hue level gets its own color AND marker shape, so the plot reads in color or in black and white.
    # Drawn point by point (seaborn's stripplot can't vary marker by hue); mimics stripplot's dodge + jitter.
    MARKERS = ["*", "x", "^", "s", "o"]      # star, x, triangle, square, circle
    HOLLOW = {"s", "o", "^"}                  # markers drawn as a colored outline with no fill
    y_col = "Frac Undetected Chronic"
    x_vals = sorted(summary_df[x_param].unique())
    hue_vals = sorted(summary_df[hue_param].unique())
    colors = sns.color_palette("Set1", len(hue_vals))
    slot = 0.8 / len(hue_vals)                # width of each hue's slot within an x category
    rng = np.random.default_rng(0)            # fixed seed so the jitter is the same every run
    for h, hval in enumerate(hue_vals):
        marker = MARKERS[h % len(MARKERS)]
        offset = -0.4 + slot * (h + 0.5)
        xs, ys = [], []
        for xi, xval in enumerate(x_vals):
            y = summary_df.loc[(summary_df[x_param] == xval) & (summary_df[hue_param] == hval), y_col].to_numpy()
            xs.extend(xi + offset + rng.uniform(-0.3 * slot, 0.3 * slot, len(y)))
            ys.extend(y)
        size = 60 if marker == "*" else 36
        if marker in HOLLOW:
            ax.scatter(xs, ys, marker=marker, s=size, alpha=0.75, facecolors="none",
                       edgecolors=colors[h], linewidths=1.5, label=str(hval))
        elif marker in ("x", "+"):
            ax.scatter(xs, ys, marker=marker, s=size, alpha=0.75, color=colors[h],
                       linewidths=1.8, label=str(hval))
        else:
            ax.scatter(xs, ys, marker=marker, s=size, alpha=0.75, color=colors[h],
                       edgecolors="black", linewidths=0.6, label=str(hval))
    ax.set_xticks(range(len(x_vals)))
    ax.set_xticklabels([str(v) for v in x_vals])
    ax.set_xlim(-0.5, len(x_vals) - 0.5)
    ax.set_xlabel(x_param)
    if same_scale:
        ax.set_ylim(bottom = 0.0, top = 0.43)
        save_path = 'images/strip_plot_' + str(pu) + '_same_scale.png'
    ax.set_title(f"Undetected episodic chronicity, by {x_param} / {hue_param}\nP_u = {pu}", fontfamily="serif")
    ax.set_ylabel("% Episodic Chronicity Undetected")
    ax.legend(title=hue_param, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize="small",
              markerscale=1.3)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


# VISUALIZATIONS

    # HEAT MAPS

        # FOR VARYING P_H, P_E
def heat_map_vary_ph_pe(summary_df):
    for pu in [0.0025, 0.005, 0.0075, 0.01, 0.0125]:
        summary_df_pu = summary_df.loc[summary_df['P undetected'] == pu]
        fig1 = plot_heatmap_grid(summary_df_pu, x_param="P homeless", y_param="P exit", pu=pu,
                                save_path="images/heatmaps_pe_ph_"+str(pu)+".png")

        # STATUS CONVERSIONS (CtoE, CtoC, EtoC, EtoE) FOR VARYING P_H, P_E
def heat_map_conversions_vary_ph_pe(summary_df, use_pct=False):
    """One figure per P undetected value; four heat maps (CtoE, CtoC, EtoC, EtoE)
    over P homeless x P exit. use_pct=True plots the % columns instead of counts."""
    metrics = ["CtoE", "CtoC", "EtoC", "EtoE"]
    if use_pct:
        metrics = [m + " %" for m in metrics]
    suffix = "_pct" if use_pct else ""
    for pu in sorted(summary_df['P undetected'].unique()):
        summary_df_pu = summary_df.loc[summary_df['P undetected'] == pu]
        fig = plot_heatmap_grid(summary_df_pu, x_param="P homeless", y_param="P exit", pu=pu,
                                metrics=metrics,
                                title="Chronic status churn and conversions\naveraged across simulations (mean), ",
                                save_path="images/heatmaps_conversions_pe_ph_" + str(pu) + suffix + ".png")
        plt.close(fig)

        # FOR VARYING P_U
def heat_map_vary_pu(summary_df):
    METRIC_LABELS.update({
        "Frac Undetected Chronic": "Undetected chronic (frac. of chronic pop.)",
    })
    fig = plot_undetected_heatmap_grid(
        summary_df,
        x_param="P homeless", y_param="P exit", facet_param="P undetected",
        metric="Frac Undetected Chronic", agg="mean", cmap="rocket_r",
        save_path="images/undetected_heatmap_grid.png",
    )

        # TIMESERIES MEGA-PANEL COMPARING CHRONICITY COUNTS OVER TIME WITH VARYING P_H, P_E
def shared_ylim(timeseries, keys, cols, pad_frac=0.05):
    """(ymin, ymax) covering every value in `cols` across all `keys`, padded by
    pad_frac of the range so the highest and lowest points don't sit on the frame."""
    vals = np.concatenate([np.asarray(timeseries[k][c], dtype=float) for k in keys for c in cols])
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    pad = pad_frac * (hi - lo) if hi > lo else 1.0
    return (lo - pad, hi + pad)

def timeseries_mega_panel(count="cumulative", timeseries = dict(), summary_df = pd.DataFrame(),
                          same_scale=False):
    """same_scale=True puts every panel in a megapanel on the same y-axis: ymin/ymax are
    set just past the lowest/highest value among all series drawn in that megapanel."""

    p_u_values = sorted({k[3] for k in timeseries.keys()})
    plotted_cols = (["Ever_consecutive", "Ever_episodic"] if count == "cumulative"
                    else ["Consecutive_counts", "Episodic_counts"])

    for p_u in p_u_values:
        print(f'Generating timeseries megapanel for pu={p_u}')
        fig, axes = plt.subplots(nrows=5, ncols=5, figsize=(90, 60))

        ylim = None
        if same_scale:
            panel_keys = [k for k in timeseries if k[3] == p_u
                          and any(k[1] == y / 10000 for y in range(25, 126, 25))
                          and any(k[2] == z / 10000 for z in range(125, 24, -25))]
            ylim = shared_ylim(timeseries, panel_keys, plotted_cols)

        for y in range(25, 126, 25):
            for z in range(125, 24, -25):
                thisrow = int(5 - (z / 25))
                thiscol = int((y / 25) - 1)
                thisax = axes[thisrow, thiscol]
                this_key = (0, y / 10000, z / 10000, p_u)
                matching_keys = [k for k in timeseries if k[1] == this_key[1] and k[2] == this_key[2] and k[3] == this_key[3]]
                is_legend_ax = (thisrow == 4 and thiscol == 4)

                if y == 25 and thisrow != 4:
                    plot_timeseries_ax(timeseries, keys=matching_keys, ax=thisax,
                                       title = f"p_h={this_key[1]}, p_e={this_key[2]}",
                                       ylabel = "P_e = " + str(z / 10000),
                                       show_legend = is_legend_ax, count = count,
                                       summary_df = summary_df, ylim = ylim)
                elif thisrow == 4 and y == 25:
                    plot_timeseries_ax(timeseries, keys=matching_keys, ax=thisax,
                                       title = f"p_h={this_key[1]}, p_e={this_key[2]}",
                                       xlabel = "P_h = " + str(y / 10000),
                                       ylabel = "P_e = " + str(z / 10000), show_legend = is_legend_ax,
                                       count = count,
                                       summary_df = summary_df, ylim = ylim)
                elif thisrow == 4 and y != 25:
                    plot_timeseries_ax(timeseries, keys=matching_keys, ax=thisax,
                                       title = f"p_h={this_key[1]}, p_e={this_key[2]}",
                                       xlabel = "P_h = " + str(y / 10000),
                                       show_legend = is_legend_ax, count = count,
                                       summary_df = summary_df, ylim = ylim)
                else:
                    plot_timeseries_ax(timeseries, keys=matching_keys, ax=thisax,
                                       title = f"p_h={this_key[1]}, p_e={this_key[2]}",
                                       show_legend = is_legend_ax, count = count,
                                       summary_df = summary_df, ylim = ylim)
        fig.subplots_adjust(left=0.06, bottom=0.06)
        # Move the legend out of the bottom-right panel into the empty top-right corner of the figure
        legend_ax = axes[4, 4]
        handles, labels = legend_ax.get_legend_handles_labels()
        if legend_ax.get_legend() is not None:
            legend_ax.get_legend().remove()
        fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.985, 0.985),
                   prop={"size": 48, "weight": "bold"}, labelcolor="black", markerscale=1.5,
                   frameon=True, borderpad=0.8)
        fig.text(0.015, 0.5, "Count", rotation="vertical", fontsize=64, fontweight="bold", ha="center",
                      va="center")
        fig.text(0.5, 0.015, "Month", rotation="horizontal", fontsize=64, fontweight="bold",
                     ha="center", va="center")
        if count == "cumulative":
            fig.suptitle(f'Effects of P Homeless, P Exit on\nCumulative Chronicity Counts over Time (p_u = {p_u})',
                        fontsize = 100, fontfamily = "serif", fontweight = "bold")
        else:
            fig.suptitle(f'Point-in-Time Chronicity Counts by Month (p_u = {p_u})', fontsize = 100, fontfamily = "serif",
                         fontweight = "bold")
        scale_tag = "_same_scale" if same_scale else ""
        fig.savefig(f'images/timeseries_panel_pu_{p_u}_{count}{scale_tag}.jpg')
        plt.close(fig)

    # STRIP PLOTS
def strip_plots(summary_df, same_scale = False):
    for pu in [0.0025, 0.005, 0.0075, 0.01, 0.0125]:
        summary_df_pu = summary_df.loc[summary_df['P undetected'] == pu]
        fig3 = plot_undetected_stripplot(summary_df_pu, x_param="P homeless",pu = pu, hue_param="P exit",
                                         same_scale = same_scale, save_path=f"images/undetected_stripplot_v2_{pu}.png")

def send_help():
    print("📊 Be sure you've generated necessary data first by running generate_dataset.py. Then create a visualization from the sweep_results/pu_pe_ph_summary.csv/.pkl files by running this script with one of the following visualization names as the argument:\n \
            -  heat_map_vary_ph_pe\n \
            -  heat_map_vary_pu\n \
            -  heat_map_conversions\n \
            -  heat_map_conversions_pct\n \
            -  strip_plots\n \
            -  timeseries_mega_panel_ever\n \
            -  timeseries_mega_panel_current\n \
            -  timeseries_mega_panel_ever_same_scale\n \
            -  timeseries_mega_panel_current_same_scale\n \
            -  all")
    sys.exit(0)

if __name__ == "__main__":
    req = sys.argv[1:][0]

    if req == "help" or req == "--h":
        send_help()

    if req == "heat_map_vary_ph_pe":
        summary_df = load_sweep(out_dir="sweep_results", tag="pu_pe_ph", which = "summary_df")
        print("Generating a heat map with varying PH and PE")
        heat_map_vary_ph_pe(summary_df)
    elif req == "heat_map_vary_pu":
        summary_df = load_sweep(out_dir="sweep_results", tag="pu_pe_ph", which="summary_df")
        print("Generating a heat map with varying PU")
        heat_map_vary_pu(summary_df)
    elif req in ("heat_map_conversions", "heat_map_conversions_pct"):
        summary_df = load_sweep(out_dir="sweep_results", tag="pu_pe_ph", which="summary_df")
        print("Generating status-conversion heat maps with varying PH and PE")
        heat_map_conversions_vary_ph_pe(summary_df, use_pct=(req == "heat_map_conversions_pct"))
    elif req == "strip_plots":
        summary_df = load_sweep(out_dir="sweep_results", tag="pu_pe_ph", which="summary_df")
        print("Generating strip plots")
        strip_plots(summary_df)
    elif req == "strip_plots_same_scale":
        summary_df = load_sweep(out_dir="sweep_results", tag="pu_pe_ph", which="summary_df")
        print("Generating strip plots")
        strip_plots(summary_df, same_scale=True)
    elif req == "timeseries_mega_panel_ever":
        summary_df, timeseries = load_sweep(out_dir="sweep_results", tag="pu_pe_ph", which="both")
        print("Generating a timeseries mega panel of real-time counts of ever-chronic")
        timeseries_mega_panel(count = "cumulative", timeseries = timeseries, summary_df=summary_df)
    elif req in ("timeseries_mega_panel_ever_same_scale", "timeseries_mega_panel_current_same_scale"):
        summary_df, timeseries = load_sweep(out_dir="sweep_results", tag="pu_pe_ph", which="both")
        count = "cumulative" if "_ever_" in req else "PIT"
        print(f"Generating a timeseries mega panel ({count}) with every panel on the same y-axis scale")
        timeseries_mega_panel(count = count, timeseries = timeseries, summary_df=summary_df, same_scale=True)
    elif req == "timeseries_mega_panel_current":
        summary_df, timeseries = load_sweep(out_dir="sweep_results", tag="pu_pe_ph", which="both")
        print("Generating a timeseries mega panel of month-by-month counts of currently-chronic")
        timeseries_mega_panel(count = "PIT", timeseries = timeseries, summary_df=summary_df)
    elif req == "all":
        summary_df, timeseries = load_sweep(out_dir="sweep_results", tag="pu_pe_ph", which = "both")
        heat_map_vary_ph_pe(summary_df)
        if "CtoE" in summary_df.columns:   # older CSVs don't have the conversion columns
            heat_map_conversions_vary_ph_pe(summary_df, use_pct=True)
        heat_map_vary_pu(summary_df)
        strip_plots(summary_df)
        timeseries_mega_panel(count="cumulative", timeseries=timeseries, summary_df=summary_df)
        timeseries_mega_panel(count="PIT", timeseries=timeseries, summary_df=summary_df)
    else:
        print(f"❓ Unknown argument {req} \n")
        send_help()

