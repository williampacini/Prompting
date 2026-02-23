"""Visualize CaP-Agent0 ablation study results for ICML single-column format."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Parse the ablation data
# Format: code compilation success / task reward / task success
DATA = {
    "Cube Lift": {"Human": 93, "S3": 59, "M4": 95, "+SL": 98, "+SL+1M(10)": 98, "+SL+3M(3)": 97},
    "Cube Stack": {"Human": 73, "S3": 47, "M4": 90, "+SL": 92, "+SL+1M(10)": 96, "+SL+3M(3)": 98},
    "Spill Wipe": {"Human": 100, "S3": 58, "M4": 95, "+SL": 97, "+SL+1M(10)": 100, "+SL+3M(3)": 100},
    "Peg Insert": {"Human": 80, "S3": 2, "M4": 0, "+SL": 0, "+SL+1M(10)": 0, "+SL+3M(3)": 0},
    "Cube Restack": {"Human": 47, "S3": 0, "M4": 61, "+SL": 75, "+SL+1M(10)": 90, "+SL+3M(3)": 89},
    "Two Arm Lift": {"Human": 94, "S3": 2, "M4": 34, "+SL": 43, "+SL+1M(10)": 69, "+SL+3M(3)": 74},
    "Two Arm Handover": {"Human": 91, "S3": 1, "M4": 8, "+SL": 8, "+SL+1M(10)": 8, "+SL+3M(3)": 20},
}

# Method labels (short names for display)
METHODS = ["S3", "M4", "+SL", "+SL+1M(10)", "+SL+3M(3)"]
METHOD_LABELS = [
    "S3\n(Baseline)",
    "M4\n(+VDM)",
    "+Skill\nLibrary",
    "+1 Model\n(10 queries)",
    "+3 Models\n(3×3 queries)",
]

TASKS = list(DATA.keys())
SHORT_TASKS = ["Lift", "Stack", "Wipe", "Insert", "Restack", "2-Arm\nLift", "2-Arm\nHandover"]


def main() -> None:
    # Colors - consistent blue gradient scheme across plots
    COLOR_S3 = "#D4E6F1"      # Lightest blue (baseline - matches ablation)
    COLOR_ROBOMANUS = "#1A5276"  # Dark teal/blue (proposed)
    COLOR_HUMAN = "#E85D75"   # Coral red (consistent with other plots)
    # Ablation gradient colors (light to dark teal)
    ABLATION_COLORS = ["#D4E6F1", "#85C1E9", "#5DADE2", "#2E86AB", "#1A5276"]

    # Calculate averages for each method
    method_avgs = {}
    for method in METHODS + ["Human"]:
        vals = [DATA[task][method] for task in TASKS]
        method_avgs[method] = np.mean(vals)

    print("=" * 70)
    print("CaP-Agent0 Ablation Study - Task Success Rate (%)")
    print("=" * 70)
    print(f"\n{'Task':<20} {'Human':>8} {'S3':>8} {'M4':>8} {'+SL':>8} {'+1M':>8} {'+3M':>8}")
    print("-" * 70)
    for task in TASKS:
        d = DATA[task]
        print(f"{task:<20} {d['Human']:>8} {d['S3']:>8} {d['M4']:>8} {d['+SL']:>8} {d['+SL+1M(10)']:>8} {d['+SL+3M(3)']:>8}")
    print("-" * 70)
    print(f"{'Average':<20} {method_avgs['Human']:>8.1f} {method_avgs['S3']:>8.1f} {method_avgs['M4']:>8.1f} {method_avgs['+SL']:>8.1f} {method_avgs['+SL+1M(10)']:>8.1f} {method_avgs['+SL+3M(3)']:>8.1f}")

    # =========================================================================
    # PLOT: Grouped bar chart - compact for ICML single column
    # =========================================================================
    fig, ax = plt.subplots(figsize=(3.5, 3.2))  # ICML single column width ~3.25"
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    n_tasks = len(TASKS)
    n_methods = len(METHODS)
    x = np.arange(n_tasks)
    width = 0.14  # Width of each bar

    # Color scheme - gradient from light to dark blue, with proposed method highlighted
    colors = [
        "#D4E6F1",  # S3 - lightest
        "#85C1E9",  # M4
        "#5DADE2",  # +SL
        "#3498DB",  # +1M
        "#1A5276",  # +3M (proposed) - darkest, highlighted
    ]

    # Plot bars for each method
    for i, (method, label, color) in enumerate(zip(METHODS, METHOD_LABELS, colors)):
        vals = [DATA[task][method] for task in TASKS]
        offset = (i - n_methods / 2 + 0.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=label.replace("\n", " "),
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        # Highlight the proposed method with edge
        if method == "+SL+3M(3)":
            for bar in bars:
                bar.set_edgecolor("#E74C3C")
                bar.set_linewidth(1.5)

    # Add human baseline as horizontal markers
    for i, task in enumerate(TASKS):
        human_val = DATA[task]["Human"]
        ax.plot(
            [i - 0.4, i + 0.4],
            [human_val, human_val],
            color=COLOR_HUMAN,
            linewidth=1.5,
            linestyle="--",
            zorder=4,
        )

    # Add a single human legend entry
    ax.plot([], [], color=COLOR_HUMAN, linewidth=1.5, linestyle="--", label="Human Expert")

    # Styling
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace(" ", "\n") for t in TASKS], fontsize=7, fontweight="bold")
    ax.set_ylabel("Task Success (%)", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.tick_params(axis="y", labelsize=8)

    # Grid
    ax.yaxis.grid(True, alpha=0.3, linestyle="-", linewidth=0.5, zorder=1)
    ax.set_axisbelow(True)

    # Spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAAAAA")
    ax.spines["bottom"].set_color("#AAAAAA")

    # Legend - compact, below plot
    ax.legend(
        fontsize=6,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        framealpha=0.9,
        edgecolor="none",
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=0.8,
    )

    ax.set_title("CaP-Agent0 Ablation Study", fontsize=10, fontweight="bold", pad=8)

    fig.tight_layout(pad=0.3)
    fig.subplots_adjust(bottom=0.28)
    fig.savefig(OUTPUT_DIR / "robomanus_ablation.png", dpi=300, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    fig.savefig(OUTPUT_DIR / "robomanus_ablation.pdf", bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig)

    # =========================================================================
    # PLOT 2: Horizontal stacked improvement chart (alternative view)
    # =========================================================================
    fig2, ax2 = plt.subplots(figsize=(3.5, 2.8))
    fig2.patch.set_facecolor("white")
    ax2.set_facecolor("white")

    # Calculate incremental improvements
    method_order = ["S3", "M4", "+SL", "+SL+1M(10)", "+SL+3M(3)"]

    # Average performance by method
    avg_perf = [method_avgs[m] for m in method_order]
    human_avg = method_avgs["Human"]

    # Incremental gains
    gains = [avg_perf[0]]  # S3 baseline
    for i in range(1, len(avg_perf)):
        gains.append(avg_perf[i] - avg_perf[i - 1])

    # Colors for stacked bars
    stack_colors = ["#D4E6F1", "#85C1E9", "#5DADE2", "#3498DB", "#1A5276"]
    labels = ["S3 (Baseline)", "+VDM (M4)", "+Skill Library", "+Parallel (1M)", "+Parallel (3M)"]

    # Create stacked horizontal bar
    y_pos = 0
    left = 0
    for i, (gain, color, label) in enumerate(zip(gains, stack_colors, labels)):
        bar = ax2.barh(y_pos, gain, left=left, color=color, edgecolor="white", linewidth=0.5, label=label, height=0.5)
        # Add value label inside bar if space permits
        if gain > 8:
            ax2.text(left + gain / 2, y_pos, f"+{gain:.0f}" if i > 0 else f"{gain:.0f}",
                     ha="center", va="center", fontsize=7, fontweight="bold", color="white" if i >= 3 else "#333")
        left += gain

    # Human baseline line
    ax2.axvline(x=human_avg, color=COLOR_HUMAN, linewidth=2, linestyle="--", label="Human Expert", zorder=5)
    ax2.text(human_avg + 1, y_pos + 0.35, f"Human\n{human_avg:.0f}%", fontsize=7, color=COLOR_HUMAN, fontweight="bold", va="bottom")

    # Final CaP-Agent0 value
    ax2.text(avg_perf[-1] - 2, y_pos, f"{avg_perf[-1]:.0f}%", ha="right", va="center", fontsize=8, fontweight="bold", color="white")

    ax2.set_xlim(0, 100)
    ax2.set_ylim(-0.5, 0.8)
    ax2.set_yticks([])
    ax2.set_xlabel("Average Task Success (%)", fontsize=9, fontweight="bold")

    # Spines
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_color("#AAAAAA")
    ax2.tick_params(axis="x", labelsize=8)

    # Legend
    ax2.legend(
        fontsize=6,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        framealpha=0.9,
        edgecolor="none",
        handlelength=1.2,
        columnspacing=0.6,
    )

    ax2.set_title("Cumulative Contribution of CaP-Agent0 Components", fontsize=9, fontweight="bold", pad=8)

    fig2.tight_layout(pad=0.3)
    fig2.subplots_adjust(bottom=0.32)
    fig2.savefig(OUTPUT_DIR / "robomanus_ablation_cumulative.png", dpi=300, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    fig2.savefig(OUTPUT_DIR / "robomanus_ablation_cumulative.pdf", bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig2)

    # =========================================================================
    # PLOT 3: Clean comparison - fewer methods, clearer message
    # =========================================================================
    fig3, ax3 = plt.subplots(figsize=(3.5, 2.5))
    fig3.patch.set_facecolor("white")
    ax3.set_facecolor("white")

    # Focus on key comparisons: S3 (baseline), M4, Full CaP-Agent0, Human
    key_methods = ["S3", "+SL+3M(3)", "Human"]
    key_labels = ["S3\n(Single-turn)", "CaP-Agent0\n(Proposed)", "Human\nExpert"]
    key_colors = [COLOR_S3, COLOR_ROBOMANUS, COLOR_HUMAN]

    x3 = np.arange(len(TASKS))
    width3 = 0.25

    for i, (method, label, color) in enumerate(zip(key_methods, key_labels, key_colors)):
        vals = [DATA[task][method] for task in TASKS]
        offset = (i - 1) * width3
        bars = ax3.bar(
            x3 + offset,
            vals,
            width3,
            label=label.replace("\n", " "),
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )

    ax3.set_xticks(x3)
    ax3.set_xticklabels([t.replace(" ", "\n") for t in TASKS], fontsize=6.5, fontweight="bold")
    ax3.set_ylabel("Task Success (%)", fontsize=9, fontweight="bold")
    ax3.set_ylim(0, 110)
    ax3.tick_params(axis="y", labelsize=8)

    ax3.yaxis.grid(True, alpha=0.3, linestyle="-", linewidth=0.5, zorder=1)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_color("#AAAAAA")
    ax3.spines["bottom"].set_color("#AAAAAA")

    ax3.legend(
        fontsize=7,
        loc="upper right",
        framealpha=0.9,
        edgecolor="none",
    )

    ax3.set_title("CaP-Agent0 vs Baselines", fontsize=10, fontweight="bold", pad=6)

    fig3.tight_layout(pad=0.3)
    fig3.savefig(OUTPUT_DIR / "robomanus_comparison.png", dpi=300, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    fig3.savefig(OUTPUT_DIR / "robomanus_comparison.pdf", bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig3)

    # =========================================================================
    # PLOT 4: RECOMMENDED - Clean horizontal bar chart showing ablation
    # =========================================================================
    fig4, ax4 = plt.subplots(figsize=(3.5, 2.8))
    fig4.patch.set_facecolor("white")
    ax4.set_facecolor("white")

    # Ablation methods in order
    ablation_methods = ["S3", "M4", "+SL", "+SL+1M(10)", "+SL+3M(3)"]
    ablation_labels = [
        "S3 (Single-turn)",
        "+VDM",
        "+Skill Library",
        "+Parallel (1M×10)",
        "+Parallel (3M×3)",
    ]

    avg_perf = [method_avgs[m] for m in ablation_methods]
    human_avg = method_avgs["Human"]

    y_pos = np.arange(len(ablation_methods))

    # Color gradient from light to dark
    colors = ["#D4E6F1", "#85C1E9", "#5DADE2", "#3498DB", "#1A5276"]

    bars = ax4.barh(y_pos, avg_perf, color=colors, edgecolor="white", linewidth=0.8, height=0.7, zorder=3)

    # Highlight the proposed method (last one)
    bars[-1].set_edgecolor(COLOR_ROBOMANUS)
    bars[-1].set_linewidth(2)

    # Human baseline line
    ax4.axvline(x=human_avg, color=COLOR_HUMAN, linewidth=2, linestyle="--", zorder=4)
    ax4.text(human_avg + 1, len(y_pos) - 0.3, f"Human\n{human_avg:.0f}%", fontsize=7, color=COLOR_HUMAN,
             fontweight="bold", va="center", ha="left")

    # Add value labels at end of bars
    for i, (bar, val) in enumerate(zip(bars, avg_perf)):
        color = "white" if i >= 3 else "#333"
        ax4.text(val - 2, bar.get_y() + bar.get_height()/2, f"{val:.0f}%",
                 ha="right", va="center", fontsize=8, fontweight="bold", color=color)

    # Add improvement annotations
    improvements = ["", "+30.6", "+4.3", "+6.9", "+2.4"]
    for i, (bar, imp) in enumerate(zip(bars, improvements)):
        if imp:
            ax4.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, imp,
                     ha="left", va="center", fontsize=6.5, color="#27AE60", fontweight="bold")

    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(ablation_labels, fontsize=8, fontweight="bold")
    ax4.set_xlim(0, 95)
    ax4.set_xlabel("Avg. Task Success (%)", fontsize=9, fontweight="bold")
    ax4.tick_params(axis="x", labelsize=8)

    ax4.xaxis.grid(True, alpha=0.3, linestyle="-", linewidth=0.5, zorder=1)
    ax4.set_axisbelow(True)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.spines["left"].set_color("#AAAAAA")
    ax4.spines["bottom"].set_color("#AAAAAA")

    # Add annotation for proposed method
    ax4.annotate("Proposed", xy=(avg_perf[-1], y_pos[-1]), xytext=(avg_perf[-1] - 15, y_pos[-1] + 0.6),
                 fontsize=7, fontweight="bold", color=COLOR_ROBOMANUS,
                 arrowprops=dict(arrowstyle="->", color=COLOR_ROBOMANUS, lw=1))

    ax4.set_title("CaP-Agent0 Ablation", fontsize=10, fontweight="bold", pad=8)
    ax4.invert_yaxis()

    fig4.tight_layout(pad=0.3)
    fig4.savefig(OUTPUT_DIR / "robomanus_ablation_horizontal.png", dpi=300, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    fig4.savefig(OUTPUT_DIR / "robomanus_ablation_horizontal.pdf", bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig4)

    # =========================================================================
    # PLOT 5: Combined view - ablation + per-task breakdown (FLAT aspect ratio)
    # =========================================================================
    fig5, (ax5a, ax5b) = plt.subplots(1, 2, figsize=(6, 2.3), gridspec_kw={'width_ratios': [1, 2.2]})
    fig5.patch.set_facecolor("white")

    # Left: Ablation summary (horizontal bars)
    ax5a.set_facecolor("white")
    y_pos5 = np.arange(len(ablation_methods))
    bars5 = ax5a.barh(y_pos5, avg_perf, color=ABLATION_COLORS, edgecolor="white", linewidth=0.8, height=0.7, zorder=3)

    # Highlight proposed method with hatching
    bars5[-1].set_hatch("//")
    bars5[-1].set_edgecolor("white")

    # Value labels to the right of bars (avoid overlap)
    for i, (bar, val) in enumerate(zip(bars5, avg_perf)):
        ax5a.text(val + 1.5, bar.get_y() + bar.get_height()/2, f"{val:.0f}",
                  ha="left", va="center", fontsize=7, fontweight="bold", color="#333")

    ax5a.set_yticks(y_pos5)
    ax5a.set_yticklabels(["S3", "M4", "+SL", "+1M", "+3M"], fontsize=7, fontweight="bold")
    ax5a.set_xlim(0, 95)
    ax5a.set_xlabel("Avg. Success (%)", fontsize=8, fontweight="bold")
    ax5a.tick_params(axis="x", labelsize=7)
    ax5a.xaxis.grid(True, alpha=0.3, linestyle="-", linewidth=0.5, zorder=1)
    ax5a.set_axisbelow(True)
    ax5a.spines["top"].set_visible(False)
    ax5a.spines["right"].set_visible(False)
    ax5a.spines["left"].set_color("#AAAAAA")
    ax5a.spines["bottom"].set_color("#AAAAAA")
    ax5a.invert_yaxis()
    ax5a.set_title("Ablation", fontsize=9, fontweight="bold", pad=6)

    # Right: Per-task comparison (S3 vs CaP-Agent0 vs Human)
    ax5b.set_facecolor("white")
    x5 = np.arange(len(TASKS))
    width5 = 0.26

    s3_vals = [DATA[t]["S3"] for t in TASKS]
    rm_vals = [DATA[t]["+SL+3M(3)"] for t in TASKS]
    human_vals = [DATA[t]["Human"] for t in TASKS]

    bars_hum = ax5b.bar(x5 - width5, human_vals, width5, label="Human", color=COLOR_HUMAN,
                         edgecolor="white", linewidth=0.5, zorder=3)
    bars_s3 = ax5b.bar(x5, s3_vals, width5, label="S3 (Baseline)", color=COLOR_S3,
                        edgecolor="white", linewidth=0.5, zorder=3)
    bars_rm = ax5b.bar(x5 + width5, rm_vals, width5, label="CaP-Agent0 (Ours)", color=COLOR_ROBOMANUS,
                        edgecolor="white", linewidth=0.5, zorder=3, hatch="//")

    # Add value labels on top of bars - simplified to avoid clutter
    for i, (s3, rm, hum) in enumerate(zip(s3_vals, rm_vals, human_vals)):
        # Only label CaP-Agent0 (proposed) values - key focus (now on the right)
        if rm > 5:
            ax5b.text(i + width5, rm + 2, f"{rm:.0f}", ha="center", va="bottom", fontsize=6, fontweight="bold", color="#1A5276")

    short_labels = ["Lift", "Stack", "Wipe", "Insert", "Restack", "2A-Lift", "2A-Hand"]
    ax5b.set_xticks(x5)
    ax5b.tick_params(axis="x", labelrotation=15)
    ax5b.set_xticklabels(short_labels, fontsize=8, fontweight="bold")
    ax5b.set_ylabel("Task Success (%)", fontsize=9, fontweight="bold")
    ax5b.set_ylim(0, 115)
    ax5b.tick_params(axis="y", labelsize=7)
    ax5b.yaxis.grid(True, alpha=0.3, linestyle="-", linewidth=0.5, zorder=1)
    ax5b.set_axisbelow(True)
    ax5b.spines["top"].set_visible(False)
    ax5b.spines["right"].set_visible(False)
    ax5b.spines["left"].set_color("#AAAAAA")
    ax5b.spines["bottom"].set_color("#AAAAAA")
    ax5b.set_title("Per-Task Performance", fontsize=10, fontweight="bold", pad=6)

    # Place legend below the right plot, centered under it
    handles, labels = ax5b.get_legend_handles_labels()
    ax5b.legend(handles, labels, fontsize=8, loc="upper center", 
                bbox_to_anchor=(0.5, -0.16),
                # bbox_to_anchor=(1.0, 1.1),
                ncol=3, framealpha=0.95, edgecolor="none", handlelength=1.5, handletextpad=0.5,
                columnspacing=1.5)

    fig5.tight_layout(pad=0.5)
    # fig5.tight_layout()
    fig5.subplots_adjust(bottom=0.18)  # Make room for legend
    fig5.savefig(OUTPUT_DIR / "robomanus_combined.png", dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    fig5.savefig(OUTPUT_DIR / "robomanus_combined.pdf", bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig5)

    # =========================================================================
    # PLOT 6: FINAL RECOMMENDED - Single clean figure for paper
    # Using consistent color scheme
    # =========================================================================
    fig6, ax6 = plt.subplots(figsize=(6, 2.2))
    fig6.patch.set_facecolor("white")
    ax6.set_facecolor("white")

    # Show S3, CaP-Agent0 (proposed), Human side by side for each task
    x6 = np.arange(len(TASKS))
    width6 = 0.26

    s3_vals = [DATA[t]["S3"] for t in TASKS]
    rm_vals = [DATA[t]["+SL+3M(3)"] for t in TASKS]
    human_vals = [DATA[t]["Human"] for t in TASKS]

    # Bars with consistent colors
    bars_s3 = ax6.bar(x6 - width6, s3_vals, width6, label="S3 (Baseline)", color=COLOR_S3,
                       edgecolor="white", linewidth=0.5, zorder=3)
    bars_rm = ax6.bar(x6, rm_vals, width6, label="CaP-Agent0 (Ours)", color=COLOR_ROBOMANUS,
                       edgecolor="white", linewidth=0.5, zorder=3, hatch="//")
    bars_hum = ax6.bar(x6 + width6, human_vals, width6, label="Human Expert", color=COLOR_HUMAN,
                        edgecolor="white", linewidth=0.5, zorder=3)

    # Add CaP-Agent0 value labels
    for i, rm in enumerate(rm_vals):
        if rm > 5:
            ax6.text(i, rm + 2, f"{rm:.0f}", ha="center", va="bottom", fontsize=6, fontweight="bold", color="#1A5276")

    # Task labels
    task_labels = ["Cube Lift", "Cube Stack", "Spill Wipe", "Peg Insert", "Cube Restack", "Two Arm Lift", "Two Arm Handover"]
    ax6.set_xticks(x6)
    ax6.set_xticklabels(task_labels, fontsize=7, fontweight="bold", rotation=15, ha="right")
    ax6.set_ylabel("Task Success (%)", fontsize=9, fontweight="bold")
    ax6.set_ylim(0, 115)
    ax6.tick_params(axis="y", labelsize=8)

    # Grid and spines
    ax6.yaxis.grid(True, alpha=0.3, linestyle="-", linewidth=0.5, zorder=1)
    ax6.set_axisbelow(True)
    ax6.spines["top"].set_visible(False)
    ax6.spines["right"].set_visible(False)
    ax6.spines["left"].set_color("#AAAAAA")
    ax6.spines["bottom"].set_color("#AAAAAA")

    # Legend
    ax6.legend(fontsize=7, loc="upper right", framealpha=0.95, edgecolor="none",
               handlelength=1.2, handletextpad=0.4)

    # Add average annotation
    avg_s3 = np.mean(s3_vals)
    avg_rm = np.mean(rm_vals)
    avg_hum = np.mean(human_vals)
    ax6.text(0.02, 0.95, f"Avg: S3={avg_s3:.0f}%  Ours={avg_rm:.0f}%  Human={avg_hum:.0f}%",
             transform=ax6.transAxes, fontsize=7, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.9))

    ax6.set_title("CaP-Agent0 Per-Task Performance", fontsize=10, fontweight="bold", pad=8)

    fig6.tight_layout(pad=0.3)
    fig6.savefig(OUTPUT_DIR / "robomanus_final.png", dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    fig6.savefig(OUTPUT_DIR / "robomanus_final.pdf", bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig6)

    print(f"\nSaved plots to {OUTPUT_DIR}/:")
    print("  - robomanus_ablation.png/pdf (Full ablation with all methods)")
    print("  - robomanus_ablation_cumulative.png/pdf (Stacked contribution view)")
    print("  - robomanus_comparison.png/pdf (Clean 3-way comparison)")
    print("  - robomanus_ablation_horizontal.png/pdf (Horizontal bar ablation)")
    print("  - robomanus_combined.png/pdf (Combined ablation + per-task view)")
    print("  - robomanus_final.png/pdf (RECOMMENDED: Clean per-task comparison)")


if __name__ == "__main__":
    main()
