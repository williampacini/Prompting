"""Show how human-crafted abstractions bridge the performance gap between humans and models."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# All models (excluding Human)
MODELS = [
    "google/gemini-3-pro",
    "anthropic/claude-opus-4-5",
    "openai/gpt-5.2",
    "openai/gpt-5.1",
    "openai/o1",
    "openai/o4-mini",
    "anthropic/claude-haiku-4-5-v1",
    # "openai/gpt-oss-120b",
    # "openai/gpt-oss-20b",
    # "Qwen/Qwen-235b",
    # "moonshotai/kimi-k2-instruct",
    # "deepseek-ai/deepseek-v3.1-terminus",
]

# Tasks with all 4 abstraction levels (6 tasks - excluding Cube Re-Stack which lacks L column)
TASK_COLUMNS = {
    "Cube Lift": {"P": 2, "NP": 3, "L": 4, "L/NE": 5},
    "Cube Stack": {"P": 11, "NP": 12, "L": 13, "L/NE": 14},
    "Spill Wipe": {"P": 20, "NP": 21, "L": 22, "L/NE": 23},
    "Peg Insert": {"P": 29, "NP": 30, "L": 31, "L/NE": 32},
    "Two Arm Lift": {"P": 45, "NP": 46, "L": 47, "L/NE": 48},
    "Two Arm Handover": {"P": 54, "NP": 55, "L": 56, "L/NE": 57},
}

ABSTRACTION_LEVELS = ["P", "NP", "L", "L/NE"]
DISPLAY_LABELS = ["S1", "S2", "S3", "S4"]


def parse_cell(cell: str) -> float | None:
    """Extract task completion (3rd value) from cell format: success/reward/completed."""
    if pd.isna(cell) or str(cell).strip() in ("N/A", "-", "", "nan"):
        return None
    try:
        parts = str(cell).strip().split("/")
        if len(parts) >= 3:
            return float(parts[2])
    except (ValueError, IndexError):
        pass
    return None


def main() -> None:
    df = pd.read_csv("raw_data/eval_matrix_cvs_human_row.csv", header=None)

    # Extract Human data (row index 2)
    human_row = df.iloc[2]
    human_data: dict[str, list[float]] = {level: [] for level in ABSTRACTION_LEVELS}
    
    for task, cols in TASK_COLUMNS.items():
        for level in ABSTRACTION_LEVELS:
            val = parse_cell(human_row.iloc[cols[level]])
            if val is not None:
                human_data[level].append(val)

    # Extract Model data
    model_data: dict[str, list[float]] = {level: [] for level in ABSTRACTION_LEVELS}
    
    for _, row in df.iloc[3:18].iterrows():
        model_name = row.iloc[0]
        if pd.isna(model_name) or str(model_name).strip() == "" or model_name not in MODELS:
            continue

        for task, cols in TASK_COLUMNS.items():
            task_vals = {}
            all_valid = True
            for level in ABSTRACTION_LEVELS:
                val = parse_cell(row.iloc[cols[level]])
                if val is None:
                    all_valid = False
                    break
                task_vals[level] = val

            if all_valid:
                for level in ABSTRACTION_LEVELS:
                    model_data[level].append(task_vals[level])

    # Calculate statistics
    human_means = [np.mean(human_data[level]) for level in ABSTRACTION_LEVELS]
    model_means = [np.mean(model_data[level]) for level in ABSTRACTION_LEVELS]
    model_sems = [np.std(model_data[level], ddof=1) / np.sqrt(len(model_data[level])) for level in ABSTRACTION_LEVELS]

    # Calculate performance recovery (% of human performance)
    recovery_pct = [m / h * 100 if h > 0 else 0 for m, h in zip(model_means, human_means)]

    # Calculate improvement multiplier from L/NE to P
    improvement = model_means[0] / model_means[3] if model_means[3] > 0 else float('inf')

    # Print summary
    print("\n" + "=" * 80)
    print("Abstraction Gap Analysis: Human vs Models")
    print("=" * 80)
    print(f"\n{'Level':<8} {'Human':>10} {'Models':>10} {'Gap':>10} {'Recovery %':>12}")
    print("-" * 55)
    for i, (level, display) in enumerate(zip(ABSTRACTION_LEVELS, DISPLAY_LABELS)):
        gap = human_means[i] - model_means[i]
        print(f"{display:<8} {human_means[i]:>10.1f} {model_means[i]:>10.1f} {gap:>10.1f} {recovery_pct[i]:>11.1f}%")
    
    print(f"\n🔑 Key Insight: Adding human-crafted abstractions improves model performance by {improvement:.1f}x")
    print(f"   (from {model_means[3]:.1f}% at M4 to {model_means[0]:.1f}% at SLA)")

    # =========================================================================
    # PLOT 1: Human vs Model Performance with Gap Visualization
    # =========================================================================
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")

    x = np.arange(len(ABSTRACTION_LEVELS))
    width = 0.38

    # Colors consistent with human_vs_single_turn.png
    human_color = "#E85D75"  # Coral red
    model_color = "#4A90D9"  # Blue

    # Human bars
    bars_human = ax.bar(
        x - width/2, human_means, width, 
        label="Human Expert", 
        color=human_color, 
        edgecolor="white", 
        linewidth=1.5,
        zorder=3,
    )
    
    # Model bars with error bars
    bars_model = ax.bar(
        x + width/2, model_means, width, 
        label="Frontier Models (Avg)", 
        color=model_color, 
        edgecolor="white", 
        linewidth=1.5,
        yerr=model_sems, 
        capsize=3, 
        error_kw={"elinewidth": 1.5, "capthick": 1.5, "color": "#333"},
        zorder=3,
    )

    # Add shaded gap region between bars and show gap value
    for i in range(len(x)):
        gap = human_means[i] - model_means[i]
        # Shaded gap area
        ax.fill_between(
            [x[i] - 0.02, x[i] + 0.02],
            [model_means[i] + model_sems[i], model_means[i] + model_sems[i]],
            [human_means[i], human_means[i]],
            color="#FFB4B4",
            alpha=0.5,
            zorder=2,
        )
        # Gap value - just the number, positioned neatly
        mid_y = (human_means[i] + model_means[i]) / 2
        ax.text(
            x[i], mid_y, f"{gap:.0f}", 
            fontsize=10, ha="center", va="center", 
            color="#C41E3A", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.8),
            zorder=4,
        )

    # Value labels on bars
    for bar in bars_human:
        ax.text(
            bar.get_x() + bar.get_width()/2, bar.get_height() + 2, 
            f"{bar.get_height():.0f}", 
            ha="center", va="bottom", fontsize=10, fontweight="bold", color="#333"
        )
    for bar, sem in zip(bars_model, model_sems):
        ax.text(
            bar.get_x() + bar.get_width()/2, bar.get_height() + sem + 2, 
            f"{bar.get_height():.0f}", 
            ha="center", va="bottom", fontsize=10, fontweight="bold", color="#333"
        )

    ax.set_xticks(x)
    ax.set_xticklabels(DISPLAY_LABELS, fontsize=14, fontweight="bold")
    ax.set_xlabel("Abstraction Level (High → Low)", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_ylabel("Task Success Rate (%)", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_ylim(0, 110)
    ax.tick_params(axis="y", labelsize=11)
    
    # Legend
    ax.legend(fontsize=10, loc="upper right", framealpha=0.95, edgecolor="none")
    
    # Grid and spines
    ax.yaxis.grid(True, alpha=0.4, linestyle="-", linewidth=0.5, color="#CCC", zorder=1)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAA")
    ax.spines["bottom"].set_color("#AAA")
    
    ax.set_title("Human-Crafted Abstractions Close the Performance Gap", fontsize=13, fontweight="bold", pad=15)

    fig.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "abstraction_gap_comparison.png", dpi=200, bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    fig.savefig(OUTPUT_DIR / "abstraction_gap_comparison.pdf", bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    plt.close(fig)

    # =========================================================================
    # PLOT 2: Performance Recovery (% of Human Performance)
    # =========================================================================
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    fig2.patch.set_facecolor("#FAFAFA")
    ax2.set_facecolor("#FAFAFA")

    # Gradient colors from coral (low) to blue (high) - consistent with theme
    recovery_colors = [plt.cm.RdYlBu(pct / 100) for pct in recovery_pct]
    bars = ax2.bar(x, recovery_pct, color=recovery_colors, edgecolor="white", linewidth=1.5, width=0.55, zorder=3)

    # Add 100% reference line
    ax2.axhline(y=100, color="#E85D75", linestyle="--", linewidth=2, label="Human-level (100%)", zorder=2)

    # Value labels
    for bar, pct in zip(bars, recovery_pct):
        ax2.text(
            bar.get_x() + bar.get_width()/2, bar.get_height() + 2, 
            f"{pct:.0f}%", ha="center", va="bottom", 
            fontsize=12, fontweight="bold", color="#333"
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(DISPLAY_LABELS, fontsize=14, fontweight="bold")
    ax2.set_xlabel("Abstraction Level (High → Low)", fontsize=13, fontweight="bold", labelpad=10)
    ax2.set_ylabel("% of Human Performance", fontsize=13, fontweight="bold", labelpad=10)
    ax2.set_ylim(0, 115)
    ax2.tick_params(axis="y", labelsize=11)
    ax2.legend(fontsize=10, loc="upper right", framealpha=0.95, edgecolor="none")
    ax2.yaxis.grid(True, alpha=0.4, linestyle="-", linewidth=0.5, color="#CCC", zorder=1)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#AAA")
    ax2.spines["bottom"].set_color("#AAA")
    ax2.set_title(f"Models Recover {recovery_pct[0]:.0f}% of Human Performance\nwith High-Level Abstractions", fontsize=13, fontweight="bold", pad=15)

    fig2.tight_layout(pad=0.5)
    fig2.savefig(OUTPUT_DIR / "performance_recovery.png", dpi=200, bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    fig2.savefig(OUTPUT_DIR / "performance_recovery.pdf", bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    plt.close(fig2)

    # =========================================================================
    # PLOT 3: Improvement Waterfall - Incremental gains from each abstraction
    # =========================================================================
    fig3, ax3 = plt.subplots(figsize=(7, 5))
    fig3.patch.set_facecolor("#FAFAFA")
    ax3.set_facecolor("#FAFAFA")

    # Calculate incremental improvements (from L/NE upward)
    levels_reversed = list(reversed(DISPLAY_LABELS))  # M4, M3, S2, SLA
    means_reversed = list(reversed(model_means))
    
    increments = [means_reversed[0]]  # Base: L/NE performance
    for i in range(1, len(means_reversed)):
        increments.append(means_reversed[i] - means_reversed[i-1])

    # Waterfall chart - consistent color scheme
    cumulative = 0
    colors_wf = ["#E85D75", "#6BA3D6", "#5B9BD5", "#4A90D9"]  # Base coral, improvements blue gradient
    
    for i, (inc, label) in enumerate(zip(increments, levels_reversed)):
        if i == 0:
            bar = ax3.bar(i, inc, bottom=0, color=colors_wf[i], edgecolor="white", linewidth=1.5, width=0.55, zorder=3)
            ax3.text(i, inc/2, f"{inc:.0f}%\n(base)", ha="center", va="center", fontsize=10, fontweight="bold", color="white")
        else:
            bar = ax3.bar(i, inc, bottom=cumulative, color=colors_wf[i], edgecolor="white", linewidth=1.5, width=0.55, zorder=3)
            if inc > 3:  # Only show label if bar is tall enough
                ax3.text(i, cumulative + inc/2, f"+{inc:.0f}%", ha="center", va="center", fontsize=10, fontweight="bold", color="white")
        cumulative += inc

    # Connect bars with lines
    for i in range(len(increments) - 1):
        cum_before = sum(increments[:i+1])
        ax3.plot([i + 0.28, i + 0.72], [cum_before, cum_before], color="#888", linestyle="--", linewidth=1.2, zorder=2)

    ax3.set_xticks(range(len(levels_reversed)))
    ax3.set_xticklabels(levels_reversed, fontsize=14, fontweight="bold")
    ax3.set_xlabel("Adding Abstractions (Low → High)", fontsize=13, fontweight="bold", labelpad=10)
    ax3.set_ylabel("Cumulative Success Rate (%)", fontsize=13, fontweight="bold", labelpad=10)
    ax3.set_ylim(0, max(model_means) * 1.15)
    ax3.tick_params(axis="y", labelsize=11)
    ax3.yaxis.grid(True, alpha=0.4, linestyle="-", linewidth=0.5, color="#CCC", zorder=1)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_color("#AAA")
    ax3.spines["bottom"].set_color("#AAA")
    ax3.set_title(f"Each Abstraction Layer Adds Performance\n({improvement:.1f}× total improvement from M4 to SLA)", fontsize=13, fontweight="bold", pad=15)

    fig3.tight_layout(pad=0.5)
    fig3.savefig(OUTPUT_DIR / "abstraction_waterfall.png", dpi=200, bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    fig3.savefig(OUTPUT_DIR / "abstraction_waterfall.pdf", bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    plt.close(fig3)

    print(f"\nSaved plots to {OUTPUT_DIR}/:")
    print("  - abstraction_gap_comparison.png/pdf (Human vs Models with gap)")
    print("  - performance_recovery.png/pdf (% of human performance)")
    print("  - abstraction_waterfall.png/pdf (Incremental gains)")


if __name__ == "__main__":
    main()

