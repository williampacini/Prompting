"""Analyze code compilation success across abstraction levels (P, NP, L, L/NE) by model group."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Model groupings
CLOSED_SOURCE = [
    "google/gemini-3-pro",
    "anthropic/claude-opus-4-5",
    "openai/gpt-5.2",
    "openai/gpt-5.1",
    "openai/o1",
    "openai/o4-mini",
    "anthropic/claude-haiku-4-5-v1",
]

OPEN_SOURCE = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    # "Qwen/Qwen2.5-Coder-7B-Instruct",
    "Qwen/Qwen-235b",
    "moonshotai/kimi-k2-instruct",
    "deepseek-ai/deepseek-v3.1-terminus",
]

# All 7 tasks with their available abstraction levels
# Column indices for P, NP, L, L/NE for each task
# Note: Cube Re-Stack only has P and NP (no L or L/NE columns)
TASK_COLUMNS = {
    "Cube Lift": {"P": 2, "NP": 3, "L": 4, "L/NE": 5},
    "Cube Stack": {"P": 11, "NP": 12, "L": 13, "L/NE": 14},
    "Spill Wipe": {"P": 20, "NP": 21, "L": 22, "L/NE": 23},
    "Peg Insert": {"P": 29, "NP": 30, "L": 31, "L/NE": 32},
    "Cube Re-Stack": {"P": 38, "NP": 39},  # No L or L/NE columns
    "Two Arm Lift": {"P": 45, "NP": 46, "L": 47, "L/NE": 48},
    "Two Arm Handover": {"P": 54, "NP": 55, "L": 56, "L/NE": 57},
}

# Reversed order: Low abstraction → High abstraction (increasing left to right)
ABSTRACTION_LEVELS = ["L/NE", "L", "NP", "P"]
DISPLAY_LABELS = ["S4", "S3", "S2", "S1"]  # Display names for the levels (reversed)


def parse_compilation_success(cell: str) -> float | None:
    """Extract code compilation success (1st value) from cell format: success/reward/completed."""
    if pd.isna(cell) or str(cell).strip() in ("N/A", "-", "", "nan"):
        return None
    try:
        parts = str(cell).strip().split("/")
        if len(parts) >= 1:
            # Convert to percentage (0-100 scale)
            return float(parts[0]) * 100
    except (ValueError, IndexError):
        pass
    return None


def main() -> None:
    df = pd.read_csv("raw_data/eval_matrix_cvs_human_row.csv", header=None)

    # Extract data for each model group
    groups = {
        "Closed Source": CLOSED_SOURCE,
        "Open Source": OPEN_SOURCE,
    }

    # Store results: {group: {level: [values across all models and tasks]}}
    results: dict[str, dict[str, list[float]]] = {
        group: {level: [] for level in ABSTRACTION_LEVELS} for group in groups
    }

    # Store per-model results for top/worst lines: {model_name: {level: avg_value}}
    model_results: dict[str, dict[str, list[float]]] = {}

    # Process each model
    for _, row in df.iloc[2:18].iterrows():
        model_name = row.iloc[0]
        if pd.isna(model_name) or str(model_name).strip() == "":
            continue

        # Find which group this model belongs to
        group = None
        for g, models in groups.items():
            if model_name in models:
                group = g
                break
        if group is None:
            continue

        # Initialize model results storage
        if model_name not in model_results:
            model_results[model_name] = {level: [] for level in ABSTRACTION_LEVELS}

        # Extract values for each task and abstraction level
        for task, cols in TASK_COLUMNS.items():
            # Get available levels for this task
            available_levels = [lvl for lvl in ABSTRACTION_LEVELS if lvl in cols]
            task_vals = {}
            all_valid = True
            for level in available_levels:
                val = parse_compilation_success(row.iloc[cols[level]])
                if val is None:
                    all_valid = False
                    break
                task_vals[level] = val

            # Only include if all available levels have valid data for this task
            if all_valid:
                for level in available_levels:
                    results[group][level].append(task_vals[level])
                    model_results[model_name][level].append(task_vals[level])

    # Calculate mean and std for each group and level
    stats: dict[str, dict[str, tuple[float, float]]] = {}
    for group in groups:
        stats[group] = {}
        for level in ABSTRACTION_LEVELS:
            vals = results[group][level]
            if vals:
                mean = np.mean(vals)
                std = np.std(vals, ddof=1)
                n = len(vals)
                sem = std / np.sqrt(n)  # Standard error of mean
                stats[group][level] = (mean, sem)
            else:
                stats[group][level] = (0, 0)

    # Calculate per-model average performance and find top/worst
    model_avg_perf: dict[str, tuple[float, dict[str, float]]] = {}
    for model_name, level_vals in model_results.items():
        # Calculate average for each level (across tasks)
        level_means = {}
        valid_model = True
        for level in ABSTRACTION_LEVELS:
            if level_vals[level]:
                level_means[level] = np.mean(level_vals[level])
            else:
                valid_model = False
                break
        if valid_model:
            # Overall average across all levels
            overall_avg = np.mean(list(level_means.values()))
            model_avg_perf[model_name] = (overall_avg, level_means)

    # Get top 3 models by overall average
    sorted_models = sorted(model_avg_perf.items(), key=lambda x: x[1][0], reverse=True)
    top3_models = sorted_models[:3]
    print("\nTop 3 models by overall compilation success:")
    for model_name, (avg, _) in top3_models:
        print(f"  {model_name}: {avg:.2f}%")

    # Get worst 3 models (excluding Qwen2.5-Coder-7B-Instruct)
    excluded_models = ["Qwen/Qwen2.5-Coder-7B-Instruct"]
    filtered_models = [m for m in sorted_models if m[0] not in excluded_models]
    worst3_models = filtered_models[-3:]  # Last 3 are worst
    print("\nWorst 3 models by overall compilation success (excluding Qwen2.5-Coder-7B):")
    for model_name, (avg, _) in worst3_models:
        print(f"  {model_name}: {avg:.2f}%")

    # Print summary
    print("\n" + "=" * 80)
    print("Code Compilation Success across Abstraction Levels")
    print("=" * 80)
    for group in groups:
        print(f"\n{group}:")
        print(f"  {'Level':<10} {'Mean':>10} {'SEM':>10} {'N samples':>12}")
        print("  " + "-" * 45)
        for level, display in zip(ABSTRACTION_LEVELS, DISPLAY_LABELS):
            mean, sem = stats[group][level]
            n = len(results[group][level])
            print(f"  {display:<10} {mean:>10.2f} {sem:>10.2f} {n:>12}")

    # Create the plot - ICML single column format (flatter aspect ratio)
    fig, ax = plt.subplots(figsize=(6, 3))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Color scheme
    colors = {
        "Closed Source": "#1f77b4",  # Blue
        "Open Source": "#ff7f0e",    # Orange
    }

    x = np.arange(len(ABSTRACTION_LEVELS))

    # Plot faint background lines for top 3 models
    top3_colors = ["#4daf4a", "#377eb8", "#984ea3"]  # Green, blue, purple (muted)
    for i, (model_name, (_, level_means)) in enumerate(top3_models):
        model_vals = [level_means[level] for level in ABSTRACTION_LEVELS]
        # Extract short model name for display
        short_name = model_name.split("/")[-1] if "/" in model_name else model_name
        ax.plot(
            x, model_vals,
            linestyle="--",
            linewidth=1.5,
            alpha=0.5,
            color=top3_colors[i % len(top3_colors)],
            label=short_name,
            zorder=1,
        )

    # Plot faint background lines for worst 3 models
    worst3_colors = ["#e41a1c", "#ff7f00", "#a65628"]  # Red, orange, brown (muted)
    for i, (model_name, (_, level_means)) in enumerate(worst3_models):
        model_vals = [level_means[level] for level in ABSTRACTION_LEVELS]
        # Extract short model name for display
        short_name = model_name.split("/")[-1] if "/" in model_name else model_name
        ax.plot(
            x, model_vals,
            linestyle=":",
            linewidth=1.5,
            alpha=0.5,
            color=worst3_colors[i % len(worst3_colors)],
            label=short_name,
            zorder=1,
        )

    for group in groups:
        means = [stats[group][level][0] for level in ABSTRACTION_LEVELS]
        sems = [stats[group][level][1] for level in ABSTRACTION_LEVELS]

        # Plot line with markers
        ax.plot(
            x, means,
            marker="o",
            markersize=8,
            linewidth=2.5,
            label=group,
            color=colors[group],
            zorder=3,
        )

        # Add shaded confidence interval (±1 SEM)
        means_arr = np.array(means)
        sems_arr = np.array(sems)
        ax.fill_between(
            x,
            means_arr - sems_arr,
            means_arr + sems_arr,
            alpha=0.2,
            color=colors[group],
            zorder=2,
        )

    # Styling
    ax.set_xticks(x)
    ax.set_xticklabels(DISPLAY_LABELS, fontsize=12, fontweight="bold")
    # ax.set_xlabel("Abstraction Level (Low → High)", fontsize=12, fontweight="bold", labelpad=6)
    ax.set_ylabel("Compilation Success (%)", fontsize=12, fontweight="bold", labelpad=6)
    ax.set_ylim(0, 105)  # Slightly above 100 to show full markers
    ax.tick_params(axis="y", labelsize=11)

    # Grid
    ax.yaxis.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)
    ax.set_axisbelow(True)

    # Spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAAAAA")
    ax.spines["bottom"].set_color("#AAAAAA")

    # Legend - combine all into one legend below the plot
    # Get handles and labels
    handles, labels = ax.get_legend_handles_labels()

    # Split into top3 (first 3), worst3 (next 3), and groups (last 2)
    top3_handles, top3_labels = handles[:3], labels[:3]
    worst3_handles, worst3_labels = handles[3:6], labels[3:6]
    group_handles, group_labels = handles[6:], labels[6:]

    # Combine all handles/labels: groups first, then best, then worst
    all_handles = group_handles + top3_handles + worst3_handles
    all_labels = group_labels + top3_labels + worst3_labels

    # Single legend below the plot
    ax.legend(
        all_handles,
        all_labels,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        framealpha=0.9,
        ncol=4,  # 4 columns to fit everything horizontally
        handlelength=1.5,
        handletextpad=0.4,
        columnspacing=1.0,
        borderpad=0.4,
    )

    # # Title
    # ax.set_title(
    #     "Abstraction Level (Low → High)",
    #     fontsize=13,
    #     fontweight="bold",
    #     pad=8,
    # )

    fig.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "compilation_analysis.png", dpi=300, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    fig.savefig(OUTPUT_DIR / "compilation_analysis.pdf", bbox_inches="tight", pad_inches=0.15, facecolor="white")
    print(f"\nSaved: {OUTPUT_DIR}/compilation_analysis.png and {OUTPUT_DIR}/compilation_analysis.pdf")


if __name__ == "__main__":
    main()

