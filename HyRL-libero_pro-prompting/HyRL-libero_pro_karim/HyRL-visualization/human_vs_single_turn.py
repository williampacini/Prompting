"""Compare human vs models on L/NE (No In-Context Usage Examples) across all tasks."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def parse_cell(cell: str) -> float | None:
    """Extract task completion (3rd value) from cell format: success/reward/completed."""
    if pd.isna(cell) or cell in ("N/A", "-", ""):
        return None
    try:
        parts = cell.strip().split("/")
        if len(parts) >= 3:
            return float(parts[2])
    except (ValueError, IndexError):
        pass
    return None


def main() -> None:
    df = pd.read_csv("raw_data/eval_matrix_cvs_human_row.csv", header=None)

    # Row 2 (index 1) contains column headers
    headers = df.iloc[1].tolist()

    # Find L/NE column indices for each task
    lne_indices: list[int] = []
    for i, h in enumerate(headers):
        if isinstance(h, str) and h.strip() == "L/NE":
            lne_indices.append(i)

    # Task names - 6 tasks that have L/NE columns
    # Note: Cube Re-Stack doesn't have an L/NE column in the CSV, so it's automatically excluded
    task_row = df.iloc[0].tolist()
    tasks = ["Cube Lift", "Cube Stack", "Spill Wipe", "Peg Insert", "Two Arm Lift", "Two Arm Handover"]

    # Extract model names and L/NE values (rows 3-17, indices 2-16)
    model_rows = df.iloc[2:18]

    results: dict[str, list[float | None]] = {}
    for _, row in model_rows.iterrows():
        model_name = row.iloc[0]
        if pd.isna(model_name) or model_name.strip() == "":
            continue
        
        # Get L/NE values for each task
        completions = []
        for idx in lne_indices:
            val = parse_cell(str(row.iloc[idx]))
            completions.append(val)
        results[model_name] = completions

    # Debug: Print per-task values
    print("\n" + "=" * 120)
    print(f"L/NE column indices: {lne_indices}")
    print(f"Tasks: {tasks}")
    print("=" * 120)
    header = f"{'Model':<40}" + "".join(f"{t:<15}" for t in tasks) + "Count"
    print(header)
    print("-" * 120)
    for model, vals in results.items():
        row = f"{model:<40}"
        for v in vals:
            row += f"{str(v):<15}"
        valid_count = sum(1 for v in vals if v is not None)
        row += f"{valid_count}"
        print(row)
    print("=" * 120)

    # Calculate average completion rate (ignoring None values)
    avg_completions: dict[str, float] = {}
    for model, vals in results.items():
        valid_vals = [v for v in vals if v is not None]
        if valid_vals:
            avg_completions[model] = np.mean(valid_vals)
        else:
            avg_completions[model] = 0.0

    # Sort by average completion rate (descending), but keep Human first
    human_val = avg_completions.pop("Human", 0.0)
    sorted_models = sorted(avg_completions.items(), key=lambda x: x[1], reverse=True)

    # Prepare data for plotting
    names = ["Human"] + [m[0] for m in sorted_models]
    values = [human_val] + [m[1] for m in sorted_models]

    # Shorten model names for display
    def shorten_name(name: str) -> str:
        name = name.replace("google/", "").replace("anthropic/", "").replace("openai/", "")
        name = name.replace("Qwen/", "").replace("moonshotai/", "").replace("deepseek-ai/", "")
        return name

    display_names = [shorten_name(n) for n in names]

    # Create figure with beautiful styling
    fig, ax = plt.subplots(figsize=(16, 7))
    
    # Set background
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")

    # Color palette - warm gradient from coral to soft blue
    human_color = "#E85D75"  # Coral red for human
    model_colors = plt.cm.Blues(np.linspace(0.35, 0.75, len(sorted_models)))[::-1]
    colors = [human_color] + list(model_colors)

    # Create bars
    bars = ax.bar(
        range(len(values)), 
        values, 
        color=colors, 
        edgecolor="white", 
        linewidth=1.5,
        width=0.75,
        zorder=3,
    )

    # Add value labels on top of bars - larger and bold
    for i, (bar, val) in enumerate(zip(bars, values)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#333333",
        )

    # Styling - bold model names
    ax.set_xlabel("")
    ax.set_ylabel("Avg. Task Completion\n(out of 100 trials)", fontsize=13, fontweight="bold", color="#333333")
    ax.set_xticks(range(len(display_names)))
    ax.set_xticklabels(display_names, rotation=45, ha="right", fontsize=10, fontweight="bold", color="#333333")
    ax.set_ylim(0, max(values) * 1.18)

    # Add subtle horizontal gridlines
    ax.yaxis.grid(True, alpha=0.4, linestyle="-", linewidth=0.5, color="#CCCCCC", zorder=1)
    ax.set_axisbelow(True)

    # Clean up spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAAAAA")
    ax.spines["bottom"].set_color("#AAAAAA")
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    # Style tick marks
    ax.tick_params(axis="y", colors="#555555", labelsize=10)
    ax.tick_params(axis="x", colors="#555555", length=0)

    # Title
    ax.set_title(
        "Average task success rate for human expert vs frontier models", 
        fontsize=14, 
        fontweight="bold", 
        pad=20,
        color="#222222",
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "human_vs_single_turn.png", dpi=200, bbox_inches="tight", facecolor="#FAFAFA")
    fig.savefig(OUTPUT_DIR / "human_vs_single_turn.pdf", bbox_inches="tight", facecolor="#FAFAFA")
    print(f"Saved: {OUTPUT_DIR}/human_vs_single_turn.png and {OUTPUT_DIR}/human_vs_single_turn.pdf")

    # Print summary table
    print("\n" + "=" * 60)
    print(f"{'Model':<45} {'Avg Completion':>12}")
    print("=" * 60)
    for name, val in zip(names, values):
        print(f"{name:<45} {val:>12.2f}")


if __name__ == "__main__":
    main()

