"""Compare Human vs S2 (high-level) vs S3 (low-level) vs M4 (low-level multi-turn).

Shows that multi-turn helps models better understand API usage.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def parse_task_success(cell: str) -> float | None:
    """Extract task success rate (3rd value) from cell format: compilation/reward/success."""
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
    # Read and clean the CSV
    df = pd.read_csv("raw_data/vdm_l_comparisons.csv")

    # Clean up task names (handle multi-line)
    df["Task"] = df["Task"].str.replace("\n", " ").str.strip()

    # Parse task success rates
    conditions = ["Human", "S2", "S3", "M3", "M4"]

    tasks = []
    data = {cond: [] for cond in conditions}

    for _, row in df.iterrows():
        task = row["Task"]
        if pd.isna(task) or task.strip() == "":
            continue
        tasks.append(task)

        for cond in conditions:
            val = parse_task_success(row.get(cond, None))
            data[cond].append(val if val is not None else 0)

    # Print summary
    print("\n" + "=" * 90)
    print("Task Success Rate Comparison")
    print("=" * 90)
    print(f"{'Task':<20} {'Human':>10} {'S2':>10} {'S3':>10} {'M3':>10} {'M4':>10}")
    print("-" * 90)
    for i, task in enumerate(tasks):
        print(f"{task:<20} {data['Human'][i]:>10.1f} {data['S2'][i]:>10.1f} {data['S3'][i]:>10.1f} {data['M3'][i]:>10.1f} {data['M4'][i]:>10.1f}")

    # Calculate averages for S2, S3, M3, M4 (include all values for fair comparison)
    avg_s2 = np.mean(data["S2"])
    avg_s3 = np.mean(data["S3"])
    avg_m3 = np.mean(data["M3"])
    avg_m4 = np.mean(data["M4"])

    print("-" * 90)
    print(f"{'Average':<20} {'':<10} {avg_s2:>10.1f} {avg_s3:>10.1f} {avg_m3:>10.1f} {avg_m4:>10.1f}")

    # Create the plot - wider figure
    fig, ax = plt.subplots(figsize=(18, 5))
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")

    # Colors - consistent with visual_feedback_comparison.py
    # M3 uses same blue as M4 but with hatching to show human inductive bias
    colors = {
        "S2": "#B8D4E3",         # Pale blue (high-level, like S2)
        "S3": "#F5A623",         # Orange/amber (low-level single-turn)
        "M3": "#2E86AB",         # Deep blue (with human bias - will add hatching)
        "M4": "#2E86AB",         # Deep blue (multi-turn, pure learning)
    }

    # Labels for legend
    # labels = {
    #     "S2": "S2: High-level API",
    #     "S3": "S3: Low-level API",
    #     "M3": "M3: Low-level Multi-turn + Human Inductive Bias",
    #     "M4": "M4: Low-level Multi-turn (Pure)",
    # }

    labels = {
        "S2": "S2",
        "S3": "S3",
        "M3": "M3",
        "M4": "M4",
    }
    width = 0.18
    conditions = ["S2", "S3", "M3", "M4"]

    # Track x positions
    x_pos = 0
    x_ticks = []
    x_labels_plot = []

    # --- AVERAGE ---
    offsets = [-1.5*width, -0.5*width, 0.5*width, 1.5*width]
    avg_vals = {"S2": avg_s2, "S3": avg_s3, "M3": avg_m3, "M4": avg_m4}
    for i, cond in enumerate(conditions):
        avg_val = avg_vals[cond]
        hatch = "//" if cond == "M3" else None
        ax.bar(
            x_pos + offsets[i],
            avg_val,
            width,
            color=colors[cond],
            edgecolor="white" if cond != "M3" else "#1a5a75",
            linewidth=1.5,
            zorder=3,
            hatch=hatch,
        )
        ax.text(
            x_pos + offsets[i],
            avg_val + 1.5,
            f"{avg_val:.0f}",
            ha="center",
            va="bottom",
            fontsize=15,
            fontweight="bold",
            color="#333",
        )
    x_ticks.append(x_pos)
    x_labels_plot.append("Average")
    # x_pos += 1.5
    x_pos += 1.0

    # Divider after Average
    ax.axvline(x=x_pos - 0.5, color="#AAA", linestyle="--", linewidth=1.5, alpha=0.7, zorder=2)

    # --- PER-TASK BARS ---
    task_spacing = 1.0
    for task_idx, task in enumerate(tasks):
        task_x = x_pos + task_idx * task_spacing

        for i, cond in enumerate(conditions):
            val = data[cond][task_idx]
            hatch = "//" if cond == "M3" else None
            bar = ax.bar(
                task_x + offsets[i],
                val,
                width,
                color=colors[cond],
                edgecolor="white" if cond != "M3" else "#1a5a75",
                linewidth=1.5,
                zorder=3,
                hatch=hatch,
            )
            if val > 0:
                ax.text(
                    task_x + offsets[i],
                    val + 1.5,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=15,
                    fontweight="bold",
                    color=colors[cond] if cond != "M3" else "#1a5a75",
                )

        x_ticks.append(task_x)
        x_labels_plot.append(task)

    # Styling
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels_plot, fontsize=15, fontweight="bold")
    ax.set_ylabel("Task Success Rate (%)", fontsize=20, fontweight="bold", labelpad=10)
    ax.set_ylim(0, 115)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_xlim(-0.6, x_ticks[-1] + 0.6)

    # Grid
    ax.yaxis.grid(True, alpha=0.4, linestyle="-", linewidth=0.5, color="#CCC", zorder=0)
    ax.set_axisbelow(True)

    # Spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAA")
    ax.spines["bottom"].set_color("#AAA")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=colors["S2"], edgecolor="white", label="S2"),
        Patch(facecolor=colors["S3"], edgecolor="white", label="S3"),
        Patch(facecolor=colors["M3"], edgecolor="#1a5a75", hatch="//", label="M3"),
        Patch(facecolor=colors["M4"], edgecolor="white", label="M4"),
    ]
    ax.legend(
        handles=legend_elements,
        fontsize=18,
        loc="upper right",
        framealpha=0.95,
        edgecolor="none",
    )

    # Title
    # ax.set_title(
    #     "Multi-turn with Low-Level API (M4) Approaches Multi-turn with Human Composed APIs (M3) Performance",
    #     fontsize=20,
    #     fontweight="bold",
    #     pad=15,
    # )

    fig.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "vdm_l_comparison.png", dpi=200, bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    fig.savefig(OUTPUT_DIR / "vdm_l_comparison.pdf", bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    print(f"\nSaved: {OUTPUT_DIR}/vdm_l_comparison.png and {OUTPUT_DIR}/vdm_l_comparison.pdf")


if __name__ == "__main__":
    main()
