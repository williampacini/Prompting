"""Show how multi-turn interaction (stdout/stderr feedback) improves performance over single-turn."""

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
    "Qwen/Qwen-235b",
    "moonshotai/kimi-k2-instruct",
    "deepseek-ai/deepseek-v3.1-terminus",
]

# Tasks with both NP and MT columns - 6 tasks total (excluding Cube Re-Stack which lacks L column)
# Column indices for NP and MT for each task
TASK_COLUMNS = {
    "Cube Lift": {"NP": 3, "MT": 6},
    "Cube Stack": {"NP": 12, "MT": 15},
    "Spill Wipe": {"NP": 21, "MT": 24},
    "Peg Insert": {"NP": 30, "MT": 33},
    "Two Arm Lift": {"NP": 46, "MT": 49},
    "Two Arm Handover": {"NP": 55, "MT": 58},
}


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


def shorten_name(name: str) -> str:
    """Shorten model names for display."""
    name = name.replace("google/", "").replace("anthropic/", "").replace("openai/", "")
    name = name.replace("Qwen/", "").replace("moonshotai/", "").replace("deepseek-ai/", "")
    return name


def main() -> None:
    df = pd.read_csv("raw_data/eval_matrix_cvs_human_row.csv", header=None)

    # Store per-model results
    model_results: dict[str, dict[str, list[float]]] = {}
    
    for _, row in df.iloc[3:18].iterrows():
        model_name = row.iloc[0]
        if pd.isna(model_name) or str(model_name).strip() == "":
            continue
        if model_name not in CLOSED_SOURCE and model_name not in OPEN_SOURCE:
            continue

        model_results[model_name] = {"NP": [], "MT": []}
        
        for task, cols in TASK_COLUMNS.items():
            np_val = parse_cell(row.iloc[cols["NP"]])
            mt_val = parse_cell(row.iloc[cols["MT"]])
            
            # Only include if both NP and MT have valid data
            if np_val is not None and mt_val is not None:
                model_results[model_name]["NP"].append(np_val)
                model_results[model_name]["MT"].append(mt_val)

    # Calculate per-model statistics
    model_stats: dict[str, dict] = {}
    for model, data in model_results.items():
        if data["NP"] and data["MT"]:
            np_mean = np.mean(data["NP"])
            mt_mean = np.mean(data["MT"])
            improvement = mt_mean - np_mean
            improvement_pct = (mt_mean / np_mean - 1) * 100 if np_mean > 0 else 0
            model_stats[model] = {
                "NP": np_mean,
                "MT": mt_mean,
                "improvement": improvement,
                "improvement_pct": improvement_pct,
                "n_tasks": len(data["NP"]),
            }

    # Group statistics
    group_stats = {"Closed Source": {"NP": [], "MT": []}, "Open Source": {"NP": [], "MT": []}}
    for model, stats in model_stats.items():
        group = "Closed Source" if model in CLOSED_SOURCE else "Open Source"
        group_stats[group]["NP"].append(stats["NP"])
        group_stats[group]["MT"].append(stats["MT"])

    # Print summary
    print("\n" + "=" * 90)
    print("Multi-Turn Improvement Analysis: NP (Single-Turn) vs MT (Multi-Turn with Feedback)")
    print("=" * 90)
    
    print("\n📊 Per-Model Results:")
    print(f"{'Model':<35} {'NP':>8} {'MT':>8} {'Δ':>8} {'Δ%':>8} {'Tasks':>6}")
    print("-" * 80)
    
    # Sort by improvement
    sorted_models = sorted(model_stats.items(), key=lambda x: x[1]["improvement"], reverse=True)
    for model, stats in sorted_models:
        group_marker = "🔒" if model in CLOSED_SOURCE else "🔓"
        print(f"{group_marker} {shorten_name(model):<32} {stats['NP']:>8.1f} {stats['MT']:>8.1f} {stats['improvement']:>+8.1f} {stats['improvement_pct']:>+7.1f}% {stats['n_tasks']:>6}")

    print("\n📈 Group Averages:")
    for group in ["Closed Source", "Open Source"]:
        np_avg = np.mean(group_stats[group]["NP"])
        mt_avg = np.mean(group_stats[group]["MT"])
        imp = mt_avg - np_avg
        print(f"  {group}: NP={np_avg:.1f}% → MT={mt_avg:.1f}% (Δ={imp:+.1f}%)")

    # =========================================================================
    # PLOT 1: Group comparison - NP vs MT
    # =========================================================================
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")

    groups = ["Closed Source", "Open Source"]
    x = np.arange(len(groups))
    width = 0.35

    np_means = [np.mean(group_stats[g]["NP"]) for g in groups]
    mt_means = [np.mean(group_stats[g]["MT"]) for g in groups]
    np_stds = [np.std(group_stats[g]["NP"], ddof=1) / np.sqrt(len(group_stats[g]["NP"])) for g in groups]
    mt_stds = [np.std(group_stats[g]["MT"], ddof=1) / np.sqrt(len(group_stats[g]["MT"])) for g in groups]

    # Colors
    np_color = "#E85D75"  # Coral - single turn
    mt_color = "#4A90D9"  # Blue - multi turn

    bars_np = ax.bar(x - width/2, np_means, width, label="S2 (Single-Turn)", color=np_color, 
                     edgecolor="white", linewidth=1.5, yerr=np_stds, capsize=4, 
                     error_kw={"elinewidth": 1.5, "capthick": 1.5, "color": "#333"}, zorder=3)
    bars_mt = ax.bar(x + width/2, mt_means, width, label="M1 (Multi-Turn)", color=mt_color,
                     edgecolor="white", linewidth=1.5, yerr=mt_stds, capsize=4,
                     error_kw={"elinewidth": 1.5, "capthick": 1.5, "color": "#333"}, zorder=3)

    # Add improvement arrows and labels
    for i in range(len(groups)):
        improvement = mt_means[i] - np_means[i]
        mid_x = x[i]
        # Arrow from NP to MT
        ax.annotate(
            "", xy=(mid_x + width/2 - 0.05, mt_means[i] - 2),
            xytext=(mid_x - width/2 + 0.05, np_means[i] + 2),
            arrowprops=dict(arrowstyle="->", color="#2ECC71", lw=2.5, connectionstyle="arc3,rad=0.2"),
            zorder=4,
        )
        # Improvement label
        ax.text(mid_x, max(np_means[i], mt_means[i]) + 8, f"+{improvement:.1f}%",
                ha="center", va="bottom", fontsize=12, fontweight="bold", color="#27AE60")

    # Value labels
    for bar, sem in zip(bars_np, np_stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + sem + 1,
                f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#333")
    for bar, sem in zip(bars_mt, mt_stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + sem + 1,
                f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#333")

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=13, fontweight="bold")
    ax.set_ylabel("Task Success Rate (%)", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_ylim(0, max(mt_means) + 25)
    ax.tick_params(axis="y", labelsize=11)
    ax.legend(fontsize=10, loc="upper right", framealpha=0.95, edgecolor="none")
    ax.yaxis.grid(True, alpha=0.4, linestyle="-", linewidth=0.5, color="#CCC", zorder=1)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAA")
    ax.spines["bottom"].set_color("#AAA")
    ax.set_title("Environment Feedback Improves Performance", fontsize=13, fontweight="bold", pad=15)

    fig.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "multiturn_group_comparison.png", dpi=200, bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    fig.savefig(OUTPUT_DIR / "multiturn_group_comparison.pdf", bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    plt.close(fig)

    # =========================================================================
    # PLOT 2: Per-model improvement (sorted by improvement)
    # =========================================================================
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    fig2.patch.set_facecolor("#FAFAFA")
    ax2.set_facecolor("#FAFAFA")

    # Sort models by improvement
    models_sorted = [m for m, _ in sorted_models]
    improvements = [model_stats[m]["improvement"] for m in models_sorted]
    
    # Color by group
    colors = ["#4A90D9" if m in CLOSED_SOURCE else "#FF9F43" for m in models_sorted]
    
    y = np.arange(len(models_sorted))
    bars = ax2.barh(y, improvements, color=colors, edgecolor="white", linewidth=1.5, height=0.7, zorder=3)

    # Add value labels
    for i, (bar, imp) in enumerate(zip(bars, improvements)):
        label_x = bar.get_width() + 0.5 if imp >= 0 else bar.get_width() - 0.5
        ha = "left" if imp >= 0 else "right"
        ax2.text(label_x, bar.get_y() + bar.get_height()/2, f"{imp:+.1f}%",
                ha=ha, va="center", fontsize=10, fontweight="bold", color="#333")

    # Zero line
    ax2.axvline(x=0, color="#333", linewidth=1, zorder=2)

    ax2.set_yticks(y)
    ax2.set_yticklabels([shorten_name(m) for m in models_sorted], fontsize=10, fontweight="bold")
    ax2.set_xlabel("Improvement (M1 - S2) in Success Rate (%)", fontsize=13, fontweight="bold", labelpad=10)
    ax2.tick_params(axis="x", labelsize=11)
    ax2.xaxis.grid(True, alpha=0.4, linestyle="-", linewidth=0.5, color="#CCC", zorder=1)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#AAA")
    ax2.spines["bottom"].set_color("#AAA")

    # Custom legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#4A90D9", edgecolor="white", label="Closed Source"),
        Patch(facecolor="#FF9F43", edgecolor="white", label="Open Source"),
    ]
    ax2.legend(handles=legend_elements, loc="lower right", fontsize=10, framealpha=0.95, edgecolor="none")

    ax2.set_title("Per-Model Improvement from Multi-Turn Interaction", fontsize=13, fontweight="bold", pad=15)
    ax2.invert_yaxis()  # Best at top

    fig2.tight_layout(pad=0.5)
    fig2.savefig(OUTPUT_DIR / "multiturn_per_model.png", dpi=200, bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    fig2.savefig(OUTPUT_DIR / "multiturn_per_model.pdf", bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    plt.close(fig2)

    # =========================================================================
    # PLOT 3: Before/After comparison (paired)
    # =========================================================================
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    fig3.patch.set_facecolor("#FAFAFA")
    ax3.set_facecolor("#FAFAFA")

    x3 = np.arange(len(models_sorted))
    width3 = 0.35

    np_vals = [model_stats[m]["NP"] for m in models_sorted]
    mt_vals = [model_stats[m]["MT"] for m in models_sorted]

    bars_np3 = ax3.bar(x3 - width3/2, np_vals, width3, label="S2 (Single-Turn)", color="#E85D75",
                       edgecolor="white", linewidth=1, zorder=3)
    bars_mt3 = ax3.bar(x3 + width3/2, mt_vals, width3, label="M1 (Multi-Turn)", color="#4A90D9",
                       edgecolor="white", linewidth=1, zorder=3)

    ax3.set_xticks(x3)
    ax3.set_xticklabels([shorten_name(m) for m in models_sorted], fontsize=9, fontweight="bold", rotation=45, ha="right")
    ax3.set_ylabel("Task Success Rate (%)", fontsize=13, fontweight="bold", labelpad=10)
    ax3.set_ylim(0, 100)
    ax3.tick_params(axis="y", labelsize=11)
    ax3.legend(fontsize=10, loc="upper right", framealpha=0.95, edgecolor="none")
    ax3.yaxis.grid(True, alpha=0.4, linestyle="-", linewidth=0.5, color="#CCC", zorder=1)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_color("#AAA")
    ax3.spines["bottom"].set_color("#AAA")
    ax3.set_title("Single-Turn vs Multi-Turn Performance by Model", fontsize=13, fontweight="bold", pad=15)

    fig3.tight_layout(pad=0.5)
    fig3.savefig(OUTPUT_DIR / "multiturn_before_after.png", dpi=200, bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    fig3.savefig(OUTPUT_DIR / "multiturn_before_after.pdf", bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    plt.close(fig3)

    print(f"\nSaved plots to {OUTPUT_DIR}/:")
    print("  - multiturn_group_comparison.png/pdf (Group averages)")
    print("  - multiturn_per_model.png/pdf (Per-model improvement ranking)")
    print("  - multiturn_before_after.png/pdf (Side-by-side comparison)")


if __name__ == "__main__":
    main()

