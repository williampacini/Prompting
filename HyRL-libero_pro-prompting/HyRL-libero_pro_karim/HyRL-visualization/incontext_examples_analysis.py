"""Analyze the impact of in-context examples on model performance."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tyro
from matplotlib.patches import Patch

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# All models
VLMS = [
    "google/gemini-3-pro",
    "anthropic/claude-opus-4-5",
    "openai/gpt-5.2",
    "openai/gpt-5.1",
    "openai/o1",
    "openai/o4-mini",
    "anthropic/claude-haiku-4-5-v1",
]

LLMS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "Qwen/Qwen-235b",
    "moonshotai/kimi-k2-instruct",
    "deepseek-ai/deepseek-v3.1-terminus",
]

ALL_MODELS = VLMS + LLMS

# Tasks with both L (with examples) and L/NE (without examples) - 6 tasks total
# This isolates the effect of in-context examples at the same abstraction level
TASK_COLUMNS = {
    "Cube Lift": {"L": 4, "L/NE": 5},
    "Cube Stack": {"L": 13, "L/NE": 14},
    "Spill Wipe": {"L": 22, "L/NE": 23},
    "Peg Insert": {"L": 31, "L/NE": 32},
    "Two Arm Lift": {"L": 47, "L/NE": 48},
    "Two Arm Handover": {"L": 56, "L/NE": 57},
}


def parse_cell(cell: str) -> float | None:
    """Extract task completion (3rd value) from cell."""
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
    name = name.replace("-instruct", "").replace("-terminus", "")
    return name


@dataclass
class Args:
    """CLI arguments."""
    pass


def main(args: Args) -> None:
    df = pd.read_csv("raw_data/eval_matrix_cvs_human_row.csv", header=None)

    # Store per-model results
    model_results: dict[str, dict[str, list[float]]] = {}
    
    for _, row in df.iloc[3:18].iterrows():
        model_name = row.iloc[0]
        if pd.isna(model_name) or str(model_name).strip() == "":
            continue
        if model_name not in ALL_MODELS:
            continue

        is_vlm = model_name in VLMS
        model_results[model_name] = {"L": [], "L/NE": [], "is_vlm": is_vlm}
        
        for task, cols in TASK_COLUMNS.items():
            l_val = parse_cell(row.iloc[cols["L"]])
            lne_val = parse_cell(row.iloc[cols["L/NE"]])
            
            if l_val is not None and lne_val is not None:
                model_results[model_name]["L"].append(l_val)
                model_results[model_name]["L/NE"].append(lne_val)

    # Calculate per-model statistics
    model_stats: dict[str, dict] = {}
    for model, data in model_results.items():
        if data["L"] and data["L/NE"]:
            l_mean = np.mean(data["L"])
            lne_mean = np.mean(data["L/NE"])
            # Frame as improvement: how much does adding examples help?
            improvement = l_mean - lne_mean
            rel_improvement = (l_mean / lne_mean - 1) * 100 if lne_mean > 0 else float('inf')
            model_stats[model] = {
                "L": l_mean,
                "L/NE": lne_mean,
                "improvement": improvement,
                "rel_improvement": rel_improvement,
                "is_vlm": data["is_vlm"],
                "n_tasks": len(data["L"]),
            }

    # Aggregate statistics
    all_l = [s["L"] for s in model_stats.values()]
    all_lne = [s["L/NE"] for s in model_stats.values()]
    
    # Print summary
    print("\n" + "=" * 100)
    print("In-Context Examples Analysis: S3 (with examples) vs S4 (without examples)")
    print("=" * 100)
    
    print("\n📊 Per-Model Results:")
    print(f"{'Model':<30} {'Type':<5} {'S4':>10} {'S3':>10} {'Gain':>10} {'Rel.Gain':>10} {'Tasks':>6}")
    print("-" * 90)
    
    # Sort by improvement (biggest gain first)
    sorted_models = sorted(model_stats.items(), key=lambda x: x[1]["improvement"], reverse=True)
    for model, stats in sorted_models:
        model_type = "VLM" if stats["is_vlm"] else "LLM"
        rel_str = f"+{stats['rel_improvement']:.0f}%" if stats['rel_improvement'] < 1000 else "+∞"
        print(f"{shorten_name(model):<30} {model_type:<5} {stats['L/NE']:>10.1f} {stats['L']:>10.1f} {stats['improvement']:>+10.1f} {rel_str:>10} {stats['n_tasks']:>6}")

    l_avg = np.mean(all_l)
    lne_avg = np.mean(all_lne)
    avg_improvement = l_avg - lne_avg
    avg_rel_improvement = (l_avg / lne_avg - 1) * 100 if lne_avg > 0 else 0
    
    print(f"\n📈 Averages:")
    print(f"  Without Examples (S4):            {lne_avg:.1f}%")
    print(f"  With In-Context Examples (S3):    {l_avg:.1f}%")
    print(f"  Absolute Improvement:              +{avg_improvement:.1f}%")
    print(f"  Relative Improvement:              +{avg_rel_improvement:.0f}%")
    print(f"\n🔑 Key Insight: Adding in-context examples improves performance by {avg_rel_improvement:.0f}%!")

    # =========================================================================
    # PLOT: Grouped bar chart - Average + Per-model
    # =========================================================================
    
    # Colors - baseline (without) is lighter, improved (with) is stronger
    lne_color = "#B8D4E3"  # Light blue - baseline without examples (S4)
    l_color = "#2E86AB"    # Deep blue - improved with examples (S3)
    
    # Separate VLMs and LLMs, sort by improvement
    vlm_models = [(m, s) for m, s in sorted_models if s["is_vlm"]]
    llm_models = [(m, s) for m, s in sorted_models if not s["is_vlm"]]

    # Create figure
    fig, ax = plt.subplots(figsize=(16, 6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    width = 0.35
    x_pos = 0
    x_ticks = []
    x_labels = []
    
    # --- AVERAGE ---
    # Baseline (without examples) first, then improved (with examples)
    ax.bar(x_pos - width/2, lne_avg, width, color=lne_color, edgecolor="white", linewidth=1.2, zorder=3)
    ax.bar(x_pos + width/2, l_avg, width, color=l_color, edgecolor="white", linewidth=1.2, zorder=3)
    ax.text(x_pos - width/2, lne_avg + 1, f"{lne_avg:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#333")
    ax.text(x_pos + width/2, l_avg + 1, f"{l_avg:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#333")
    x_ticks.append(x_pos)
    x_labels.append("Average")
    x_pos += 1
    
    # Separator after Average
    ax.axvline(x=x_pos - 0.5, color="#AAA", linestyle="--", linewidth=1, alpha=0.7, zorder=2)
    
    # --- VLMs ---
    for model, stats in vlm_models:
        ax.bar(x_pos - width/2, stats["L/NE"], width, color=lne_color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.bar(x_pos + width/2, stats["L"], width, color=l_color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(x_pos - width/2, stats["L/NE"] + 1, f"{stats['L/NE']:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#333")
        ax.text(x_pos + width/2, stats["L"] + 1, f"{stats['L']:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#333")
        x_ticks.append(x_pos)
        x_labels.append(shorten_name(model))
        x_pos += 1
    
    # Separator between VLMs and LLMs
    if llm_models:
        separator_x = x_pos - 0.5
        ax.axvline(x=separator_x, color="#999", linestyle="--", linewidth=1.5, alpha=0.6, zorder=2)
        y_label = max(l_avg, max(s["L"] for _, s in vlm_models + llm_models)) + 8
        ax.text(separator_x - 0.1, y_label, "← Closed Source", fontsize=9, color="#666", ha="right", va="bottom")
        ax.text(separator_x + 0.1, y_label, "Open Source →", fontsize=9, color="#666", ha="left", va="bottom")
    
    # --- LLMs ---
    for model, stats in llm_models:
        ax.bar(x_pos - width/2, stats["L/NE"], width, color=lne_color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.bar(x_pos + width/2, stats["L"], width, color=l_color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(x_pos - width/2, stats["L/NE"] + 1, f"{stats['L/NE']:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#333")
        ax.text(x_pos + width/2, stats["L"] + 1, f"{stats['L']:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#333")
        x_ticks.append(x_pos)
        x_labels.append(shorten_name(model))
        x_pos += 1
    
    # Legend
    legend_elements = [
        Patch(facecolor=lne_color, edgecolor="white", label="S4 (Without Examples)"),
        Patch(facecolor=l_color, edgecolor="white", label="S3 (With In-Context Examples)"),
    ]
    ax.legend(handles=legend_elements, fontsize=10, loc="upper right", framealpha=0.95, edgecolor="none")

    # Styling
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, fontsize=9, fontweight="bold", rotation=35, ha="right")
    ax.set_ylabel("Task Success Rate (%)", fontsize=13, fontweight="bold", labelpad=10)
    all_vals = [l_avg, lne_avg] + [s["L"] for _, s in sorted_models] + [s["L/NE"] for _, s in sorted_models]
    ax.set_ylim(0, max(all_vals) + 15)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_xlim(-0.6, x_pos - 0.4)
    
    # Grid and spines
    ax.yaxis.grid(True, alpha=0.4, linestyle="-", linewidth=0.5, color="#CCC", zorder=1)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAA")
    ax.spines["bottom"].set_color("#AAA")
    
    ax.set_title(f"In-Context Examples Boost Performance by +{avg_rel_improvement:.0f}%", 
                 fontsize=14, fontweight="bold", pad=15)

    fig.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "incontext_examples_comparison.png", dpi=200, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    fig.savefig(OUTPUT_DIR / "incontext_examples_comparison.pdf", bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig)

    print(f"\n✅ Saved plot to {OUTPUT_DIR}/incontext_examples_comparison.png/pdf")

    # =========================================================================
    # PLOT 2: Per-Task Improvement Analysis
    # Which task benefits most from in-context examples?
    # =========================================================================
    
    # Collect per-task data across all models
    task_data: dict[str, dict[str, list[float]]] = {task: {"L": [], "L/NE": []} for task in TASK_COLUMNS}
    
    for _, row in df.iloc[3:18].iterrows():
        model_name = row.iloc[0]
        if pd.isna(model_name) or str(model_name).strip() == "":
            continue
        if model_name not in ALL_MODELS:
            continue
        
        for task, cols in TASK_COLUMNS.items():
            l_val = parse_cell(row.iloc[cols["L"]])
            lne_val = parse_cell(row.iloc[cols["L/NE"]])
            
            if l_val is not None and lne_val is not None:
                task_data[task]["L"].append(l_val)
                task_data[task]["L/NE"].append(lne_val)
    
    # Calculate per-task statistics
    task_stats: dict[str, dict] = {}
    for task, data in task_data.items():
        if data["L"] and data["L/NE"]:
            l_mean = np.mean(data["L"])
            lne_mean = np.mean(data["L/NE"])
            improvement = l_mean - lne_mean
            rel_improvement = (l_mean / lne_mean - 1) * 100 if lne_mean > 0 else float('inf')
            task_stats[task] = {
                "L": l_mean,
                "L/NE": lne_mean,
                "improvement": improvement,
                "rel_improvement": rel_improvement,
                "n_models": len(data["L"]),
                "l_std": np.std(data["L"]),
                "lne_std": np.std(data["L/NE"]),
            }
    
    # Print per-task summary
    print("\n" + "=" * 100)
    print("Per-Task In-Context Examples Analysis")
    print("=" * 100)
    
    print(f"\n📊 Per-Task Results (sorted by improvement):")
    print(f"{'Task':<20} {'S4 (no ex.)':>12} {'S3 (ex.)':>12} {'Gain':>10} {'Rel.Gain':>10} {'Models':>8}")
    print("-" * 75)
    
    # Sort by improvement (biggest gain first)
    sorted_tasks = sorted(task_stats.items(), key=lambda x: x[1]["improvement"], reverse=True)
    for task, stats in sorted_tasks:
        rel_str = f"+{stats['rel_improvement']:.0f}%" if stats['rel_improvement'] < 1000 else "+∞"
        print(f"{task:<20} {stats['L/NE']:>12.1f} {stats['L']:>12.1f} {stats['improvement']:>+10.1f} {rel_str:>10} {stats['n_models']:>8}")
    
    # Create per-task plot with grouped bars and improvement annotations
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    
    # Sort tasks by improvement for the plot
    tasks_sorted = [t[0] for t in sorted_tasks]
    improvements = [task_stats[t]["improvement"] for t in tasks_sorted]
    l_means = [task_stats[t]["L"] for t in tasks_sorted]
    lne_means = [task_stats[t]["L/NE"] for t in tasks_sorted]
    rel_improvements = [task_stats[t]["rel_improvement"] for t in tasks_sorted]
    
    # Colors - baseline (without) is lighter, improved (with) is stronger
    lne_color = "#B8D4E3"  # Light blue - baseline without examples (S4)
    l_color = "#2E86AB"    # Deep blue - improved with examples (S3)
    imp_color = "#E8743B"  # Orange - improvement indicator
    
    x = np.arange(len(tasks_sorted))
    width = 0.35
    
    # Plot grouped bars: S4 (without examples) and S3 (with examples)
    bars_lne = ax.bar(x - width/2, lne_means, width, color=lne_color, edgecolor="white", linewidth=1.2, zorder=3, label="S4 (Without Examples)")
    bars_l = ax.bar(x + width/2, l_means, width, color=l_color, edgecolor="white", linewidth=1.2, zorder=3, label="S3 (With In-Context Examples)")
    
    # Add value labels on bars
    for bar in bars_lne:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 1, f"{height:.0f}", 
                ha="center", va="bottom", fontsize=9, fontweight="bold", color="#555")
    
    for bar in bars_l:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 1, f"{height:.0f}", 
                ha="center", va="bottom", fontsize=9, fontweight="bold", color="#333")
    
    # Add improvement annotations on top (bracket + delta)
    for i, (lne, l_val, imp, rel) in enumerate(zip(lne_means, l_means, improvements, rel_improvements)):
        # Position for improvement annotation
        max_height = max(lne, l_val)
        bracket_y = max_height + 8
        
        # Draw improvement bracket/bar
        bracket_left = i - width/2
        bracket_right = i + width/2
        bracket_mid = i
        
        # Horizontal line connecting the two bars
        ax.plot([bracket_left, bracket_right], [bracket_y, bracket_y], 
                color=imp_color, linewidth=2, zorder=4)
        # Small vertical ticks at ends
        ax.plot([bracket_left, bracket_left], [bracket_y - 1.5, bracket_y], 
                color=imp_color, linewidth=2, zorder=4)
        ax.plot([bracket_right, bracket_right], [bracket_y - 1.5, bracket_y], 
                color=imp_color, linewidth=2, zorder=4)
        
        # Improvement text above bracket
        rel_str = f"+{rel:.0f}%" if rel < 1000 else "+∞"
        ax.text(bracket_mid, bracket_y + 1.5, f"+{imp:.1f} ({rel_str})", 
                ha="center", va="bottom", fontsize=9, fontweight="bold", color=imp_color)
    
    # Legend
    legend_elements = [
        Patch(facecolor=lne_color, edgecolor="white", label="S4 (Without Examples)"),
        Patch(facecolor=l_color, edgecolor="white", label="S3 (With In-Context Examples)"),
    ]
    ax.legend(handles=legend_elements, fontsize=10, loc="upper right", framealpha=0.95, edgecolor="none")
    
    # Styling
    ax.set_xticks(x)
    ax.set_xticklabels(tasks_sorted, fontsize=11, fontweight="bold")
    ax.set_ylabel("Task Success Rate (%)", fontsize=12, fontweight="bold", labelpad=10)
    
    all_vals = l_means + lne_means
    max_val = max(all_vals) if all_vals else 50
    ax.set_ylim(0, max_val + 25)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_xlim(-0.6, len(tasks_sorted) - 0.4)
    
    # Grid and spines
    ax.yaxis.grid(True, alpha=0.4, linestyle="-", linewidth=0.5, color="#CCC", zorder=1)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAA")
    ax.spines["bottom"].set_color("#AAA")
    
    # Title with insight
    best_task = sorted_tasks[0][0] if sorted_tasks else "N/A"
    best_gain = sorted_tasks[0][1]["improvement"] if sorted_tasks else 0
    ax.set_title(f"Per-Task Benefit from In-Context Examples\n\"{best_task}\" gains the most (+{best_gain:.1f}%)", 
                 fontsize=13, fontweight="bold", pad=15)
    
    fig.tight_layout(pad=0.8)
    fig.savefig(OUTPUT_DIR / "incontext_per_task_improvement.png", dpi=200, bbox_inches="tight", pad_inches=0.1, facecolor="white")
    fig.savefig(OUTPUT_DIR / "incontext_per_task_improvement.pdf", bbox_inches="tight", pad_inches=0.1, facecolor="white")
    plt.close(fig)
    
    print(f"\n✅ Saved per-task plot to {OUTPUT_DIR}/incontext_per_task_improvement.png/pdf")
    print(f"\n🔑 Key Finding: \"{best_task}\" benefits most from in-context examples with +{best_gain:.1f}% improvement!")


if __name__ == "__main__":
    main(tyro.cli(Args))

