"""Compare visual feedback approaches: MT (text only), M (direct visual), VDM (visual diff as text)."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tyro

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# VLMs (closed source) - have all three feedback types
VLMS = [
    "google/gemini-3-pro",
    "anthropic/claude-opus-4-5",
    "openai/gpt-5.2",
    "openai/gpt-5.1",
    "openai/o1",
    "openai/o4-mini",
    "anthropic/claude-haiku-4-5-v1",
]

# LLMs (open source) - only have MT and VDM (no M/multimodal)
LLMS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "Qwen/Qwen-235b",
    "moonshotai/kimi-k2-instruct",
    "deepseek-ai/deepseek-v3.1-terminus",
]

ALL_MODELS = VLMS + LLMS

# Models included in averages but omitted from the bar plot.
PLOT_EXCLUDE = {
    "openai/gpt-5.1",
    "openai/o1",
    "openai/o4-mini",
    "anthropic/claude-haiku-4-5-v1",
    "openai/gpt-oss-20b",
    "moonshotai/kimi-k2-instruct",
}

# Tasks with NP, MT, M, and VDM+ columns - 6 tasks (excluding Cube Re-Stack which lacks L column)
TASK_COLUMNS = {
    "Cube Lift": {"NP": 3, "MT": 6, "M": 7, "VDM": 8},        # VDM at 8, VDM+ at 9
    "Cube Stack": {"NP": 12, "MT": 15, "M": 16, "VDM": 17},   # VDM at 17, VDM+ at 18
    "Spill Wipe": {"NP": 21, "MT": 24, "M": 25, "VDM": 26},   # VDM at 26, VDM+ at 27
    "Peg Insert": {"NP": 30, "MT": 33, "M": 34, "VDM": 35},   # VDM at 35, VDM+ at 36
    "Two Arm Lift": {"NP": 46, "MT": 49, "M": 50, "VDM": 51},  # VDM at 51, VDM+ at 52
    "Two Arm Handover": {"NP": 55, "MT": 58, "M": 59, "VDM": 60},  # VDM at 60, VDM+ at 61
}

# Display labels
DISPLAY_LABELS = {
    "MT": "M1 (Text Only)",
    "M": "MLVB (Direct Visual)",
    "VDM": "MLVDB (Visual Diff→Text)",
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
    if name == "deepseek-v3.1-terminus":
        return "deepseek-v3.1\n-terminus"
    return name


@dataclass
class Args:
    """CLI arguments for visual feedback comparison plot."""
    
    include_slb: bool = True
    """Include S2 (single-turn baseline) column in the visualization."""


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
        model_results[model_name] = {"NP": [], "MT": [], "M": [], "VDM": [], "is_vlm": is_vlm}
        
        for task, cols in TASK_COLUMNS.items():
            np_val = parse_cell(row.iloc[cols["NP"]])
            mt_val = parse_cell(row.iloc[cols["MT"]])
            m_val = parse_cell(row.iloc[cols["M"]]) if is_vlm else None
            vdm_val = parse_cell(row.iloc[cols["VDM"]])
            
            # For VLMs: require NP, MT, M, VDM; for LLMs: require NP, MT, VDM
            if is_vlm:
                if np_val is not None and mt_val is not None and m_val is not None and vdm_val is not None:
                    model_results[model_name]["NP"].append(np_val)
                    model_results[model_name]["MT"].append(mt_val)
                    model_results[model_name]["M"].append(m_val)
                    model_results[model_name]["VDM"].append(vdm_val)
            else:
                if np_val is not None and mt_val is not None and vdm_val is not None:
                    model_results[model_name]["NP"].append(np_val)
                    model_results[model_name]["MT"].append(mt_val)
                    model_results[model_name]["VDM"].append(vdm_val)

    # Calculate per-model statistics
    model_stats: dict[str, dict] = {}
    for model, data in model_results.items():
        is_vlm = data["is_vlm"]
        if is_vlm:
            if data["NP"] and data["MT"] and data["M"] and data["VDM"]:
                np_mean = np.mean(data["NP"])
                mt_mean = np.mean(data["MT"])
                m_mean = np.mean(data["M"])
                vdm_mean = np.mean(data["VDM"])
                model_stats[model] = {
                    "NP": np_mean,
                    "MT": mt_mean,
                    "M": m_mean,
                    "VDM": vdm_mean,
                    "MT_vs_NP": mt_mean - np_mean,
                    "M_vs_NP": m_mean - np_mean,
                    "VDM_vs_NP": vdm_mean - np_mean,
                    "is_vlm": True,
                    "n_tasks": len(data["MT"]),
                }
        else:
            if data["NP"] and data["MT"] and data["VDM"]:
                np_mean = np.mean(data["NP"])
                mt_mean = np.mean(data["MT"])
                vdm_mean = np.mean(data["VDM"])
                model_stats[model] = {
                    "NP": np_mean,
                    "MT": mt_mean,
                    "M": None,  # LLMs don't have M
                    "VDM": vdm_mean,
                    "MT_vs_NP": mt_mean - np_mean,
                    "M_vs_NP": None,
                    "VDM_vs_NP": vdm_mean - np_mean,
                    "is_vlm": False,
                    "n_tasks": len(data["MT"]),
                }

    # Aggregate statistics
    methods = ["NP", "MT", "M", "VDM"]
    all_stats = {m: [] for m in methods}
    vlm_stats = {m: [] for m in methods}
    llm_stats = {"NP": [], "MT": [], "VDM": []}
    
    for model, stats in model_stats.items():
        all_stats["NP"].append(stats["NP"])
        all_stats["MT"].append(stats["MT"])
        all_stats["VDM"].append(stats["VDM"])
        if stats["M"] is not None:
            all_stats["M"].append(stats["M"])
            vlm_stats["NP"].append(stats["NP"])
            vlm_stats["MT"].append(stats["MT"])
            vlm_stats["M"].append(stats["M"])
            vlm_stats["VDM"].append(stats["VDM"])
        else:
            llm_stats["NP"].append(stats["NP"])
            llm_stats["MT"].append(stats["MT"])
            llm_stats["VDM"].append(stats["VDM"])

    # Print summary
    print("\n" + "=" * 120)
    print("Visual Feedback Comparison: NP (S2) vs MT (M1) vs M (MLVB) vs VDM (MLVDB)")
    print("=" * 120)
    
    print("\n📊 Per-Model Results:")
    print(f"{'Model':<28} {'Type':<5} {'S2':>7} {'M1':>7} {'MLVB':>7} {'MLVDB':>7} {'M1-S2':>9} {'MLVDB-S2':>10} {'Tasks':>6}")
    print("-" * 110)
    
    # Sort by VDM performance
    sorted_models = sorted(model_stats.items(), key=lambda x: x[1]["VDM"], reverse=True)
    for model, stats in sorted_models:
        model_type = "VLM" if stats["is_vlm"] else "LLM"
        m_str = f"{stats['M']:>7.1f}" if stats["M"] is not None else "    N/A"
        print(f"{shorten_name(model):<28} {model_type:<5} {stats['NP']:>7.1f} {stats['MT']:>7.1f} {m_str} {stats['VDM']:>7.1f} {stats['MT_vs_NP']:>+9.1f} {stats['VDM_vs_NP']:>+10.1f} {stats['n_tasks']:>6}")

    print("\n📈 Averages:")
    np_avg = np.mean(all_stats["NP"])
    mt_avg = np.mean(all_stats["MT"])
    m_avg = np.mean(all_stats["M"]) if all_stats["M"] else 0
    vdm_avg = np.mean(all_stats["VDM"])
    print(f"  All Models:")
    print(f"    S2 (Single-Turn):     {np_avg:>6.1f}%")
    print(f"    M1 (Multi-Turn Text): {mt_avg:>6.1f}% ({mt_avg - np_avg:+.1f}% vs S2)")
    print(f"    MLVB (Direct Visual):  {m_avg:>6.1f}% ({m_avg - np_avg:+.1f}% vs S2, VLMs only)")
    print(f"    MLVDB (Visual→Text):   {vdm_avg:>6.1f}% ({vdm_avg - np_avg:+.1f}% vs S2)")
    print(f"\n🔑 Key Insight: From S2 baseline, M1 adds {mt_avg - np_avg:+.1f}%, MLVDB adds {vdm_avg - np_avg:+.1f}%!")

    # =========================================================================
    # SINGLE AGGREGATED PLOT: Average + Per-model comparison
    # =========================================================================
    
    # Colors (avoiding red which is reserved for Human)
    np_color = "#B8D4E3"   # Pale blue - S2 (single-turn baseline)
    mt_color = "#7FB3D5"   # Light blue - M1 (multi-turn text)
    m_color = "#F5A623"    # Orange/amber - MLVB (direct visual, often worse)
    vdm_color = "#2E86AB"  # Deep blue - MLVDB (visual diff, best)

    # Separate VLMs (have M data) and LLMs (no M data), sort each by VDM
    plot_models = [(m, s) for m, s in sorted_models if m not in PLOT_EXCLUDE]
    vlm_models = [(m, s) for m, s in plot_models if s["M"] is not None]
    llm_models = [(m, s) for m, s in plot_models if s["M"] is None]
    
    # Calculate average values (M average only for VLMs)
    np_avg = np.mean(all_stats["NP"])
    mt_avg = np.mean(all_stats["MT"])
    m_avg = np.mean(all_stats["M"]) if all_stats["M"] else 0
    vdm_avg = np.mean(all_stats["VDM"])

    # Create figure
    fig, ax = plt.subplots(figsize=(16, 6))
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")

    # Width settings based on whether S2 is included
    # VLMs: 4 bars (with S2) or 3 bars (without S2)
    # LLMs: 3 bars (with S2) or 2 bars (without S2)
    include_slb = args.include_slb
    width = 0.2 if include_slb else 0.25
    
    # Track x positions
    x_pos = 0
    x_ticks = []
    x_labels = []
    
    bar_font_size = 18
    
    # --- AVERAGE ---
    if include_slb:
        # 4 bars: S2, M1, MLVB, MLVDB
        ax.bar(x_pos - 1.5*width, np_avg, width, color=np_color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.bar(x_pos - 0.5*width, mt_avg, width, color=mt_color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.bar(x_pos + 0.5*width, m_avg, width, color=m_color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.bar(x_pos + 1.5*width, vdm_avg, width, color=vdm_color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(x_pos - 1.5*width, np_avg + 1, f"{np_avg:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
        ax.text(x_pos - 0.5*width, mt_avg + 1, f"{mt_avg:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
        ax.text(x_pos + 0.5*width, m_avg + 1, f"{m_avg:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
        ax.text(x_pos + 1.5*width, vdm_avg + 1, f"{vdm_avg:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
    else:
        # 3 bars: M1, MLVB, MLVDB
        ax.bar(x_pos - width, mt_avg, width, color=mt_color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.bar(x_pos, m_avg, width, color=m_color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.bar(x_pos + width, vdm_avg, width, color=vdm_color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(x_pos - width, mt_avg + 1, f"{mt_avg:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
        ax.text(x_pos, m_avg + 1, f"{m_avg:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
        ax.text(x_pos + width, vdm_avg + 1, f"{vdm_avg:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
    x_ticks.append(x_pos)
    x_labels.append("Average")
    x_pos += 1
    
    # Separator after Average
    ax.axvline(x=x_pos - 0.5, color="#AAA", linestyle="--", linewidth=1, alpha=0.7, zorder=2)
    
    # --- VLMs ---
    for model, stats in vlm_models:
        if include_slb:
            # 4 bars: S2, M1, MLVB, MLVDB
            ax.bar(x_pos - 1.5*width, stats["NP"], width, color=np_color, edgecolor="white", linewidth=1.2, zorder=3)
            ax.bar(x_pos - 0.5*width, stats["MT"], width, color=mt_color, edgecolor="white", linewidth=1.2, zorder=3)
            ax.bar(x_pos + 0.5*width, stats["M"], width, color=m_color, edgecolor="white", linewidth=1.2, zorder=3)
            ax.bar(x_pos + 1.5*width, stats["VDM"], width, color=vdm_color, edgecolor="white", linewidth=1.2, zorder=3)
            ax.text(x_pos - 1.5*width, stats["NP"] + 1, f"{stats['NP']:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
            ax.text(x_pos - 0.5*width, stats["MT"] + 1, f"{stats['MT']:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
            ax.text(x_pos + 0.5*width, stats["M"] + 1, f"{stats['M']:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
            ax.text(x_pos + 1.5*width, stats["VDM"] + 1, f"{stats['VDM']:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
        else:
            # 3 bars: M1, MLVB, MLVDB
            ax.bar(x_pos - width, stats["MT"], width, color=mt_color, edgecolor="white", linewidth=1.2, zorder=3)
            ax.bar(x_pos, stats["M"], width, color=m_color, edgecolor="white", linewidth=1.2, zorder=3)
            ax.bar(x_pos + width, stats["VDM"], width, color=vdm_color, edgecolor="white", linewidth=1.2, zorder=3)
            ax.text(x_pos - width, stats["MT"] + 1, f"{stats['MT']:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
            ax.text(x_pos, stats["M"] + 1, f"{stats['M']:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
            ax.text(x_pos + width, stats["VDM"] + 1, f"{stats['VDM']:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
        x_ticks.append(x_pos)
        x_labels.append(shorten_name(model))
        x_pos += 1
    
    # Separator between VLMs and LLMs
    if llm_models:
        separator_x = x_pos - 0.5
        ax.axvline(x=separator_x, color="#999", linestyle="--", linewidth=1.5, alpha=0.6, zorder=2)
        y_label = max(vdm_avg, max(s["VDM"] for _, s in vlm_models + llm_models)) + 8
        ax.text(separator_x - 0.1, y_label, "← VLMs", fontsize=20, color="#666", ha="right", va="bottom")
        ax.text(separator_x + 0.1, y_label, "LLMs →", fontsize=20, color="#666", ha="left", va="bottom")
    
    # --- LLMs (no MLVB) ---
    width_llm = 0.25 if include_slb else 0.3
    for model, stats in llm_models:
        if include_slb:
            # 3 bars: S2, M1, MLVDB
            ax.bar(x_pos - width_llm, stats["NP"], width_llm, color=np_color, edgecolor="white", linewidth=1.2, zorder=3)
            ax.bar(x_pos, stats["MT"], width_llm, color=mt_color, edgecolor="white", linewidth=1.2, zorder=3)
            ax.bar(x_pos + width_llm, stats["VDM"], width_llm, color=vdm_color, edgecolor="white", linewidth=1.2, zorder=3)
            ax.text(x_pos - width_llm, stats["NP"] + 1, f"{stats['NP']:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
            ax.text(x_pos, stats["MT"] + 1, f"{stats['MT']:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
            ax.text(x_pos + width_llm, stats["VDM"] + 1, f"{stats['VDM']:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
        else:
            # 2 bars: M1, MLVDB
            ax.bar(x_pos - width_llm/2, stats["MT"], width_llm, color=mt_color, edgecolor="white", linewidth=1.2, zorder=3)
            ax.bar(x_pos + width_llm/2, stats["VDM"], width_llm, color=vdm_color, edgecolor="white", linewidth=1.2, zorder=3)
            ax.text(x_pos - width_llm/2, stats["MT"] + 1, f"{stats['MT']:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
            ax.text(x_pos + width_llm/2, stats["VDM"] + 1, f"{stats['VDM']:.0f}", ha="center", va="bottom", fontsize=bar_font_size, fontweight="bold", color="#333")
        x_ticks.append(x_pos)
        x_labels.append(shorten_name(model))
        x_pos += 1
    
    # Create legend manually
    from matplotlib.patches import Patch
    if include_slb:
        legend_elements = [
            Patch(facecolor=np_color, edgecolor="white", label="S2"),
            Patch(facecolor=mt_color, edgecolor="white", label="M1"),
            Patch(facecolor=m_color, edgecolor="white", label="M2"),
            Patch(facecolor=vdm_color, edgecolor="white", label="M3"),
        ]
    else:
        legend_elements = [
            Patch(facecolor=mt_color, edgecolor="white", label="M1"),
            Patch(facecolor=m_color, edgecolor="white", label="M2"),
            Patch(facecolor=vdm_color, edgecolor="white", label="M3"),
        ]
    ax.legend(handles=legend_elements, fontsize=20, loc="upper right", framealpha=0.95, edgecolor="none",
              title="Feedback Type", title_fontsize=20, ncol=2)

    # Styling
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, fontsize=20, fontweight="bold", rotation=15, ha="center")
    ax.set_ylabel("Task Success Rate (%)", fontsize=20, fontweight="bold", labelpad=10)
    all_vdm_vals = [vdm_avg] + [s["VDM"] for _, s in vlm_models + llm_models]
    ax.set_ylim(0, max(all_vdm_vals) + 20)
    ax.tick_params(axis="y", labelsize=18)
    ax.set_xlim(-0.6, x_pos - 0.4)
    
    # Grid and spines
    ax.yaxis.grid(True, alpha=0.4, linestyle="-", linewidth=0.5, color="#CCC", zorder=1)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#AAA")
    ax.spines["bottom"].set_color("#AAA")
    
    # ax.set_title("Direct Visual Hurts, Visual Diff as Text Helps", 
    #              fontsize=24, fontweight="bold", pad=15)

    fig.tight_layout(pad=0.5)
    fig.savefig(OUTPUT_DIR / "visual_feedback_comparison.png", dpi=200, bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    fig.savefig(OUTPUT_DIR / "visual_feedback_comparison.pdf", bbox_inches="tight", pad_inches=0.1, facecolor="#FAFAFA")
    plt.close(fig)

    print(f"\nSaved plot to {OUTPUT_DIR}/visual_feedback_comparison.png/pdf")


if __name__ == "__main__":
    main(tyro.cli(Args))

