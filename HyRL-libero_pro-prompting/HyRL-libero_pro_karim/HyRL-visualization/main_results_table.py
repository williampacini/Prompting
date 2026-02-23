"""Generate main results table/heatmap showing all metrics: compilation, reward, and success."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Task structure: name -> {condition: column_index}
# CSV structure: Model, Type, then 8 columns per task (P, NP, L, L/NE, MT, M, VDM+, Notes)
TASKS = {
    "Cube Lift": {"P": 2, "NP": 3, "L": 4, "L/NE": 5, "MT": 6, "M": 7, "VDM+": 8},
    "Cube Stack": {"P": 10, "NP": 11, "L": 12, "L/NE": 13, "MT": 14, "M": 15, "VDM+": 16},
    "Spill Wipe": {"P": 18, "NP": 19, "L": 20, "L/NE": 21, "MT": 22, "M": 23, "VDM+": 24},
    "Peg Insert": {"P": 26, "NP": 27, "L": 28, "L/NE": 29, "MT": 30, "M": 31, "VDM+": 32},
    "Cube Re-Stack": {"P": 34, "NP": 35, "L": 36, "L/NE": 37, "MT": 38, "M": 39, "VDM+": 40},
    "Two Arm Lift": {"P": 42, "NP": 43, "L": 44, "L/NE": 45, "MT": 46, "M": 47, "VDM+": 48},
    "Two Arm Handover": {"P": 50, "NP": 51, "L": 52, "L/NE": 53, "MT": 54, "M": 55, "VDM+": 56},
}

# Short task names for display
TASK_SHORT = {
    "Cube Lift": "Lift",
    "Cube Stack": "Stack", 
    "Spill Wipe": "Wipe",
    "Peg Insert": "Peg",
    "Cube Re-Stack": "Re-Stack",
    "Two Arm Lift": "2-Lift",
    "Two Arm Handover": "2-Hand",
}

CONDITIONS = ["P", "NP", "L", "L/NE", "MT", "M", "VDM+"]
COND_SHORT = {"P": "S1", "NP": "S2", "L": "S3", "L/NE": "S4", "MT": "M1", "M": "M2", "VDM+": "M3"}

MODEL_ORDER = [
    "Human",
    "google/gemini-3-pro",
    "anthropic/claude-opus-4-5",
    "openai/gpt-5.2",
    "openai/gpt-5.1",
    "openai/o1",
    "openai/o4-mini",
    "anthropic/claude-haiku-4-5-v1",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "Qwen/Qwen-235b",
    "moonshotai/kimi-k2-instruct",
    "deepseek-ai/deepseek-v3.1-terminus",
]


def shorten_model_name(name: str) -> str:
    """Shorten model names for display."""
    if name == "Human":
        return "Human"
    name = name.replace("google/", "").replace("anthropic/", "").replace("openai/", "")
    name = name.replace("Qwen/", "").replace("moonshotai/", "").replace("deepseek-ai/", "")
    name = name.replace("-instruct", "").replace("-terminus", "")
    return name


def parse_cell(cell: str) -> tuple[float | None, float | None, float | None]:
    """Extract all 3 values from cell: (compilation_success, avg_reward, task_completed)."""
    if pd.isna(cell) or str(cell).strip() in ("N/A", "-", "", "nan"):
        return None, None, None
    try:
        parts = str(cell).strip().split("/")
        if len(parts) >= 3:
            compilation = float(parts[0]) * 100  # Convert to percentage
            reward = float(parts[1]) * 100  # Convert to percentage
            success = float(parts[2])  # Already a count out of 100
            return compilation, reward, success
    except (ValueError, IndexError):
        pass
    return None, None, None


def main() -> None:
    df = pd.read_csv("raw_data/eval_matrix_full_table.csv", header=None)

    # Build column structure
    col_info = []  # List of (task, condition, col_idx)
    for task in TASKS:
        for cond in CONDITIONS:
            if cond in TASKS[task]:
                col_info.append((task, cond, TASKS[task][cond]))

    # Row labels
    row_labels = [shorten_model_name(m) for m in MODEL_ORDER]
    
    # Extract data for all 3 metrics
    data_compilation = []
    data_reward = []
    data_success = []
    model_types = []

    for model in MODEL_ORDER:
        comp_row, rew_row, succ_row = [], [], []
        
        if model == "Human":
            row_idx = 2
            model_types.append("Human")
        else:
            row_idx = None
            for i, row in df.iloc[3:18].iterrows():
                if row.iloc[0] == model:
                    row_idx = i
                    break
            if row_idx is None:
                continue
            model_type = df.iloc[row_idx, 1]
            model_types.append(model_type if pd.notna(model_type) else "")

        row = df.iloc[row_idx]
        for task, cond, col_idx in col_info:
            comp, rew, succ = parse_cell(row.iloc[col_idx])
            comp_row.append(comp)
            rew_row.append(rew)
            succ_row.append(succ)
        
        data_compilation.append(comp_row)
        data_reward.append(rew_row)
        data_success.append(succ_row)

    # Convert to numpy arrays
    arr_comp = np.array([[v if v is not None else np.nan for v in row] for row in data_compilation])
    arr_rew = np.array([[v if v is not None else np.nan for v in row] for row in data_reward])
    arr_succ = np.array([[v if v is not None else np.nan for v in row] for row in data_success])

    # Create figure with 3 panels
    fig = plt.figure(figsize=(28, 14))
    fig.patch.set_facecolor("white")
    
    gs = gridspec.GridSpec(3, 1, height_ratios=[1, 1, 1], hspace=0.25)
    
    # Color maps for each metric (optimized for white background)
    # Compilation: Cool teal/cyan - professional, technical feel
    cmap_comp = LinearSegmentedColormap.from_list("comp", 
        ["#F7FCFD", "#E0F3F8", "#A1DAE0", "#41B6C4", "#1D7A8C", "#0C4A5A"], N=256)
    # Reward: Warm amber/orange - represents value/achievement
    cmap_rew = LinearSegmentedColormap.from_list("rew", 
        ["#FFFBF0", "#FEE8C8", "#FDBB84", "#F5923E", "#D95F0E", "#993404"], N=256)
    # Success: Blue-purple gradient - distinct and impactful
    cmap_succ = LinearSegmentedColormap.from_list("succ", 
        ["#F7F7F7", "#D4E4F7", "#9EBCDB", "#6A8DC1", "#4063A3", "#1E3A6E"], N=256)
    
    for cmap in [cmap_comp, cmap_rew, cmap_succ]:
        cmap.set_bad(color="#EEEEEE")

    metrics = [
        ("Code Compilation Rate (%)", arr_comp, cmap_comp, "#1D7A8C"),  # Teal accent
        ("Dense Reward (%)", arr_rew, cmap_rew, "#D95F0E"),  # Orange accent
        ("Task Success Rate (%)", arr_succ, cmap_succ, "#4063A3"),  # Blue accent
    ]

    # Task boundaries for vertical lines
    task_boundaries = []
    task_centers = []
    col_start = 0
    for task in TASKS:
        n_cols = len([c for c in CONDITIONS if c in TASKS[task]])
        task_centers.append((col_start + col_start + n_cols - 1) / 2)
        col_start += n_cols
        task_boundaries.append(col_start - 0.5)

    for panel_idx, (title, data, cmap, accent_color) in enumerate(metrics):
        ax = fig.add_subplot(gs[panel_idx])
        ax.set_facecolor("white")
        
        # Add subtitle for this panel (minimal padding, closer to table)
        ax.set_title(title, fontsize=12, fontweight="bold", color="#333", pad=3, loc="left")
        
        # Create heatmap
        im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=0, vmax=100)
        
        # Add colorbar (without label, just scale)
        cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.01, aspect=30)
        cbar.ax.tick_params(labelsize=9, colors="#333")
        cbar.outline.set_edgecolor("#CCC")
        
        # Add cell values
        for i in range(len(row_labels)):
            for j in range(len(col_info)):
                val = data[i, j]
                fontsize = 6 if len(col_info) > 40 else 7
                if not np.isnan(val):
                    text_color = "white" if val > 50 else "#333"
                    ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                            fontsize=fontsize, fontweight="bold", color=text_color)
                else:
                    # Show N/A for missing data
                    ax.text(j, i, "N/A", ha="center", va="center",
                            fontsize=fontsize - 1, fontweight="normal", color="#999", style="italic")

        # Vertical lines between tasks
        for boundary in task_boundaries[:-1]:
            ax.axvline(x=boundary, color="#AAA", linewidth=1.5, linestyle="-")
        
        # Horizontal line after Human
        ax.axhline(y=0.5, color=accent_color, linewidth=2.5, linestyle="-")
        
        # Horizontal line separating VLMs and LLMs
        vlm_count = sum(1 for t in model_types if t in ["Human", "VLM"])
        ax.axhline(y=vlm_count - 0.5, color="#999", linewidth=1, linestyle="--")

        # Y-axis: Model names with type indicators
        ax.set_yticks(np.arange(len(row_labels)))
        y_labels_display = []
        for label, mtype in zip(row_labels, model_types):
            if mtype == "Human":
                y_labels_display.append(f"★ {label}")
            elif mtype == "VLM":
                y_labels_display.append(f"◆ {label}")
            else:
                y_labels_display.append(f"○ {label}")
        ax.set_yticklabels(y_labels_display, fontsize=9, fontweight="bold", color="#333")
        
        # X-axis: Only condition labels (no task names)
        ax.set_xticks(np.arange(len(col_info)))
        x_labels = []
        for task, cond, _ in col_info:
            x_labels.append(COND_SHORT.get(cond, cond))
        ax.set_xticklabels(x_labels, fontsize=7, color="#333", rotation=0)
        
        # Task name headers above each group (only on first panel)
        if panel_idx == 0:
            for task_idx, task in enumerate(TASKS):
                ax.text(task_centers[task_idx], -2.2, TASK_SHORT[task], 
                       ha="center", va="bottom", fontsize=10, fontweight="bold", color="#333")
        
        # Hide top/right spines, style others
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CCC")
        ax.spines["bottom"].set_color("#CCC")
        ax.tick_params(colors="#333", length=3)

    # Add legend at bottom
    legend_text = "★ Human Expert    ◆ VLM (Vision-Language)    ○ LLM (Language-only)    |    Single-Turn: S1=P  S2=NP  S3=L  S4=L/NE    |    Multi-Turn: M1=MT  M2=M  M3=VDM+"
    fig.text(0.5, 0.02, legend_text, ha="center", fontsize=9, color="#666", style="italic")

    # Main title
    fig.suptitle("Complete Evaluation Matrix: All Models × All Tasks\n(N=100 trials per cell)", 
                 fontsize=16, fontweight="bold", color="#333", y=0.98)

    plt.savefig(OUTPUT_DIR / "main_results_heatmap.png", dpi=200, bbox_inches="tight", 
                facecolor="white", edgecolor="none")
    plt.savefig(OUTPUT_DIR / "main_results_heatmap.pdf", bbox_inches="tight", 
                facecolor="white", edgecolor="none")
    plt.close(fig)

    print(f"\n✅ Saved main results heatmap to {OUTPUT_DIR}/main_results_heatmap.png/pdf")

    # =========================================================================
    # ALTERNATIVE VIEW: Task-centric grid (Tasks as rows, Models as columns)
    # =========================================================================
    create_task_centric_view(arr_succ, col_info, row_labels, model_types)
    
    # Print summary
    print_summary(arr_comp, arr_rew, arr_succ, row_labels, model_types, col_info)


def create_task_centric_view(arr_succ: np.ndarray, col_info: list, row_labels: list, model_types: list) -> None:
    """Create an alternative task-centric view with models as columns."""
    
    # Reorganize data: rows = (task, condition), columns = models
    task_cond_labels = []
    task_groups = {}
    
    for idx, (task, cond, _) in enumerate(col_info):
        task_cond_labels.append(f"{TASK_SHORT[task]}-{cond}")
        if task not in task_groups:
            task_groups[task] = []
        task_groups[task].append(idx)
    
    # Transpose: now shape is (conditions, models)
    data_t = arr_succ.T
    
    fig, ax = plt.subplots(figsize=(16, 20))
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")
    
    # Custom colormap
    cmap = LinearSegmentedColormap.from_list("custom", 
        ["#FFFFFF", "#E8F4FD", "#7FB3D5", "#2E86AB", "#1A5276"], N=256)
    cmap.set_bad(color="#E8E8E8")
    
    im = ax.imshow(data_t, cmap=cmap, aspect="auto", vmin=0, vmax=100)
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.5, pad=0.02)
    cbar.set_label("Task Success Rate (%)", fontsize=11, fontweight="bold")
    
    # Cell annotations
    for i in range(data_t.shape[0]):
        for j in range(data_t.shape[1]):
            val = data_t[i, j]
            if not np.isnan(val):
                text_color = "white" if val > 50 else "#333"
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", 
                       fontsize=6, fontweight="bold", color=text_color)
    
    # X-axis: Models
    ax.set_xticks(np.arange(len(row_labels)))
    x_labels = []
    for label, mtype in zip(row_labels, model_types):
        prefix = "★" if mtype == "Human" else ("◆" if mtype == "VLM" else "○")
        x_labels.append(f"{prefix} {label}")
    ax.set_xticklabels(x_labels, fontsize=8, fontweight="bold", rotation=45, ha="right")
    
    # Y-axis: Task-Condition
    ax.set_yticks(np.arange(len(task_cond_labels)))
    ax.set_yticklabels(task_cond_labels, fontsize=7, fontweight="bold")
    
    # Add horizontal lines between tasks
    row_pos = 0
    for task in TASKS:
        n_rows = len([c for c in CONDITIONS if c in TASKS[task]])
        row_pos += n_rows
        if row_pos < len(task_cond_labels):
            ax.axhline(y=row_pos - 0.5, color="#333", linewidth=1.5)
    
    # Vertical line after Human
    ax.axvline(x=0.5, color="#E85D75", linewidth=2)
    
    # Vertical line between VLMs and LLMs
    vlm_count = sum(1 for t in model_types if t in ["Human", "VLM"])
    ax.axvline(x=vlm_count - 0.5, color="#888", linewidth=1, linestyle="--")
    
    ax.set_title("Task Success Rate: Conditions × Models\n(Transposed View)", 
                fontsize=13, fontweight="bold", pad=15)
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "main_results_transposed.png", dpi=200, bbox_inches="tight", facecolor="#FAFAFA")
    fig.savefig(OUTPUT_DIR / "main_results_transposed.pdf", bbox_inches="tight", facecolor="#FAFAFA")
    plt.close(fig)
    
    print(f"✅ Saved transposed view to {OUTPUT_DIR}/main_results_transposed.png/pdf")


def print_summary(arr_comp, arr_rew, arr_succ, row_labels, model_types, col_info):
    """Print summary statistics."""
    print("\n" + "=" * 90)
    print("Summary Statistics")
    print("=" * 90)

    print("\n📊 Per-Model Average (Success / Reward / Compilation):")
    print(f"  {'Model':<25} {'Type':>5}  {'Success':>8} {'Reward':>8} {'Compile':>8}")
    print("-" * 70)
    for i, (label, mtype) in enumerate(zip(row_labels, model_types)):
        succ = np.nanmean(arr_succ[i, :])
        rew = np.nanmean(arr_rew[i, :])
        comp = np.nanmean(arr_comp[i, :])
        print(f"  {label:<25} {mtype:>5}  {succ:>7.1f}% {rew:>7.1f}% {comp:>7.1f}%")

    print("\n📊 Per-Task Average (models only, excluding Human):")
    col_start = 0
    for task in TASKS:
        n_cols = len([c for c in CONDITIONS if c in TASKS[task]])
        succ = np.nanmean(arr_succ[1:, col_start:col_start + n_cols])
        rew = np.nanmean(arr_rew[1:, col_start:col_start + n_cols])
        comp = np.nanmean(arr_comp[1:, col_start:col_start + n_cols])
        print(f"  {task:<18}: Success {succ:>5.1f}%  Reward {rew:>5.1f}%  Compile {comp:>5.1f}%")
        col_start += n_cols

    print("\n📊 Per-Condition Average (models only):")
    cond_map = {"P": "S1", "NP": "S2", "L": "S3", "L/NE": "S4",
                "MT": "M1", "M": "M2", "VDM+": "M3"}
    for cond in CONDITIONS:
        cond_cols = [i for i, (_, c, _) in enumerate(col_info) if c == cond]
        if cond_cols:
            succ = np.nanmean(arr_succ[1:, cond_cols])
            rew = np.nanmean(arr_rew[1:, cond_cols])
            comp = np.nanmean(arr_comp[1:, cond_cols])
            print(f"  {cond:<5} ({cond_map[cond]:<6}): Success {succ:>5.1f}%  Reward {rew:>5.1f}%  Compile {comp:>5.1f}%")


if __name__ == "__main__":
    main()
