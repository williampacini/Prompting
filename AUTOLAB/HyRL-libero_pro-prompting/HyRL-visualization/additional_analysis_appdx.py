from pathlib import Path
from collections import defaultdict
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import tiktoken

# ===================== CONFIG =====================

# Task to analyze - change this to analyze different tasks
TASK_NAME = "cube_stack"  # Options: "cube_stack", "cube_lift", "nut_assembly", etc.

OUTPUTS_DIRS = [ # TODO switch to other dirs if needed
    Path("outputs_main_bench"),
    Path("outputs_main_bench_vdm+"),
    Path("outputs_handover")
]

SAVE_DIR = Path(f"outputs_main_bench/{TASK_NAME}_analysis")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

TOKENIZER = tiktoken.get_encoding("o200k_harmony")

PLOT_MODELS = [
    "aws_anthropic_claude-opus-4-5",
    "gcp_google_gemini-3-pro",
    "openai_openai_gpt-5.2",
]

MODEL_COLORS = {
    "aws_anthropic_claude-opus-4-5": "#377EB8",
    "gcp_google_gemini-3-pro": "#A65628",
    "nvidia_openai_gpt-oss-120b": "#66C2A5",
    "openai_openai_gpt-5.2": "#E78AC3",
}

MODEL_DISPLAY_NAMES = {
    "aws_anthropic_claude-opus-4-5": "Claude Opus 4.5",
    "gcp_google_gemini-3-pro": "Gemini 3 Pro",
    "nvidia_openai_gpt-oss-120b": "GPT OSS 120B",
    "openai_openai_gpt-5.2": "GPT-5.2",
}

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

# ===================== HELPERS =====================

def load_json_readonly(path: Path):
    with open(path, "r") as f:
        return json.load(f)

def count_tokens_from_responses(responses):
    total = 0
    for turn in responses:
        for code in turn.get("code_blocks", []):
            total += len(TOKENIZER.encode(code))
    return total

def count_turns_from_responses(responses):
    return sum(1 for turn in responses if "code_blocks" in turn)

def extract_comments(code_content: str) -> str:
    """Extract all comments from Python code using tokenize module."""
    import tokenize
    import io
    
    comments = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(code_content).readline)
        for token in tokens:
            if token.type == tokenize.COMMENT:
                comments.append(token.string)
    except Exception:
        pass
    return '\n'.join(comments)

def count_comment_tokens(code_path: Path) -> int:
    """Count tokens in comments of a Python file."""
    if not code_path.exists():
        return 0
    
    try:
        with open(code_path, 'r', encoding='utf-8') as f:
            code_content = f.read()
        comments = extract_comments(code_content)
        return len(TOKENIZER.encode(comments))
    except Exception:
        return 0

# ===================== COLLECT DATA =====================

# Plot 1: multiturn turns (success only)
multiturn_turns = defaultdict(list)

# Plot 2a: singleturn privileged tokens (success only)
singleturn_privileged_tokens = defaultdict(list)

# Plot 3: multiturn success rate vs turn number (all trials - success and failure)
multiturn_all_trials = defaultdict(list)  # model -> list of {turns: int, success: int}

# Plot 4: singleturn privileged comment tokens vs success (all trials)
singleturn_privileged_comment_trials = defaultdict(list)  # model -> list of {comment_tokens: int, success: int}

# Track folders processed
all_task_folders = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))  # output_dir -> model -> folder_name -> total trial count

# Process each output directory
for OUTPUTS_DIR in OUTPUTS_DIRS:
    if not OUTPUTS_DIR.exists():
        print(f"Warning: Directory {OUTPUTS_DIR} does not exist, skipping...")
        continue
    
    print(f"Processing directory: {OUTPUTS_DIR}")
    output_dir_name = OUTPUTS_DIR.name
    
    for model_dir in OUTPUTS_DIR.iterdir():
        if not model_dir.is_dir():
            continue

        model = model_dir.name

        for task_dir in model_dir.iterdir():
            if not task_dir.is_dir():
                continue
            
            task_name = task_dir.name.lower()
            
            # Only process tasks matching TASK_NAME
            if TASK_NAME.lower() not in task_name:
                continue
            
            # Skip old experiments
            if "old" in task_name:
                continue
            
            # Skip vdm tasks that are not from outputs_main_bench_vdm+ directory
            if "vdm" in task_name and output_dir_name != "outputs_main_bench_vdm+":
                continue
            
            # Determine if multiturn or singleturn privileged
            is_multiturn = "multiturn" in task_name
            is_privileged = "privileged" in task_name and "multiturn" not in task_name
            
            if not (is_multiturn or is_privileged):
                continue
            
            # Count all trials in this folder (only after passing all filters)
            trial_count = 0
            for trial_dir in task_dir.iterdir():
                if trial_dir.is_dir() and trial_dir.name.startswith("trial"):
                    trial_count += 1
            
            all_task_folders[output_dir_name][model][task_dir.name] = trial_count

            for trial_dir in task_dir.iterdir():
                if not trial_dir.is_dir() or not trial_dir.name.startswith("trial"):
                    continue

                responses_path = trial_dir / "all_responses.json"
                if not responses_path.exists():
                    continue

                responses = load_json_readonly(responses_path)
                success = "taskcompleted_True" in trial_dir.name or "taskcompleted_1" in trial_dir.name
                
                # Process multiturn (success only for plot 1)
                if is_multiturn and success:
                    turns = count_turns_from_responses(responses)
                    multiturn_turns[model].append(turns)
                
                # Process multiturn (all trials for plot 3)
                if is_multiturn:
                    turns = count_turns_from_responses(responses)
                    # Only include trials with at least 1 turn
                    if turns > 0:
                        multiturn_all_trials[model].append({
                            "turns": turns,
                            "success": 1 if success else 0
                        })
                
                # Process privileged
                if is_privileged:
                    # Collect tokens for success only
                    if success:
                        tokens = count_tokens_from_responses(responses)
                        singleturn_privileged_tokens[model].append(tokens)
                    
                    # Collect comment tokens for all privileged tasks
                    code_path = trial_dir / "code.py"
                    if code_path.exists():
                        comment_tokens = count_comment_tokens(code_path)
                        singleturn_privileged_comment_trials[model].append({
                            "comment_tokens": comment_tokens,
                            "success": 1 if success else 0
                        })

print(f"\n" + "="*80)
print(f"ALL '{TASK_NAME.upper()}' FOLDERS FOUND (TOTAL TRIALS)")
print(f"="*80)

if all_task_folders:
    grand_total_folders = 0
    grand_total_trials = 0
    
    for output_dir in sorted(all_task_folders.keys()):
        print(f"\n{'='*80}")
        print(f"OUTPUT DIRECTORY: {output_dir}")
        print(f"{'='*80}")
        
        for model in sorted(all_task_folders[output_dir].keys()):
            print(f"\n  Model: {model}")
            for folder_name in sorted(all_task_folders[output_dir][model].keys()):
                count = all_task_folders[output_dir][model][folder_name]
                print(f"    {folder_name}: {count} total trials")
                grand_total_trials += count
                grand_total_folders += 1
    
    print(f"\n{'='*80}")
    print(f"GRAND TOTAL: {grand_total_trials} trials across {grand_total_folders} model+task combinations")
    print(f"{'='*80}")
else:
    print(f"  No '{TASK_NAME}' folders found")

print(f"\n--- MODELS FOUND ---")
print(f"  Multiturn models (success): {sorted(multiturn_turns.keys())}")
print(f"  Multiturn models (all trials): {sorted(multiturn_all_trials.keys())}")
print(f"  Privileged models (success): {sorted(singleturn_privileged_tokens.keys())}")
print(f"  Privileged models (comment tokens): {sorted(singleturn_privileged_comment_trials.keys())}")
print(f"="*80 + "\n")

# ===================== PLOTTING FUNCTIONS =====================

def plot_kde_distribution(data_by_model, xlabel, title, save_path, plot_models=None):
    valid_data = {k: v for k, v in data_by_model.items() if len(v) > 1}
    
    if not valid_data:
        print(f"Skipping {save_path.name}: no valid data")
        return
    
    all_vals = np.concatenate([np.array(v) for v in valid_data.values()])
    
    if len(all_vals) < 2:
        print(f"Skipping {save_path.name}: insufficient samples")
        return

    xmin, xmax = np.percentile(all_vals, [1, 99])
    x = np.linspace(xmin, xmax, 400)

    plt.figure(figsize=(8, 5))
    ax = plt.gca()

    for model, values in valid_data.items():
        if plot_models and model not in plot_models:
            continue

        kde = gaussian_kde(values)
        y = kde(x)
        color = MODEL_COLORS.get(model, None)
        mean_val = np.mean(values)
        display_name = MODEL_DISPLAY_NAMES.get(model, model)

        ax.plot(x, y, linewidth=3, color=color, label=display_name, zorder=2)
        ax.fill_between(x, y, alpha=0.2, color=color, zorder=1)
        ax.axvline(mean_val, color=color, linestyle="--", linewidth=2, zorder=3)

    # Determine best legend position based on where data is concentrated
    mid_x = (xmin + xmax) / 2
    left_density = 0
    right_density = 0
    
    for model, values in valid_data.items():
        if plot_models and model not in plot_models:
            continue
        kde = gaussian_kde(values)
        left_region = x[x < mid_x]
        right_region = x[x >= mid_x]
        if len(left_region) > 0:
            left_density += np.sum(kde(left_region))
        if len(right_region) > 0:
            right_density += np.sum(kde(right_region))
    
    legend_loc = 'upper right' if left_density > right_density else 'upper left'

    ax.set_xlabel(xlabel, fontsize=13, fontweight='normal')
    ax.set_ylabel("Density", fontsize=13, fontweight='normal')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.legend(frameon=False, fontsize=11, loc=legend_loc)
    ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path.name}")


def plot_success_rate_vs_comment_tokens(data_by_model, xlabel, title, save_path, num_bins=10, plot_models=None):
    """
    Plot success rate vs comment token z-scores with binned data.
    
    Args:
        data_by_model: Dict mapping model names to list of trial dicts with "comment_tokens" and "success"
        xlabel: X-axis label
        title: Plot title
        save_path: Where to save the plot
        num_bins: Number of bins for grouping
        plot_models: Optional list of models to plot
    """
    valid_data = {k: v for k, v in data_by_model.items() if len(v) > 0}
    
    if not valid_data:
        print(f"Skipping {save_path.name}: no valid data")
        return
    
    plt.figure(figsize=(10, 6))
    ax = plt.gca()
    
    # Collect all trials with per-model normalized z-scores for cumulative line
    all_z_scores = []
    all_successes = []
    
    for model, trials in valid_data.items():
        if not trials:
            continue
        
        # Extract comment tokens and successes for this model
        comment_tokens = np.array([t["comment_tokens"] for t in trials])
        successes = np.array([t["success"] for t in trials])
        
        # Calculate z-scores per model
        mean_tokens = comment_tokens.mean()
        std_tokens = comment_tokens.std()
        
        if std_tokens > 0:
            z_scores = (comment_tokens - mean_tokens) / std_tokens
            all_z_scores.extend(z_scores.tolist())
            all_successes.extend(successes.tolist())
    
    all_z_scores = np.array(all_z_scores)
    all_successes = np.array(all_successes)
    
    # Plot cumulative line using per-model normalized z-scores
    if len(all_z_scores) > 0:
        min_z_all = all_z_scores.min()
        max_z_all = all_z_scores.max()
        
        if min_z_all != max_z_all:
            # Create bins for all data
            bins_all = np.linspace(min_z_all, max_z_all, num_bins + 1)
            bin_indices_all = np.digitize(all_z_scores, bins_all) - 1
            
            bin_centers_all = []
            success_rates_all = []
            stds_all = []
            
            # Calculate success rate for each bin
            for i in range(num_bins):
                mask = bin_indices_all == i
                n = mask.sum()
                
                if n >= 3:
                    bin_center = (bins_all[i] + bins_all[i + 1]) / 2
                    p_hat = all_successes[mask].mean()
                    sd = np.sqrt(p_hat * (1 - p_hat) / n)
                    
                    bin_centers_all.append(bin_center)
                    success_rates_all.append(p_hat)
                    stds_all.append(sd)
            
            if len(bin_centers_all) >= 2:
                bin_centers_all = np.array(bin_centers_all)
                success_rates_all = np.array(success_rates_all)
                stds_all = np.array(stds_all)
                
                # Calculate confidence bounds
                lower_all = np.clip(success_rates_all - 2*stds_all, 0.0, 1.0)
                upper_all = np.clip(success_rates_all + 2*stds_all, 0.0, 1.0)
                
                # Plot line and shading
                ax.plot(
                    bin_centers_all,
                    success_rates_all,
                    marker='s',
                    label='All Models',
                    linewidth=3.5,
                    color='black',
                    markersize=6,
                    zorder=4,
                    alpha=0.8,
                )
                
                ax.fill_between(
                    bin_centers_all,
                    lower_all,
                    upper_all,
                    alpha=0.15,
                    color='black',
                    edgecolor='none',
                    zorder=3,
                )
    
    # Plot individual model lines
    for model, trials in sorted(valid_data.items()):
        if plot_models and model not in plot_models:
            continue
        
        if not trials:
            continue
        
        color = MODEL_COLORS.get(model, None)
        display_name = MODEL_DISPLAY_NAMES.get(model, model)
        
        # Extract comment tokens and successes
        comment_tokens = np.array([t["comment_tokens"] for t in trials])
        successes = np.array([t["success"] for t in trials])
        
        # Calculate z-scores per model (using only this model's privileged task data)
        mean_tokens = comment_tokens.mean()
        std_tokens = comment_tokens.std()
        
        if std_tokens == 0:
            continue
        
        z_scores = (comment_tokens - mean_tokens) / std_tokens
        
        min_z = z_scores.min()
        max_z = z_scores.max()
        
        if min_z == max_z:
            continue
        
        # Create bins
        bins = np.linspace(min_z, max_z, num_bins + 1)
        bin_indices = np.digitize(z_scores, bins) - 1
        
        bin_centers = []
        success_rates = []
        stds = []
        
        # Calculate success rate for each bin
        for i in range(num_bins):
            mask = bin_indices == i
            n = mask.sum()
            
            if n >= 3:  # Require at least 3 samples per bin
                bin_center = (bins[i] + bins[i + 1]) / 2
                p_hat = successes[mask].mean()
                sd = np.sqrt(p_hat * (1 - p_hat) / n)
                
                bin_centers.append(bin_center)
                success_rates.append(p_hat)
                stds.append(sd)
        
        if len(bin_centers) < 2:
            continue
        
        bin_centers = np.array(bin_centers)
        success_rates = np.array(success_rates)
        stds = np.array(stds)
        
        # Calculate confidence bounds
        lower = np.clip(success_rates - 2*stds, 0.0, 1.0)
        upper = np.clip(success_rates + 2*stds, 0.0, 1.0)
        
        # Plot line and shading
        ax.plot(
            bin_centers,
            success_rates,
            marker='o',
            label=display_name,
            linewidth=2.5,
            color=color,
            markersize=5,
            zorder=2,
        )
        
        ax.fill_between(
            bin_centers,
            lower,
            upper,
            alpha=0.2,
            color=color,
            edgecolor='none',
            zorder=1,
        )
    
    # Styling
    ax.set_xlabel(xlabel, fontsize=13, fontweight='normal')
    ax.set_ylabel("Success Rate", fontsize=13, fontweight='normal')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=False, fontsize=11, loc='best')
    ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path.name}")


def plot_success_rate_vs_turns(
    data_by_model,
    xlabel,
    title,
    save_path,
    num_bins=10,          # <-- CHANGE THIS TO CONTROL # OF TURN BINS
    plot_models=None
):
    """
    Plot success rate vs binned turn count with ±2 SD shading.

    Args:
        data_by_model: Dict mapping model names to list of trial dicts with "turns" and "success"
        xlabel: X-axis label
        title: Plot title
        save_path: Where to save the plot
        num_bins: Number of turn bins
        plot_models: Optional list of models to plot
    """
    valid_data = {k: v for k, v in data_by_model.items() if len(v) > 0}

    if not valid_data:
        print(f"Skipping {save_path.name}: no valid data")
        return

    plt.figure(figsize=(10, 6))
    ax = plt.gca()

    for model, trials in sorted(valid_data.items()):
        if plot_models and model not in plot_models:
            continue

        color = MODEL_COLORS.get(model, None)
        display_name = MODEL_DISPLAY_NAMES.get(model, model)

        turns = np.array([t["turns"] for t in trials])
        successes = np.array([t["success"] for t in trials])

        min_turns = turns.min()
        max_turns = turns.max()

        if min_turns == max_turns:
            continue

        # ----- BIN TURNS -----
        bins = np.linspace(min_turns, max_turns, num_bins + 1)
        bin_indices = np.digitize(turns, bins) - 1

        bin_centers = []
        success_rates = []
        stds = []

        for i in range(num_bins):
            mask = bin_indices == i
            n = mask.sum()

            if n >= 3:  # Require at least 3 samples per bin
                p_hat = successes[mask].mean()
                sd = np.sqrt(p_hat * (1 - p_hat) / n)

                center = (bins[i] + bins[i + 1]) / 2
                bin_centers.append(center)
                success_rates.append(p_hat)
                stds.append(sd)

        if len(bin_centers) < 2:
            continue

        bin_centers = np.array(bin_centers)
        success_rates = np.array(success_rates)
        stds = np.array(stds)

        lower = np.clip(success_rates - 2 * stds, 0.0, 1.0)
        upper = np.clip(success_rates + 2 * stds, 0.0, 1.0)

        ax.plot(
            bin_centers,
            success_rates,
            marker='o',
            label=display_name,
            linewidth=2.5,
            color=color,
            markersize=5,
            zorder=2,
        )

        ax.fill_between(
            bin_centers,
            lower,
            upper,
            alpha=0.2,
            color=color,
            edgecolor='none',
            zorder=1,
        )

    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_ylabel("Success Rate", fontsize=13)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=False, fontsize=11, loc='best')
    ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path.name}")


def plot_line_distribution(data_by_model, xlabel, title, save_path, plot_models=None):
    valid_data = {k: v for k, v in data_by_model.items() if len(v) > 0}
    
    if not valid_data:
        print(f"Skipping {save_path.name}: no valid data")
        return

    plt.figure(figsize=(8, 5))
    ax = plt.gca()

    all_vals = []
    for model, values in valid_data.items():
        if plot_models and model not in plot_models:
            continue
        all_vals.extend(values)

    if len(all_vals) < 2:
        print(f"Skipping {save_path.name}: insufficient samples")
        return

    # Get unique values and their frequencies for each model
    for model, values in valid_data.items():
        if plot_models and model not in plot_models:
            continue

        color = MODEL_COLORS.get(model, None)
        mean_val = np.mean(values)
        display_name = MODEL_DISPLAY_NAMES.get(model, model)

        # Count frequency of each unique value
        unique_vals, counts = np.unique(values, return_counts=True)
        # Normalize to get density
        density = counts / (len(values) * (unique_vals[1] - unique_vals[0]) if len(unique_vals) > 1 else 1)
        
        # Plot as connected line
        ax.plot(unique_vals, density, linewidth=3, color=color, label=display_name, zorder=2, linestyle='-', marker='o', markersize=4, alpha=0.9)
        ax.fill_between(unique_vals, density, alpha=0.2, color=color, zorder=1)
        ax.axvline(mean_val, color=color, linestyle="--", linewidth=2, zorder=3)

    # Determine best legend position
    all_unique = np.unique(all_vals)
    mid_x = (all_unique[0] + all_unique[-1]) / 2
    left_density = 0
    right_density = 0
    
    for model, values in valid_data.items():
        if plot_models and model not in plot_models:
            continue
        unique_vals, counts = np.unique(values, return_counts=True)
        density = counts / len(values)
        left_density += np.sum(density[unique_vals < mid_x])
        right_density += np.sum(density[unique_vals >= mid_x])
    
    legend_loc = 'upper right' if left_density > right_density else 'upper left'

    ax.set_xlabel(xlabel, fontsize=13, fontweight='normal')
    ax.set_ylabel("Density", fontsize=13, fontweight='normal')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.legend(frameon=False, fontsize=11, loc=legend_loc)
    ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path.name}")

# ===================== GENERATE PLOTS =====================

print("Generating plots...")

# Plot 1: Multiturn turns (success only) - using line plot
plot_line_distribution(
    multiturn_turns,
    xlabel="Number of turns",
    title=f"{TASK_NAME.replace('_', ' ').title()} - Multiturn Success: Turns Distribution",
    save_path=SAVE_DIR / f"{TASK_NAME}_multiturn_turns_success.png",
    plot_models=PLOT_MODELS,
)

# Plot 2: Singleturn privileged tokens (success only)
plot_kde_distribution(
    singleturn_privileged_tokens,
    xlabel="Generated tokens",
    title=f"{TASK_NAME.replace('_', ' ').title()} - Privileged Success: Token Distribution",
    save_path=SAVE_DIR / f"{TASK_NAME}_privileged_tokens_success.png",
    plot_models=PLOT_MODELS,
)

# Plot 3: Multiturn success rate vs turn number
plot_success_rate_vs_turns(
    multiturn_all_trials,
    xlabel="Number of turns",
    title=f"{TASK_NAME.replace('_', ' ').title()} - Multiturn: Success Rate vs Turns",
    save_path=SAVE_DIR / f"{TASK_NAME}_multiturn_success_rate_vs_turns.png",
    plot_models=PLOT_MODELS,
)

# Plot 4: Singleturn privileged success rate vs comment token z-scores
plot_success_rate_vs_comment_tokens(
    singleturn_privileged_comment_trials,
    xlabel="Comment Token Z-Score",
    title=f"{TASK_NAME.replace('_', ' ').title()} - Privileged: Success Rate vs Comment Token Z-Score",
    save_path=SAVE_DIR / f"{TASK_NAME}_privileged_success_rate_vs_comment_zscore.png",
    num_bins=10,
    plot_models=PLOT_MODELS,
)

print(f"\n{'='*80}")
print(f"All plots saved to: {SAVE_DIR}")
print(f"{'='*80}")