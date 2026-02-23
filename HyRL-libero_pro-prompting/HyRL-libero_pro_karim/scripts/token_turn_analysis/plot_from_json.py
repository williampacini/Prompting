from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline, PchipInterpolator

# ===================== CONFIG =====================

DATA_DIR = Path("outputs_/token_turn_stats/success_rate_lineplots")
SAVE_DIR = DATA_DIR  # Save plots in the same directory
DATA_FILE = DATA_DIR / "data_by_model_np_vdm.json"

# ==================== MODELS TO PLOT ====================
# Specify which models you want to plot individually. Leave empty to plot all models.
MODELS_TO_PLOT = [
    "azure_openai_o1",
    "aws_anthropic_claude-opus-4-5",
    "gcp_google_gemini-3-pro",
    "openai_openai_gpt-5.2",
]

# If empty, plot all models individually
PLOT_ALL_MODELS = len(MODELS_TO_PLOT) == 0

# ===================== LOAD DATA =====================

with open(DATA_FILE, "r") as f:
    all_data = json.load(f)

# Store all models' data for cumulative calculation
data_by_model_full = all_data.copy()

# Filter models for individual plotting if specified
if not PLOT_ALL_MODELS:
    data_by_model = {
        model: data 
        for model, data in all_data.items() 
        if model in MODELS_TO_PLOT
    }
    
    # Check if any requested models are missing
    missing = set(MODELS_TO_PLOT) - set(data_by_model.keys())
    if missing:
        print(f"Warning: The following models were not found in the data: {missing}")
else:
    data_by_model = all_data.copy()

print(f"Plotting {len(data_by_model)} individual model(s): {list(data_by_model.keys())}")
print(f"Also plotting cumulative line across all {len(data_by_model_full)} models")

# Show all available models
print(f"\nAvailable models in data: {list(all_data.keys())}")

# ===================== PLOTTING FUNCTION =====================

def sliding_window_average(x, y, window_size=5):
    """
    Apply sliding window average to smooth the data.
    """
    if len(x) < window_size:
        return x, y
    
    y_smoothed = []
    for i in range(len(y)):
        # Get window indices
        start = max(0, i - window_size // 2)
        end = min(len(y), i + window_size // 2 + 1)
        # Average values in window
        y_smoothed.append(np.mean(y[start:end]))
    
    return x, np.array(y_smoothed)

def plot_success_rate(data_by_model, data_by_model_full, x_key, xlabel, title, save_path, num_bins=20):
    """
    Plot success rate vs x_key ('tokens' or 'turns') for each model with smooth interpolation.
    Always includes a cumulative line across all models.
    """
    plt.figure(figsize=(10, 6))

    # Plot individual models first (in background)
    for model, data in sorted(data_by_model.items()):
        if not data:
            continue

        # Extract x values and success flags
        x_vals = np.array([d[x_key] for d in data])
        successes = np.array([d["success"] for d in data])

        # Create bins
        x_min, x_max = x_vals.min(), x_vals.max()
        if x_min == x_max:
            continue
        
        bins = np.linspace(x_min, x_max, num_bins + 1)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        
        # Calculate success rate per bin
        success_rates = []
        valid_centers = []
        
        for i in range(len(bins) - 1):
            mask = (x_vals >= bins[i]) & (x_vals < bins[i + 1])
            if i == len(bins) - 2:  # Last bin includes right edge
                mask = (x_vals >= bins[i]) & (x_vals <= bins[i + 1])
            
            if mask.sum() >= 3:  # Require at least 3 samples per bin
                rate = successes[mask].mean()
                success_rates.append(rate)
                valid_centers.append(bin_centers[i])
        
        if len(valid_centers) < 2:
            continue
            
        valid_centers = np.array(valid_centers)
        success_rates = np.array(success_rates)
        
        # Apply sliding window average for smoothing
        smoothed_centers, smoothed_rates = sliding_window_average(valid_centers, success_rates, window_size=3)
        
        # Apply PCHIP interpolation (shape-preserving, no overshoots)
        if len(smoothed_centers) >= 4:
            pchip = PchipInterpolator(smoothed_centers, smoothed_rates)
            x_smooth = np.linspace(smoothed_centers.min(), smoothed_centers.max(), 300)
            y_smooth = pchip(x_smooth)
            # Clip to valid range [0, 1] as extra safety
            y_smooth = np.clip(y_smooth, 0, 1)
        else:
            # Fall back to linear interpolation if too few points
            x_smooth = np.linspace(smoothed_centers.min(), smoothed_centers.max(), 300)
            y_smooth = np.interp(x_smooth, smoothed_centers, smoothed_rates)
        
        # Plot smooth line
        plt.plot(x_smooth, y_smooth, label=model, linewidth=2.5, alpha=0.6)

    # Plot cumulative line LAST so it appears on top
    # Combine all data from all models
    all_trials = []
    for model_data in data_by_model_full.values():
        all_trials.extend(model_data)
    
    if all_trials:
        x_vals = np.array([d[x_key] for d in all_trials])
        successes = np.array([d["success"] for d in all_trials])
        
        x_min, x_max = x_vals.min(), x_vals.max()
        bins = np.linspace(x_min, x_max, num_bins + 1)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        
        success_rates = []
        valid_centers = []
        
        for i in range(len(bins) - 1):
            mask = (x_vals >= bins[i]) & (x_vals < bins[i + 1])
            if i == len(bins) - 2:
                mask = (x_vals >= bins[i]) & (x_vals <= bins[i + 1])
            
            if mask.sum() >= 10:
                rate = successes[mask].mean()
                success_rates.append(rate)
                valid_centers.append(bin_centers[i])
        
        if len(valid_centers) >= 2:
            valid_centers = np.array(valid_centers)
            success_rates = np.array(success_rates)
            
            # Apply sliding window average for smoothing
            smoothed_centers, smoothed_rates = sliding_window_average(valid_centers, success_rates, window_size=3)
            
            # Apply PCHIP interpolation (shape-preserving, no overshoots)
            if len(smoothed_centers) >= 4:
                pchip = PchipInterpolator(smoothed_centers, smoothed_rates)
                x_smooth = np.linspace(smoothed_centers.min(), smoothed_centers.max(), 300)
                y_smooth = pchip(x_smooth)
                # Clip to valid range [0, 1] as extra safety
                y_smooth = np.clip(y_smooth, 0, 1)
            else:
                # Fall back to linear interpolation if too few points
                x_smooth = np.linspace(smoothed_centers.min(), smoothed_centers.max(), 300)
                y_smooth = np.interp(x_smooth, smoothed_centers, smoothed_rates)
            
            # Plot cumulative line with distinct style, high zorder to bring to front
            plt.plot(x_smooth, y_smooth, label="All Models (Cumulative)", 
                    linewidth=3, color='black', linestyle='--', alpha=0.9, zorder=100)

    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel("Success Rate", fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylim(-0.05, 1.05)
    plt.legend(title="Model", fontsize=10)
    plt.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved plot to {save_path}")

# ===================== GENERATE PLOTS =====================

# Plot success rate vs tokens
plot_success_rate(
    data_by_model,
    data_by_model_full,
    x_key="tokens",
    xlabel="Generated tokens (o200k_base)",
    title="Success rate vs. number of tokens",
    save_path=SAVE_DIR / "success_rate_vs_tokens.png"
)

# Plot success rate vs turns
plot_success_rate(
    data_by_model,
    data_by_model_full,
    x_key="turns",
    xlabel="Number of turns",
    title="Success rate vs. number of turns",
    save_path=SAVE_DIR / "success_rate_vs_turns.png"
)

print(f"\nAll plots saved to {SAVE_DIR}")