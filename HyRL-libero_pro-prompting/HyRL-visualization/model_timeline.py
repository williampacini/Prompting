"""Model performance timeline visualization - HLE style.

Clean design with:
- SOTA frontier line (monotonically increasing)
- Non-SOTA models in grey
- Filled circles = closed source, dotted = open source
- Month-based x-axis with years at key points
"""

from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

LOGOS_DIR = Path("logos")

# Model release dates
MODEL_RELEASE_DATES = {
    "google/gemini-3-pro": datetime(2025, 11, 18),
    "anthropic/claude-opus-4-5": datetime(2025, 11, 24),
    "openai/gpt-5.2": datetime(2025, 12, 11),
    "openai/gpt-5.1": datetime(2025, 11, 12),
    "openai/o1": datetime(2024, 9, 12),
    "openai/o4-mini": datetime(2025, 4, 16),
    "anthropic/claude-haiku-4-5-v1": datetime(2025, 10, 15),
    "openai/gpt-oss-120b": datetime(2025, 8, 5),
    "openai/gpt-oss-20b": datetime(2025, 8, 5),
    "Qwen/Qwen-235b": datetime(2025, 7, 25),
    "moonshotai/kimi-k2-instruct": datetime(2025, 7, 15),
    "deepseek-ai/deepseek-v3.1-terminus": datetime(2025, 9, 22),
}

# Company mapping
MODEL_TO_COMPANY = {
    "google/gemini-3-pro": "Google",
    "anthropic/claude-opus-4-5": "Anthropic",
    "openai/gpt-5.2": "OpenAI",
    "openai/gpt-5.1": "OpenAI",
    "openai/o1": "OpenAI",
    "openai/o4-mini": "OpenAI",
    "anthropic/claude-haiku-4-5-v1": "Anthropic",
    "openai/gpt-oss-120b": "OpenAI",
    "openai/gpt-oss-20b": "OpenAI",
    "Qwen/Qwen-235b": "Qwen",
    "moonshotai/kimi-k2-instruct": "Moonshot",
    "deepseek-ai/deepseek-v3.1-terminus": "DeepSeek",
}

# Closed vs Open source
CLOSED_SOURCE_MODELS = {
    "google/gemini-3-pro",
    "anthropic/claude-opus-4-5",
    "openai/gpt-5.2",
    "openai/gpt-5.1",
    "openai/o1",
    "openai/o4-mini",
    "anthropic/claude-haiku-4-5-v1",
}

OPEN_SOURCE_MODELS = {
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "Qwen/Qwen-235b",
    "moonshotai/kimi-k2-instruct",
    "deepseek-ai/deepseek-v3.1-terminus",
}

# Company colors (used for SOTA models)
COMPANY_COLORS = {
    "OpenAI": "#10A37F",      # OpenAI green
    "Google": "#4285F4",      # Google blue
    "Anthropic": "#D97706",   # Anthropic orange/brown
    "Qwen": "#7C3AED",        # Purple
    "DeepSeek": "#0EA5E9",    # Teal/cyan
    "Moonshot": "#EC4899",    # Pink
}

# Logo file mapping
COMPANY_LOGOS = {
    "OpenAI": "openai.png",
    "Google": "google.png",
    "Anthropic": "anthropic.png",
    "Qwen": "qwen.png",
    "DeepSeek": "deepseek.png",
    "Moonshot": "kimi.png",
}

# Display names for models
MODEL_DISPLAY_NAMES = {
    "google/gemini-3-pro": "Gemini 3 Pro",
    "anthropic/claude-opus-4-5": "Opus 4.5",
    "openai/gpt-5.2": "GPT-5.2",
    "openai/gpt-5.1": "GPT-5.1",
    "openai/o1": "o1",
    "openai/o4-mini": "o4-mini",
    "anthropic/claude-haiku-4-5-v1": "Haiku 4.5",
    "openai/gpt-oss-120b": "GPT-OSS-120B",
    "openai/gpt-oss-20b": "GPT-OSS-20B",
    "Qwen/Qwen-235b": "Qwen3-235B",
    "moonshotai/kimi-k2-instruct": "Kimi K2",
    "deepseek-ai/deepseek-v3.1-terminus": "DeepSeek 3.1",
}


def parse_cell(cell: str) -> float | None:
    """Extract Task Success Rate (3rd value) from cell format: success/reward/completed."""
    if pd.isna(cell) or cell in ("N/A", "-", ""):
        return None
    try:
        parts = cell.strip().split("/")
        if len(parts) >= 3:
            return float(parts[2])
    except (ValueError, IndexError):
        pass
    return None


def get_logo_image(company: str, zoom: float = 0.03):
    """Load company logo if available."""
    logo_file = LOGOS_DIR / COMPANY_LOGOS.get(company, "")
    if logo_file.exists():
        try:
            img = mpimg.imread(str(logo_file))
            h, w = img.shape[:2]
            if 0.3 < w / h < 3.0:
                base_size = max(h, w)
                adjusted_zoom = zoom * (512 / base_size) if base_size > 100 else zoom
                # Use high-quality interpolation and resampling to reduce aliasing
                return OffsetImage(img, zoom=adjusted_zoom, interpolation='antialiased',
                                   resample=True, filterrad=4.0)
        except Exception:
            pass
    return None


def load_data() -> tuple[dict[str, float], float]:
    """Load and process the evaluation data."""
    df = pd.read_csv("raw_data/eval_matrix_cvs_human_row.csv", header=None)

    headers = df.iloc[1].tolist()
    lne_indices = [i for i, h in enumerate(headers) if isinstance(h, str) and h.strip() == "L/NE"]

    model_rows = df.iloc[2:18]
    results: dict[str, list[float | None]] = {}

    for _, row in model_rows.iterrows():
        model_name = row.iloc[0]
        if pd.isna(model_name) or model_name.strip() == "":
            continue
        completions = [parse_cell(str(row.iloc[idx])) for idx in lne_indices]
        results[model_name] = completions

    avg_completions = {}
    for model, vals in results.items():
        valid_vals = [v for v in vals if v is not None]
        avg_completions[model] = np.mean(valid_vals) if valid_vals else 0.0

    human_perf = avg_completions.pop("Human", 0.0)
    return avg_completions, human_perf


def prepare_model_data(avg_completions: dict[str, float]) -> list[dict]:
    """Prepare model data with dates and company info."""
    model_data = []
    for model, perf in avg_completions.items():
        if model in MODEL_RELEASE_DATES:
            model_data.append({
                "model": model,
                "display_name": MODEL_DISPLAY_NAMES.get(model, model),
                "company": MODEL_TO_COMPANY[model],
                "date": MODEL_RELEASE_DATES[model],
                "performance": perf,
                "is_closed": model in CLOSED_SOURCE_MODELS,
            })
    model_data.sort(key=lambda x: x["date"])
    return model_data


def compute_sota_frontier(model_data: list[dict]) -> list[dict]:
    """Compute SOTA frontier - monotonically increasing best performance over time."""
    sorted_by_date = sorted(model_data, key=lambda x: x["date"])

    sota_models = []
    current_best = -1

    for m in sorted_by_date:
        if m["performance"] > current_best:
            sota_models.append(m)
            current_best = m["performance"]

    return sota_models


def create_hle_style_figure(model_data: list[dict], human_perf: float):
    """Create HLE-style timeline figure."""

    # Compute SOTA frontier
    sota_models = compute_sota_frontier(model_data)
    sota_model_names = {m["model"] for m in sota_models}

    # Setup figure with clean styling
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica Neue', 'DejaVu Sans'],
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'figure.dpi': 150,
    })

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Check for logos
    has_logos = LOGOS_DIR.exists() and any(
        (LOGOS_DIR / f).exists() for f in COMPANY_LOGOS.values()
    )

    # Colors
    GREY = "#B0B0B0"
    SOTA_LINE_COLOR = "#3B82F6"  # Blue for SOTA line

    # Sort models by date for plotting
    sorted_models = sorted(model_data, key=lambda x: (x["date"], -x["performance"]))

    # First pass: plot non-SOTA models (grey, in background)
    for m in sorted_models:
        if m["model"] in sota_model_names:
            continue

        date = m["date"]
        perf = m["performance"]
        company = m["company"]
        is_closed = m["is_closed"]

        # Draw circle with logo or marker
        circle_color = GREY

        if has_logos:
            logo = get_logo_image(company, zoom=0.028)
            if logo:
                # Create circle background
                if is_closed:
                    # Filled circle for closed source
                    circle = mpatches.Circle(
                        (mdates.date2num(date), perf),
                        radius=0.8,  # Will be adjusted
                        facecolor="white",
                        edgecolor=GREY,
                        linewidth=2,
                        linestyle="-",
                        zorder=3,
                        transform=ax.transData,
                    )
                else:
                    # Dotted circle for open source
                    circle = mpatches.Circle(
                        (mdates.date2num(date), perf),
                        radius=0.8,
                        facecolor="white",
                        edgecolor=GREY,
                        linewidth=2,
                        linestyle="--",
                        zorder=3,
                        transform=ax.transData,
                    )

                # Add logo
                ab = AnnotationBbox(logo, (mdates.date2num(date), perf),
                                   frameon=True,
                                   bboxprops=dict(
                                       facecolor="white",
                                       edgecolor=GREY,
                                       linewidth=2,
                                       linestyle="-" if is_closed else (0, (5, 3)),
                                       boxstyle="circle,pad=0.15"
                                   ),
                                   zorder=4)
                ax.add_artist(ab)
            else:
                # Fallback marker
                ax.scatter([date], [perf], c="white", s=200, marker="o",
                          edgecolors=GREY, linewidths=2,
                          linestyle="-" if is_closed else "--",
                          zorder=3)
        else:
            ax.scatter([date], [perf], c="white", s=200, marker="o",
                      edgecolors=GREY, linewidths=2, zorder=3)

        # Add label (grey for non-SOTA)
        ax.annotate(
            m["display_name"],
            (date, perf),
            xytext=(0, -18),
            textcoords="offset points",
            fontsize=8,
            color=GREY,
            ha="center",
            va="top",
            fontweight="medium",
        )

    # Second pass: plot SOTA models (colored, in foreground)
    for m in sota_models:
        date = m["date"]
        perf = m["performance"]
        company = m["company"]
        is_closed = m["is_closed"]
        color = COMPANY_COLORS.get(company, "#666666")

        if has_logos:
            logo = get_logo_image(company, zoom=0.032)
            if logo:
                ab = AnnotationBbox(logo, (mdates.date2num(date), perf),
                                   frameon=True,
                                   bboxprops=dict(
                                       facecolor="white",
                                       edgecolor=color,
                                       linewidth=2.5,
                                       linestyle="-" if is_closed else (0, (5, 3)),
                                       boxstyle="circle,pad=0.15"
                                   ),
                                   zorder=6)
                ax.add_artist(ab)
            else:
                ax.scatter([date], [perf], c="white", s=250, marker="o",
                          edgecolors=color, linewidths=2.5, zorder=6)
        else:
            ax.scatter([date], [perf], c="white", s=250, marker="o",
                      edgecolors=color, linewidths=2.5, zorder=6)

        # Add label (colored for SOTA, positioned above)
        ax.annotate(
            m["display_name"],
            (date, perf),
            xytext=(0, 16),
            textcoords="offset points",
            fontsize=9,
            color=color,
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # Draw SOTA frontier line (monotonically increasing)
    if len(sota_models) > 1:
        sota_dates = [m["date"] for m in sota_models]
        sota_perfs = [m["performance"] for m in sota_models]

        ax.plot(sota_dates, sota_perfs,
                color=SOTA_LINE_COLOR,
                linewidth=2.5,
                linestyle="--",
                alpha=0.7,
                zorder=2)

    # Axis limits
    all_dates = [m["date"] for m in model_data]
    all_perfs = [m["performance"] for m in model_data]
    min_date = datetime(2024, 8, 1)
    max_date = datetime(2026, 2, 1)

    ax.set_xlim(min_date, max_date)
    ax.set_ylim(-2, max(human_perf, max(all_perfs)) * 1.15)

    # Human performance line
    ax.axhline(y=human_perf, color="#E85D75", linestyle="--", linewidth=2, alpha=0.5, zorder=1)
    ax.text(max_date - pd.Timedelta(days=30), human_perf + 1,
            f"Human ({human_perf:.0f}%)",
            fontsize=9, color="#E85D75", fontweight="bold", ha="right", va="bottom")

    # X-axis formatting - months with years at key points
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_minor_locator(mdates.MonthLocator())

    def custom_date_formatter(x, pos):
        date = mdates.num2date(x)
        if date.month == 11 and date.year == 2024:
            return f"Nov\n{date.year}"
        elif date.month == 1 and date.year in [2025, 2026]:
            return f"Jan\n{date.year}"
        else:
            return date.strftime("%b")

    ax.xaxis.set_major_formatter(plt.FuncFormatter(custom_date_formatter))

    # Y-axis
    ax.set_ylabel("Task Success Rate (%)", fontsize=11, fontweight="bold", labelpad=10)

    # Add secondary y-axis on right (same scale, for readability)
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_ylabel("")
    ax2.tick_params(axis="y", labelsize=9, colors="#666666")

    # Grid
    ax.yaxis.grid(True, alpha=0.3, linestyle="-", linewidth=0.5, color="#E0E0E0", zorder=0)
    ax.set_axisbelow(True)

    # Spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#CCCCCC")

    ax.tick_params(axis="y", colors="#666666")
    ax.tick_params(axis="x", colors="#666666", length=4)

    # Legend for closed vs open source
    legend_elements = [
        Line2D([0], [0], marker="o", color="white", markerfacecolor="white",
               markeredgecolor="#666666", markeredgewidth=2, markersize=12,
               linestyle="-", label="Closed Source"),
        Line2D([0], [0], marker="o", color="white", markerfacecolor="white",
               markeredgecolor="#666666", markeredgewidth=2, markersize=12,
               linestyle="--", label="Open Source"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=9,
              framealpha=0.95, edgecolor="#DDDDDD", fancybox=True)

    fig.tight_layout()

    # Save
    fig.savefig(OUTPUT_DIR / "model_timeline_hle.png", dpi=300, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    fig.savefig(OUTPUT_DIR / "model_timeline_hle.pdf", bbox_inches="tight",
                facecolor="white", edgecolor="none")
    print(f"Saved: outputs/model_timeline_hle.png and outputs/model_timeline_hle.pdf")

    plt.close(fig)

    return sota_models


def create_hle_style_v2(model_data: list[dict], human_perf: float):
    """Create HLE-style timeline v2 - cleaner with better label positioning."""

    # Compute SOTA frontier
    sota_models = compute_sota_frontier(model_data)
    sota_model_names = {m["model"] for m in sota_models}

    # Setup figure
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica Neue', 'DejaVu Sans'],
        'font.size': 10,
    })

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    has_logos = LOGOS_DIR.exists() and any(
        (LOGOS_DIR / f).exists() for f in COMPANY_LOGOS.values()
    )

    GREY = "#C0C0C0"
    SOTA_LINE_COLOR = "#3B82F6"

    sorted_models = sorted(model_data, key=lambda x: (x["date"], -x["performance"]))

    # Determine label positions (above or below) based on clustering
    label_positions = {}
    for i, m in enumerate(sorted_models):
        # Default: SOTA above, non-SOTA below
        if m["model"] in sota_model_names:
            label_positions[m["model"]] = "above"
        else:
            label_positions[m["model"]] = "below"

    # Plot non-SOTA models first
    for m in sorted_models:
        if m["model"] in sota_model_names:
            continue

        date = m["date"]
        perf = m["performance"]
        company = m["company"]
        is_closed = m["is_closed"]

        # Circle style
        linestyle = "-" if is_closed else (0, (4, 2))

        if has_logos:
            logo = get_logo_image(company, zoom=0.025)
            if logo:
                ab = AnnotationBbox(logo, (mdates.date2num(date), perf),
                                   frameon=True,
                                   bboxprops=dict(
                                       facecolor="white",
                                       edgecolor=GREY,
                                       linewidth=1.5,
                                       linestyle=linestyle,
                                       boxstyle="circle,pad=0.12"
                                   ),
                                   zorder=3)
                ax.add_artist(ab)
        else:
            ax.scatter([date], [perf], c="white", s=180, marker="o",
                      edgecolors=GREY, linewidths=1.5, zorder=3)

        # Label
        pos = label_positions[m["model"]]
        offset = (0, 14) if pos == "above" else (0, -14)
        va = "bottom" if pos == "above" else "top"

        ax.annotate(
            m["display_name"],
            (date, perf),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
            color=GREY,
            ha="center",
            va=va,
            fontweight="medium",
        )

    # Plot SOTA models
    for m in sota_models:
        date = m["date"]
        perf = m["performance"]
        company = m["company"]
        is_closed = m["is_closed"]
        color = COMPANY_COLORS.get(company, "#666666")

        linestyle = "-" if is_closed else (0, (4, 2))

        if has_logos:
            logo = get_logo_image(company, zoom=0.030)
            if logo:
                ab = AnnotationBbox(logo, (mdates.date2num(date), perf),
                                   frameon=True,
                                   bboxprops=dict(
                                       facecolor="white",
                                       edgecolor=color,
                                       linewidth=2.5,
                                       linestyle=linestyle,
                                       boxstyle="circle,pad=0.12"
                                   ),
                                   zorder=5)
                ax.add_artist(ab)
        else:
            ax.scatter([date], [perf], c="white", s=220, marker="o",
                      edgecolors=color, linewidths=2.5, zorder=5)

        # Label above for SOTA
        ax.annotate(
            m["display_name"],
            (date, perf),
            xytext=(0, 16),
            textcoords="offset points",
            fontsize=9,
            color=color,
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # SOTA frontier line
    if len(sota_models) > 1:
        sota_dates = [m["date"] for m in sota_models]
        sota_perfs = [m["performance"] for m in sota_models]
        ax.plot(sota_dates, sota_perfs,
                color=SOTA_LINE_COLOR,
                linewidth=2,
                linestyle="--",
                alpha=0.6,
                zorder=2)

    # Axis setup
    min_date = datetime(2024, 8, 1)
    max_date = datetime(2026, 2, 1)
    all_perfs = [m["performance"] for m in model_data]

    ax.set_xlim(min_date, max_date)
    ax.set_ylim(-2, max(human_perf, max(all_perfs)) * 1.12)

    # Human line
    ax.axhline(y=human_perf, color="#E85D75", linestyle="--", linewidth=2, alpha=0.4, zorder=1)

    # X-axis with month labels
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))

    def custom_formatter(x, pos):
        date = mdates.num2date(x)
        if date.month in [9, 11] and date.year == 2024:
            return f"{date.strftime('%b')}\n{date.year}"
        elif date.month == 1:
            return f"Jan\n{date.year}"
        else:
            return date.strftime("%b")

    ax.xaxis.set_major_formatter(plt.FuncFormatter(custom_formatter))

    # Y-axis
    ax.set_ylabel("Task Success Rate (%)", fontsize=11, fontweight="bold", labelpad=10)

    # Right y-axis
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.tick_params(axis="y", labelsize=9, colors="#888888")
    ax2.spines["right"].set_color("#DDDDDD")

    # Grid
    ax.yaxis.grid(True, alpha=0.25, linestyle="-", linewidth=0.5, color="#E0E0E0", zorder=0)
    ax.set_axisbelow(True)

    # Spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#DDDDDD")
    ax.spines["bottom"].set_color("#DDDDDD")
    ax2.spines["top"].set_visible(False)

    ax.tick_params(axis="both", colors="#888888")

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor="white", edgecolor="#666666", linewidth=2,
                      linestyle="-", label="Closed Source"),
        mpatches.Patch(facecolor="white", edgecolor="#666666", linewidth=2,
                      linestyle="--", label="Open Source"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=9,
              framealpha=0.95, edgecolor="#EEEEEE")

    fig.tight_layout()

    fig.savefig(OUTPUT_DIR / "model_timeline_hle_v2.png", dpi=300, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    fig.savefig(OUTPUT_DIR / "model_timeline_hle_v2.pdf", bbox_inches="tight",
                facecolor="white", edgecolor="none")
    print(f"Saved: outputs/model_timeline_hle_v2.png and outputs/model_timeline_hle_v2.pdf")

    plt.close(fig)


def create_minimal_figure(model_data: list[dict], human_perf: float, show_sota_line: bool = True, use_colored_bg: bool = True):
    """Create minimal figure - just logos, always with human line, optionally with SOTA line."""

    sota_models = compute_sota_frontier(model_data)
    sota_model_names = {m["model"] for m in sota_models}

    # Avenir Next is registered at weight 700 (bold), Avenir at 400 (regular)
    plt.rcParams.update({
        'font.family': 'Avenir Next',
        'font.size': 12,
        'image.interpolation': 'lanczos',  # High-quality interpolation for images
        'pdf.fonttype': 42,  # TrueType fonts in PDF for better quality
    })

    fig, ax = plt.subplots(figsize=(14, 3))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")  # Will be overridden below if use_colored_bg is True

    has_logos = LOGOS_DIR.exists() and any(
        (LOGOS_DIR / f).exists() for f in COMPANY_LOGOS.values()
    )

    GREY = "#C0C0C0"
    SOTA_LINE_COLOR = "#3B82F6"

    sorted_models = sorted(model_data, key=lambda x: (x["date"], -x["performance"]))

    # Plot non-SOTA models (with reduced opacity)
    NON_SOTA_ALPHA = 0.5  # 0.7 transparency = 0.5 alpha
    for m in sorted_models:
        if m["model"] in sota_model_names:
            continue

        date = m["date"]
        perf = m["performance"]
        company = m["company"]

        if has_logos:
            logo = get_logo_image(company, zoom=0.028)
            if logo:
                # Apply transparency to non-SOTA logos
                logo.image.set_alpha(NON_SOTA_ALPHA)
                # No frame, just the logo
                ab = AnnotationBbox(logo, (mdates.date2num(date), perf),
                                   frameon=False,
                                   zorder=3)
                ax.add_artist(ab)
        else:
            ax.scatter([date], [perf], c=GREY, s=150, marker="o",
                      edgecolors="white", linewidths=1.5, alpha=NON_SOTA_ALPHA, zorder=3)

    # Plot SOTA models (full color logos, no border)
    for m in sota_models:
        date = m["date"]
        perf = m["performance"]
        company = m["company"]

        if has_logos:
            logo = get_logo_image(company, zoom=0.038)
            if logo:
                ab = AnnotationBbox(logo, (mdates.date2num(date), perf),
                                   frameon=False,
                                   zorder=5)
                ax.add_artist(ab)
        else:
            color = COMPANY_COLORS.get(company, "#666666")
            ax.scatter([date], [perf], c=color, s=220, marker="o",
                      edgecolors="white", linewidths=2, zorder=5)

    # SOTA frontier line (dotted) - draw segments between logos, not through them
    if show_sota_line and len(sota_models) > 1:
        sota_dates = [mdates.date2num(m["date"]) for m in sota_models]
        sota_perfs = [m["performance"] for m in sota_models]

        # Draw line segments between each pair, stopping short of logo centers
        logo_radius_x = 10  # Approximate radius in x (date) units
        logo_radius_y = 3  # Approximate radius in y (perf) units

        for i in range(len(sota_models) - 1):
            x1, y1 = sota_dates[i], sota_perfs[i]
            x2, y2 = sota_dates[i + 1], sota_perfs[i + 1]

            # Calculate direction vector
            dx = x2 - x1
            dy = y2 - y1
            length = np.sqrt(dx**2 + dy**2)

            if length > 0:
                # Normalize and scale by logo radius
                ux, uy = dx / length, dy / length

                # Start point: move away from first logo center
                start_x = x1 + ux * logo_radius_x
                start_y = y1 + uy * logo_radius_y

                # End point: stop before second logo center
                end_x = x2 - ux * logo_radius_x
                end_y = y2 - uy * logo_radius_y

                ax.plot([start_x, end_x], [start_y, end_y],
                        color=SOTA_LINE_COLOR,
                        linewidth=2,
                        linestyle="--",
                        alpha=0.6,
                        zorder=2)

    # Human performance line (dotted) - always shown
    ax.axhline(y=human_perf, color="#C0392B", linestyle="--", linewidth=2.5, alpha=0.7, zorder=1)

    # Axis setup
    min_date = datetime(2024, 8, 1)
    max_date = datetime(2026, 2, 1)
    all_perfs = [m["performance"] for m in model_data]

    ax.set_xlim(min_date, max_date)
    ax.set_ylim(-2, max(human_perf, max(all_perfs)) * 1.12)

    # X-axis: months with years at bottom
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))

    def month_formatter(x, pos):
        date = mdates.num2date(x)
        return date.strftime("%b")

    ax.xaxis.set_major_formatter(plt.FuncFormatter(month_formatter))

    # Add year labels below at specific positions
    year_positions = [
        (datetime(2024, 11, 1), "2024"),
        (datetime(2025, 7, 1), "2025"),
        (datetime(2026, 1, 1), "2026"),
    ]
    for date, year in year_positions:
        ax.text(date, -8, year, ha="center", va="top", fontsize=12,
                fontweight="bold", color="#555555", transform=ax.transData)

    # Y-axis
    ax.set_ylabel("Task Success Rate (%)", fontsize=13, fontweight="bold", labelpad=10)

    # Right y-axis (same scale)
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.tick_params(axis="y", labelsize=11, colors="#888888")
    ax2.spines["right"].set_color("#DDDDDD")

    # Color scheme based on use_colored_bg
    if use_colored_bg:
        BACKGROUND = "#FFFBF5"  # Warm cream/ivory
        GRID_COLOR = "#E8DDD4"  # Warm taupe for grid
        SPINE_COLOR = "#C9B8A8"  # Muted warm brown
        TEXT_COLOR = "#6B5B4F"  # Warm dark brown
    else:
        BACKGROUND = "white"
        GRID_COLOR = "#E0E0E0"  # Light gray for grid
        SPINE_COLOR = "#CCCCCC"  # Light gray
        TEXT_COLOR = "#666666"  # Medium gray

    ax.set_facecolor(BACKGROUND)

    # Grid - both horizontal and vertical lines
    ax.yaxis.grid(True, alpha=0.6, linestyle="-", linewidth=0.5, color=GRID_COLOR, zorder=0)
    ax.xaxis.grid(True, alpha=0.4, linestyle="-", linewidth=0.5, color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)

    # Spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax2.spines["top"].set_visible(False)

    ax.tick_params(axis="both", colors=TEXT_COLOR, labelsize=11)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.15)  # Room for year labels

    # Save with appropriate suffix (white figure background, colored plot interior only)
    suffix = ""
    if not show_sota_line:
        suffix += "_no_sota"
    if not use_colored_bg:
        suffix += "_white"
    fig.savefig(OUTPUT_DIR / f"model_timeline_minimal{suffix}.png", dpi=300, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    fig.savefig(OUTPUT_DIR / f"model_timeline_minimal{suffix}.pdf", dpi=300, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    print(f"Saved: outputs/model_timeline_minimal{suffix}.png and outputs/model_timeline_minimal{suffix}.pdf")

    plt.close(fig)


def main() -> None:
    avg_completions, human_perf = load_data()
    model_data = prepare_model_data(avg_completions)

    # Print summary
    print("\n" + "=" * 85)
    print(f"{'Model':<40} {'Company':<12} {'Date':<12} {'Perf':>8} {'Type':<8}")
    print("=" * 85)
    for m in model_data:
        type_str = "Closed" if m["is_closed"] else "Open"
        print(f"{m['display_name']:<40} {m['company']:<12} {m['date'].strftime('%Y-%m-%d'):<12} {m['performance']:>8.2f} {type_str:<8}")
    print("-" * 85)
    print(f"{'Human Expert':<40} {'':<12} {'':<12} {human_perf:>8.2f}")
    print("=" * 85)

    # Compute and print SOTA frontier
    sota_models = compute_sota_frontier(model_data)
    print("\nSOTA Frontier (monotonically increasing):")
    for m in sota_models:
        print(f"  {m['date'].strftime('%Y-%m-%d')}: {m['display_name']} ({m['performance']:.1f}%)")

    print("\nCreating HLE-style figures...")
    create_hle_style_figure(model_data, human_perf)
    create_hle_style_v2(model_data, human_perf)
    # Colored background versions
    create_minimal_figure(model_data, human_perf, show_sota_line=True, use_colored_bg=True)
    create_minimal_figure(model_data, human_perf, show_sota_line=False, use_colored_bg=True)
    # White background versions
    create_minimal_figure(model_data, human_perf, show_sota_line=True, use_colored_bg=False)
    create_minimal_figure(model_data, human_perf, show_sota_line=False, use_colored_bg=False)

    print("\nDone! Check outputs/ directory for figures.")


if __name__ == "__main__":
    main()
