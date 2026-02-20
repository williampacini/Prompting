from pathlib import Path
from collections import defaultdict
import json
import numpy as np
import matplotlib.pyplot as plt

import tiktoken  # REQUIRED

# ===================== CONFIG =====================

OUTPUTS_DIR = Path("outputs_")
SAVE_DIR = Path("outputs_/token_turn_stats/lineplots")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# GPT-OSS proxy tokenizer
TOKENIZER = tiktoken.get_encoding("o200k_harmony")

# ===================== HELPERS =====================

def is_multiturn(task_name: str) -> bool:
    return "multiturn" in task_name.lower()

def is_valid_experiment(task_name: str) -> bool:
    # Exclude legacy / debug experiments
    return "old" not in task_name.lower()

def load_json_readonly(path: Path):
    with open(path, "r") as f:
        return json.load(f)

def count_tokens_from_responses(responses):
    """
    Count tokens from assistant-generated code blocks only.
    """
    total = 0
    for turn in responses:
        for code in turn.get("code_blocks", []):
            total += len(TOKENIZER.encode(code))
    return total

def count_turns_from_responses(responses):
    """
    Each assistant code generation = one turn.
    """
    return sum(1 for turn in responses if "code_blocks" in turn)

# ===================== COLLECT STATS =====================

stats = defaultdict(lambda: {
    "singleturn": {"all": [], "success": [], "failure": []},
    "multiturn": {"all": [], "success": [], "failure": []},
})

for model_dir in OUTPUTS_DIR.iterdir():
    if not model_dir.is_dir():
        continue

    model = model_dir.name

    for task_dir in model_dir.iterdir():
        if not task_dir.is_dir():
            continue
        if not is_valid_experiment(task_dir.name):
            continue

        mode = "multiturn" if is_multiturn(task_dir.name) else "singleturn"

        for trial_dir in task_dir.iterdir():
            if not trial_dir.is_dir():
                continue
            if not trial_dir.name.startswith("trial"):
                continue

            responses_path = trial_dir / "all_responses.json"
            if not responses_path.exists():
                continue

            responses = load_json_readonly(responses_path)
            success = (
                "taskcompleted_1" in trial_dir.name
                or "taskcompleted_True" in trial_dir.name
            )

            if mode == "singleturn":
                tokens = count_tokens_from_responses(responses)
                stats[model][mode]["all"].append(tokens)
                stats[model][mode]["success" if success else "failure"].append(tokens)
            else:
                turns = count_turns_from_responses(responses)
                stats[model][mode]["all"].append(turns)
                stats[model][mode]["success" if success else "failure"].append(turns)

# ===================== PLOTTING =====================

def plot_line_distribution(data_by_model, xlabel, title, save_path, bins=40):
    all_vals = np.concatenate(
        [np.array(v) for v in data_by_model.values() if len(v) > 0]
    )
    if len(all_vals) == 0:
        return

    lo, hi = all_vals.min(), all_vals.max()
    edges = np.linspace(lo, hi, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    plt.figure(figsize=(8, 5))

    for model, values in data_by_model.items():
        if not values:
            continue
        counts, _ = np.histogram(values, bins=edges, density=True)
        plt.plot(centers, counts, label=model, linewidth=2)

    plt.xlabel(xlabel)
    plt.ylabel("Probability density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# ---- Non-multiturn: token distributions ----

for split in ["all", "success", "failure"]:
    plot_line_distribution(
        {m: stats[m]["singleturn"][split] for m in stats},
        xlabel="Generated tokens (o200k_base)",
        title=f"Non-multiturn token distribution ({split})",
        save_path=SAVE_DIR / f"non_multiturn_tokens_{split}.png",
    )

# ---- Multiturn: turn-count distributions ----

for split in ["all", "success", "failure"]:
    data = {
        m: stats[m]["multiturn"][split]
        for m in stats
        if stats[m]["multiturn"][split]
    }
    if not data:
        continue

    max_turns = max(max(v) for v in data.values())
    bins = np.arange(1, max_turns + 2)

    plt.figure(figsize=(8, 5))

    for model, values in data.items():
        counts, edges = np.histogram(values, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        plt.plot(centers, counts, label=model, linewidth=2)

    plt.xlabel("Number of turns")
    plt.ylabel("Probability density")
    plt.title(f"Multiturn turn-count distribution ({split})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(SAVE_DIR / f"multiturn_turns_{split}.png")
    plt.close()

print(f"Saved line plots to {SAVE_DIR}")
