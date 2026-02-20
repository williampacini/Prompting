from pathlib import Path
from collections import defaultdict
import json
import argparse

import tiktoken  # REQUIRED

# ===================== CLI ARGUMENTS =====================
parser = argparse.ArgumentParser(description="Generate success rate plots")
parser.add_argument(
    "--np-vdm-only",
    action="store_true",
    help="Filter tasks to only include NP/VDM-specific criteria"
)
args = parser.parse_args()

# ===================== CONFIG =====================

OUTPUTS_DIR = Path("outputs_")
SAVE_DIR = Path("outputs_/token_turn_stats/success_rate_lineplots")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

# GPT-OSS proxy tokenizer
TOKENIZER = tiktoken.get_encoding("o200k_harmony")

# ===================== HELPERS =====================

def is_valid_experiment(task_name: str, np_vdm_only) -> bool:
    if not np_vdm_only:
        # Exclude legacy / debug experiments
        return "old" not in task_name.lower()
    else:
        task_lower = task_name.lower()
        if "old" in task_lower:
            return False
        
        # Criterion 1: multiturn + vdm, but not legacy
        has_multiturn_and_vdm = ("multiturn" in task_lower and "vdm" in task_lower)
        has_legacy = "legacy" in task_lower
        
        if has_multiturn_and_vdm and not has_legacy:
            return True
        
        # Criterion 2: doesn't contain any excluded terms
        excluded_terms = ["multiturn", "vdm", "legacy", "privileged", "reduced", "exampleless"]
        has_any_excluded = any(term in task_lower for term in excluded_terms)
        
        if not has_any_excluded:
            return True
        
        return False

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
    return len(responses)

# ===================== COLLECT STATS =====================

# Store (tokens, turns, success) tuples for each model
data_by_model = defaultdict(list)

for model_dir in OUTPUTS_DIR.iterdir():
    if not model_dir.is_dir():
        continue

    model = model_dir.name

    for task_dir in model_dir.iterdir():
        if not task_dir.is_dir():
            continue
        if not is_valid_experiment(task_dir.name, args.np_vdm_only):
            continue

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

            # Always use all_responses.json for both tokens and turns
            tokens = count_tokens_from_responses(responses)
            turns = count_turns_from_responses(responses)

            data_by_model[model].append((tokens, turns, success))

# ===================== SAVE DATA =====================

# Convert to regular dict and save as JSON
data_to_save = {
    model: [{"tokens": t, "turns": tr, "success": s} for t, tr, s in trials]
    for model, trials in data_by_model.items()
}

# Choose filename based on mode
if args.np_vdm_only:
    data_filename = "data_by_model_np_vdm.json"
else:
    data_filename = "data_by_model_all.json"

with open(SAVE_DIR / data_filename, "w") as f:
    json.dump(data_to_save, f, indent=2)

print(f"Saved data to {SAVE_DIR / data_filename}")
print(f"Filter mode: {'NP/VDM only' if args.np_vdm_only else 'All tasks (exclude old)'}")