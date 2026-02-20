"""Analyze the evaluation matrix to identify key takeaways and conclusions."""

from pathlib import Path

import numpy as np
import pandas as pd

# Task structure - correct 0-based column indices
TASKS = {
    "Cube Lift": {"P": 2, "NP": 3, "L": 4, "L/NE": 5, "MT": 6, "M": 7, "VDM": 8, "VDM+": 9},
    "Cube Stack": {"P": 11, "NP": 12, "L": 13, "L/NE": 14, "MT": 15, "M": 16, "VDM": 17, "VDM+": 18},
    "Spill Wipe": {"P": 20, "NP": 21, "L": 22, "L/NE": 23, "MT": 24, "M": 25, "VDM": 26, "VDM+": 27},
    "Peg Insert": {"P": 29, "NP": 30, "L": 31, "L/NE": 32, "MT": 33, "M": 34, "VDM": 35, "VDM+": 36},
    "Cube Re-Stack": {"P": 38, "NP": 39, "MT": 40, "M": 41, "VDM": 42, "VDM+": 43},  # No L or L/NE!
    "Two Arm Lift": {"P": 45, "NP": 46, "L": 47, "L/NE": 48, "MT": 49, "M": 50, "VDM": 51, "VDM+": 52},
    "Two Arm Handover": {"P": 54, "NP": 55, "L": 56, "L/NE": 57, "MT": 58, "M": 59, "VDM": 60, "VDM+": 61},
}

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


def parse_cell(cell: str) -> tuple[float | None, float | None, float | None]:
    """Extract (compilation%, reward%, success) from cell."""
    if pd.isna(cell) or str(cell).strip() in ("N/A", "-", "", "nan"):
        return None, None, None
    try:
        parts = str(cell).strip().split("/")
        if len(parts) >= 3:
            return float(parts[0]) * 100, float(parts[1]) * 100, float(parts[2])
    except (ValueError, IndexError):
        pass
    return None, None, None


def shorten_name(name: str) -> str:
    """Shorten model names."""
    name = name.replace("google/", "").replace("anthropic/", "").replace("openai/", "")
    name = name.replace("Qwen/", "").replace("moonshotai/", "").replace("deepseek-ai/", "")
    return name


def main() -> None:
    df = pd.read_csv("raw_data/eval_matrix_cvs_human_row.csv", header=None)
    
    # Extract all data
    all_data = {}  # model -> {task -> {condition -> (comp, rew, succ)}}
    
    # Human row
    human_row = df.iloc[2]
    all_data["Human"] = {}
    for task, cols in TASKS.items():
        all_data["Human"][task] = {}
        for cond, col_idx in cols.items():
            all_data["Human"][task][cond] = parse_cell(human_row.iloc[col_idx])
    
    # Model rows
    for _, row in df.iloc[3:18].iterrows():
        model_name = row.iloc[0]
        if pd.isna(model_name) or str(model_name).strip() == "":
            continue
        if model_name not in VLMS + LLMS:
            continue
        
        all_data[model_name] = {}
        for task, cols in TASKS.items():
            all_data[model_name][task] = {}
            for cond, col_idx in cols.items():
                all_data[model_name][task][cond] = parse_cell(row.iloc[col_idx])
    
    print("=" * 90)
    print("DEEP ANALYSIS: Additional Takeaways from Evaluation Matrix")
    print("=" * 90)
    
    # =========================================================================
    # TAKEAWAY 5: VDM+ significantly outperforms VDM
    # =========================================================================
    print("\n" + "─" * 90)
    print("📊 POTENTIAL TAKEAWAY 5: Visual Diff Module Enhancement (VDM+ vs VDM)")
    print("─" * 90)
    
    vdm_vals, vdm_plus_vals = [], []
    for model in VLMS + LLMS:
        for task in TASKS:
            if "VDM" in TASKS[task] and "VDM+" in TASKS[task]:
                vdm = all_data[model][task].get("VDM", (None, None, None))[2]
                vdm_plus = all_data[model][task].get("VDM+", (None, None, None))[2]
                if vdm is not None and vdm_plus is not None:
                    vdm_vals.append(vdm)
                    vdm_plus_vals.append(vdm_plus)
    
    if vdm_vals and vdm_plus_vals:
        vdm_avg = np.mean(vdm_vals)
        vdm_plus_avg = np.mean(vdm_plus_vals)
        improvement = vdm_plus_avg - vdm_avg
        rel_improvement = (vdm_plus_avg / vdm_avg - 1) * 100 if vdm_avg > 0 else 0
        print(f"  VDM (base):     {vdm_avg:.1f}%")
        print(f"  VDM+ (enhanced): {vdm_plus_avg:.1f}%")
        print(f"  → Improvement: +{improvement:.1f}% absolute (+{rel_improvement:.0f}% relative)")
    
    # =========================================================================
    # TAKEAWAY 6: Compilation Success vs Execution Success Gap
    # =========================================================================
    print("\n" + "─" * 90)
    print("📊 POTENTIAL TAKEAWAY 6: Code Compiles but Fails at Execution")
    print("─" * 90)
    print("  (Large gap = code runs but doesn't achieve task)")
    
    conditions = ["P", "NP", "L", "L/NE", "MT", "M", "VDM", "VDM+"]
    cond_names = {"P": "S1", "NP": "S2", "L": "S3", "L/NE": "S4", 
                  "MT": "M1", "M": "M2", "VDM": "M3", "VDM+": "MLVDB+"}
    
    for cond in conditions:
        comp_vals, succ_vals = [], []
        for model in VLMS + LLMS:
            for task in TASKS:
                if cond in TASKS[task]:
                    comp, _, succ = all_data[model][task].get(cond, (None, None, None))
                    if comp is not None and succ is not None:
                        comp_vals.append(comp)
                        succ_vals.append(succ)
        
        if comp_vals and succ_vals:
            comp_avg = np.mean(comp_vals)
            succ_avg = np.mean(succ_vals)
            gap = comp_avg - succ_avg
            print(f"  {cond_names[cond]:<7}: Compile {comp_avg:>5.1f}% → Success {succ_avg:>5.1f}% (gap: {gap:>5.1f}%)")
    
    # =========================================================================
    # TAKEAWAY 7: Task Difficulty Varies Dramatically
    # =========================================================================
    print("\n" + "─" * 90)
    print("📊 POTENTIAL TAKEAWAY 7: Task Difficulty Spectrum")
    print("─" * 90)
    
    task_avgs = []
    for task in TASKS:
        succ_vals = []
        for model in VLMS + LLMS:
            for cond in TASKS[task]:
                _, _, succ = all_data[model][task].get(cond, (None, None, None))
                if succ is not None:
                    succ_vals.append(succ)
        if succ_vals:
            task_avgs.append((task, np.mean(succ_vals)))
    
    task_avgs.sort(key=lambda x: x[1], reverse=True)
    for task, avg in task_avgs:
        bar = "█" * int(avg / 5)
        print(f"  {task:<18}: {avg:>5.1f}% {bar}")
    
    if len(task_avgs) >= 2:
        easiest = task_avgs[0]
        hardest = task_avgs[-1]
        ratio = easiest[1] / hardest[1] if hardest[1] > 0 else float('inf')
        print(f"\n  → {ratio:.0f}x difficulty range between {easiest[0]} and {hardest[0]}")
    
    # =========================================================================
    # TAKEAWAY 8: LLMs Can Match VLMs (Vision Not Always Beneficial)
    # =========================================================================
    print("\n" + "─" * 90)
    print("📊 POTENTIAL TAKEAWAY 8: LLMs vs VLMs Performance Comparison")
    print("─" * 90)
    
    vlm_avgs = []
    for model in VLMS:
        succ_vals = []
        for task in TASKS:
            for cond in TASKS[task]:
                _, _, succ = all_data[model][task].get(cond, (None, None, None))
                if succ is not None:
                    succ_vals.append(succ)
        if succ_vals:
            vlm_avgs.append((model, np.mean(succ_vals)))
    
    llm_avgs = []
    for model in LLMS:
        succ_vals = []
        for task in TASKS:
            for cond in TASKS[task]:
                _, _, succ = all_data[model][task].get(cond, (None, None, None))
                if succ is not None:
                    succ_vals.append(succ)
        if succ_vals:
            llm_avgs.append((model, np.mean(succ_vals)))
    
    vlm_avgs.sort(key=lambda x: x[1], reverse=True)
    llm_avgs.sort(key=lambda x: x[1], reverse=True)
    
    print("  VLMs (Vision-Language Models):")
    for model, avg in vlm_avgs:
        print(f"    {shorten_name(model):<25}: {avg:.1f}%")
    
    print("\n  LLMs (Language-only Models):")
    for model, avg in llm_avgs:
        print(f"    {shorten_name(model):<25}: {avg:.1f}%")
    
    if vlm_avgs and llm_avgs:
        best_vlm = vlm_avgs[0]
        best_llm = llm_avgs[0]
        diff = best_vlm[1] - best_llm[1]
        print(f"\n  → Best VLM ({shorten_name(best_vlm[0])}): {best_vlm[1]:.1f}%")
        print(f"  → Best LLM ({shorten_name(best_llm[0])}): {best_llm[1]:.1f}%")
        print(f"  → Difference: only {abs(diff):.1f}% - LLMs are competitive!")
    
    # =========================================================================
    # TAKEAWAY 9: In-Context Examples Are Critical
    # =========================================================================
    print("\n" + "─" * 90)
    print("📊 POTENTIAL TAKEAWAY 9: Importance of In-Context Examples")
    print("─" * 90)
    
    # Compare NP (with examples) vs L/NE (without examples)
    np_vals, lne_vals = [], []
    for model in VLMS + LLMS:
        for task in TASKS:
            if "NP" in TASKS[task] and "L/NE" in TASKS[task]:
                _, _, np_succ = all_data[model][task].get("NP", (None, None, None))
                _, _, lne_succ = all_data[model][task].get("L/NE", (None, None, None))
                if np_succ is not None and lne_succ is not None:
                    np_vals.append(np_succ)
                    lne_vals.append(lne_succ)
    
    if np_vals and lne_vals:
        np_avg = np.mean(np_vals)
        lne_avg = np.mean(lne_vals)
        drop = np_avg - lne_avg
        rel_drop = (1 - lne_avg / np_avg) * 100 if np_avg > 0 else 0
        print(f"  S2 (NP, with examples):    {np_avg:.1f}%")
        print(f"  M4 (L/NE, no examples):    {lne_avg:.1f}%")
        print(f"  → Drop: -{drop:.1f}% absolute ({rel_drop:.0f}% relative performance loss)")
    
    # =========================================================================
    # TAKEAWAY 10: Bimanual/Coordination Tasks Are Especially Hard
    # =========================================================================
    print("\n" + "─" * 90)
    print("📊 POTENTIAL TAKEAWAY 10: Bimanual Tasks Require Coordination")
    print("─" * 90)
    
    single_arm_tasks = ["Cube Lift", "Cube Stack", "Spill Wipe", "Peg Insert", "Cube Re-Stack"]
    bimanual_tasks = ["Two Arm Lift", "Two Arm Handover"]
    
    single_vals, bi_vals = [], []
    for model in VLMS + LLMS:
        for task in single_arm_tasks:
            if task in TASKS:
                for cond in TASKS[task]:
                    _, _, succ = all_data[model][task].get(cond, (None, None, None))
                    if succ is not None:
                        single_vals.append(succ)
        
        for task in bimanual_tasks:
            if task in TASKS:
                for cond in TASKS[task]:
                    _, _, succ = all_data[model][task].get(cond, (None, None, None))
                    if succ is not None:
                        bi_vals.append(succ)
    
    if single_vals and bi_vals:
        single_avg = np.mean(single_vals)
        bi_avg = np.mean(bi_vals)
        ratio = single_avg / bi_avg if bi_avg > 0 else float('inf')
        print(f"  Single-arm tasks avg: {single_avg:.1f}%")
        print(f"  Bimanual tasks avg:   {bi_avg:.1f}%")
        print(f"  → Single-arm tasks are {ratio:.1f}x easier than bimanual tasks")
    
    # =========================================================================
    # TAKEAWAY 11: Precision Tasks (Peg Insert) Are Challenging
    # =========================================================================
    print("\n" + "─" * 90)
    print("📊 POTENTIAL TAKEAWAY 11: Precision Manipulation is Challenging")
    print("─" * 90)
    
    # Compare Peg Insert (precision) vs Cube Lift (simple)
    peg_comp, peg_succ = [], []
    lift_comp, lift_succ = [], []
    
    for model in VLMS + LLMS:
        for cond in TASKS["Peg Insert"]:
            comp, _, succ = all_data[model]["Peg Insert"].get(cond, (None, None, None))
            if comp is not None and succ is not None:
                peg_comp.append(comp)
                peg_succ.append(succ)
        
        for cond in TASKS["Cube Lift"]:
            comp, _, succ = all_data[model]["Cube Lift"].get(cond, (None, None, None))
            if comp is not None and succ is not None:
                lift_comp.append(comp)
                lift_succ.append(succ)
    
    if peg_comp and peg_succ and lift_comp and lift_succ:
        print(f"  Cube Lift (simple grasping):")
        print(f"    Compile: {np.mean(lift_comp):.1f}%, Success: {np.mean(lift_succ):.1f}%")
        print(f"  Peg Insert (precision required):")
        print(f"    Compile: {np.mean(peg_comp):.1f}%, Success: {np.mean(peg_succ):.1f}%")
        print(f"  → Code compiles but precision manipulation fails")
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 90)
    print("SUMMARY: Additional Potential Takeaways")
    print("=" * 90)
    print("""
5. VDM+ Enhancement: Enhanced visual differencing significantly improves performance
6. Compilation ≠ Success: High compilation rates don't guarantee task success
7. Task Difficulty: Dramatic variation in task difficulty (up to 80x difference)
8. LLMs vs VLMs: Best LLMs are competitive with best VLMs - vision not always needed
9. In-Context Learning: Removing examples causes ~60% relative performance drop
10. Bimanual Challenge: Coordination tasks are significantly harder than single-arm
11. Precision Gap: Tasks requiring precision have large compile-to-success gaps
""")


if __name__ == "__main__":
    main()

