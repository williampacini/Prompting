import os
import argparse
import re
import statistics

def parse_summary_file(file_path):
    data = {}
    try:
        with open(file_path, 'r') as f:
            content = f.read()
            
            # Extract Reward
            # reward_match = re.search(r"Reward:\s*([\d\.]+)", content)
            reward_match = re.search(
                r"Reward:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
                content
            )
            if reward_match:
                data['reward'] = float(reward_match.group(1))
            
            # Extract Task Completed
            task_completed_match = re.search(r"Task Completed:\s*(True|False)", content)
            if task_completed_match:
                data['task_completed'] = task_completed_match.group(1) == 'True'
            
            # Extract Num Regenerations
            num_regenerations_match = re.search(r"Num Regenerations:\s*(\d+)", content)
            if num_regenerations_match:
                data['num_regenerations'] = int(num_regenerations_match.group(1))
                
            # Extract Num Finishes
            num_finishes_match = re.search(r"Num Finishes:\s*(\d+)", content)
            if num_finishes_match:
                data['num_finishes'] = int(num_finishes_match.group(1))
                
            # Extract Num Code Blocks
            num_code_blocks_match = re.search(r"Num Code Blocks:\s*(\d+)", content)
            if num_code_blocks_match:
                data['num_code_blocks'] = int(num_code_blocks_match.group(1))
                
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None
    return data

def main():
    parser = argparse.ArgumentParser(description="Compile summaries from trial folders.")
    parser.add_argument("output_folder", help="Path to the output folder containing trial directories")
    args = parser.parse_args()

    output_folder = os.path.abspath(args.output_folder)
    summaries_file_path = os.path.join(output_folder, "summaries.txt")

    if os.path.exists(summaries_file_path):
        print(f"summaries.txt already exists in {output_folder}")
        return

    trial_dirs = [d for d in os.listdir(output_folder) if os.path.isdir(os.path.join(output_folder, d)) and d.startswith("trial_")]
    
    if not trial_dirs:
        print("No trial directories found.")
        return

    total_trials = len(trial_dirs)
    rewards = []
    task_completed_count = 0
    sandbox_success_count = 0
    code_blocks = []
    regenerations = []
    finishes = []

    for trial_dir in trial_dirs:
        summary_path = os.path.join(output_folder, trial_dir, "summary.txt")
        if os.path.exists(summary_path):
            data = parse_summary_file(summary_path)
            if data:
                rewards.append(data.get('reward', 0.0))
                if data.get('task_completed', False):
                    task_completed_count += 1
                
                # Check sandbox_rc from folder name
                sandbox_rc_match = re.search(r"sandboxrc_(\d+)", trial_dir)
                if sandbox_rc_match:
                    if int(sandbox_rc_match.group(1)) == 0:
                        sandbox_success_count += 1
                
                code_blocks.append(data.get('num_code_blocks', 0))
                regenerations.append(data.get('num_regenerations', 0))
                finishes.append(data.get('num_finishes', 0))

    if not rewards:
        print("No valid summary data found.")
        return

    # Calculate statistics
    avg_reward = statistics.mean(rewards)
    success_rate = sandbox_success_count / total_trials
    avg_code_blocks = statistics.mean(code_blocks) if code_blocks else 0.0
    avg_regenerations = statistics.mean(regenerations) if regenerations else 0.0
    avg_finishes = statistics.mean(finishes) if finishes else 0.0

    # formatting the output content
    # Model deduction: parent of env folder
    # e.g. .../outputs/gcp_google_gemini-3-pro-preview/env_name
    # provider_model_str = gcp_google_gemini-3-pro-preview
    
    parent_dir = os.path.dirname(output_folder)
    model_dir_name = os.path.basename(parent_dir)
    
    # Try to convert "gcp_google_gemini-3-pro-preview" to "gcp/google/gemini-3-pro-preview"
    parts = model_dir_name.split('_')
    if len(parts) >= 3:
        model_name = f"{parts[0]}/{parts[1]}/{'_'.join(parts[2:])}"
    else:
        model_name = model_dir_name

    env_name = os.path.basename(output_folder)
    config_path = f"env_configs/{env_name}.yaml"
    
    # Git commit - try to get it, else Unknown
    try:
        # Assuming script is run from repo root or we can find it
        # But we are running in HyRL/scripts, so repo root is ../
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # Actually, let's just assume we run git command in the current working directory which is usually repo root
        # Or change cwd to repo root
        import subprocess
        result = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=repo_root, capture_output=True, text=True)
        git_commit = result.stdout.strip()
        
        result_dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=repo_root, capture_output=True, text=True)
        is_dirty = bool(result_dirty.stdout.strip())
        git_info = f"{git_commit} (Dirty: {is_dirty})"
    except:
        git_info = "Unknown"

    # Elapsed time - cannot calculate from summaries easily without start/end times in them
    # We will leave it as N/A or calculate sum if we had duration. 
    # Since we don't have duration in the extracted fields, we'll put "N/A"
    elapsed_time = "N/A"

    output_content = f"""Model: {model_name}
Config Path: {config_path}
Git Commit: {git_info}
Total number of trials: {total_trials}
Code generation success rate / Average reward / Task completed: 
{success_rate:.3f}/{avg_reward:.3f}/{task_completed_count}
Average code blocks: {avg_code_blocks:.3f}
Average regenerations: {avg_regenerations:.3f}
Average finishes: {avg_finishes:.3f}
Elapsed time: {elapsed_time}
"""

    with open(summaries_file_path, 'w') as f:
        f.write(output_content)
    
    print(f"Successfully compiled summaries to {summaries_file_path}")

if __name__ == "__main__":
    main()

