import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the raw data
file_path = 'scripts/generate_plots/CodeGen - Eval_Matrix_Task_Completions.csv'
df_raw = pd.read_csv(file_path, header=None)

# 2. Parse Multi-level Headers
# Row 0 contains Task Names, Row 1 contains Abstraction Tiers/Types
task_row = df_raw.iloc[0]
type_row = df_raw.iloc[1]

current_task = None
clean_columns = []
for task, col_type in zip(task_row, type_row):
    # Update current task context when a new task name appears
    if pd.notna(task) and task not in ['Model', 'Type', 'Sum']:
        current_task = task
    
    # Create unique column names: "TaskName_Tier"
    if current_task and pd.notna(col_type) and col_type not in ['Model', 'Type', 'Sum']:
        clean_columns.append(f"{current_task}_{col_type}")
    else:
        clean_columns.append(col_type)

# 3. Clean the DataFrame
df = df_raw.iloc[2:20].copy() # Data starts at row 2, exclude anything past row 20
df.columns = clean_columns
df = df[df['Model'].notna()] # Filter out empty rows

# Convert strings to numeric, cleaning '%', '-' and handling NaNs
for col in df.columns:
    if col not in ['Model', 'Type']:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace('%', '').replace('-', '0'), errors='coerce')

# Filter for the main high-performing model families
df['Family'] = df['Model'].apply(lambda x: x.split('/')[0] if '/' in str(x) else str(x))
main_families = ['google', 'openai', 'anthropic']
df_main = df[df['Family'].isin(main_families)].copy()

# Set aesthetics
sns.set_theme(style="whitegrid")

# --- FIGURE 1: ABSTRACTION COLLAPSE ---
tasks_tier = ["Cube Lift", "Cube Stack", "Spill Wipe", "Peg Insert"]
tiers = ['P', 'NP', 'L', 'L/NE']
plot1_data = []

for idx, row in df_main.iterrows():
    for tier in tiers:
        vals = [row[f"{t}_{tier}"] for t in tasks_tier if f"{t}_{tier}" in df.columns]
        avg = np.nanmean(vals)
        plot1_data.append({'Family': row['Family'], 'Tier': tier, 'Success Rate': avg})

df_p1 = pd.DataFrame(plot1_data)
df_p1['Tier'] = pd.Categorical(df_p1['Tier'], categories=tiers, ordered=True)

plt.figure(figsize=(8, 5))
sns.lineplot(data=df_p1, x='Tier', y='Success Rate', hue='Family', marker='o', linewidth=2.5)
plt.title('Performance Collapse Across Abstraction Tiers', fontsize=14)
plt.ylabel('Average Success Rate (%)')
plt.xlabel('Abstraction Level (High -> Low)')
plt.savefig('abstraction_collapse.png', dpi=300)

# --- FIGURE 2: VLM vs VDM (FEEDBACK MODALITY) ---
tasks_all = ["Cube Lift", "Cube Stack", "Spill Wipe", "Peg Insert", "Two Arm Lift"]
plot2_data = []
for t in tasks_all:
    m_col, vdm_col = f"{t}_M", f"{t}_VDM"
    if m_col in df.columns and vdm_col in df.columns:
        plot2_data.append({'Task': t, 'Modality': 'VLM (Direct)', 'Success Rate': df_main[m_col].mean()})
        plot2_data.append({'Task': t, 'Modality': 'VDM (Linguistic)', 'Success Rate': df_main[vdm_col].mean()})

df_p2 = pd.DataFrame(plot2_data)
plt.figure(figsize=(10, 5))
sns.barplot(data=df_p2, x='Task', y='Success Rate', hue='Modality', palette='muted')
plt.title('Feedback Modality: Linguistic (VDM) vs Multimodal (VLM)', fontsize=14)
plt.xticks(rotation=15)
plt.ylabel('Success Rate (%)')
plt.savefig('vlm_vs_vdm.png', dpi=300)

# --- FIGURE 3: MULTI-TURN SCALING ---
plot4_data = []
common_tasks = ["Cube Lift", "Cube Stack", "Spill Wipe", "Cube Re-Stack", "Two Arm Lift"]
for idx, row in df_main.iterrows():
    for variant in ['MT', 'M', 'VDM']:
        avg = np.nanmean([row[f"{t}_{variant}"] for t in common_tasks if f"{t}_{variant}" in df.columns])
        plot4_data.append({'Variant': variant, 'Success Rate': avg})

df_p4 = pd.DataFrame(plot4_data)
plt.figure(figsize=(8, 6))
sns.boxplot(data=df_p4, x='Variant', y='Success Rate', palette='pastel', showfliers=False)
sns.stripplot(data=df_p4, x='Variant', y='Success Rate', color='.3', alpha=0.6)
plt.title('Multi-turn Convergence Rates', fontsize=14)
plt.ylabel('Success Rate (%)')
plt.savefig('multiturn_scaling.png', dpi=300)

print("Visualization complete. 4 figures saved to local directory.")