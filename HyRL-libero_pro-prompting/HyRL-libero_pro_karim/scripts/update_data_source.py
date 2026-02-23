import pandas as pd

# List of parquet files to update
files_to_update = [
    "/mnt/amlfs-01/home/maxf/research/HyRL/output/franka_gptoss_rl/train.parquet",
    "/mnt/amlfs-01/home/maxf/research/HyRL/output/franka_gptoss_rl/test.parquet",
]

new_data_source = "hyrl/franka_pick_place"

for file_path in files_to_update:
    print(f"Processing {file_path}...")
    try:
        df = pd.read_parquet(file_path)
        df["data_source"] = new_data_source
        df.to_parquet(file_path, index=False)
        print("  Successfully updated and saved.")
    except FileNotFoundError:
        print(f"  Error: File not found at {file_path}. Skipping.")
    except Exception as e:
        print(f"  An unexpected error occurred: {e}")


print("\nUpdate script finished.")
