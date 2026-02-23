# today's date 
TODAY_DATE=$(date +%Y%m%d)

# # privileged oracle
# MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly_privileged.yaml --output_dir ./outputs/franka_robosuite_nut_assembly_privileged_oracle_${TODAY_DATE} --use_oracle_code True 

# MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly_privileged.yaml --output_dir ./outputs/test_run --use_oracle_code True 

# # non privileged oracle
# MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly.yaml --output_dir ./outputs/franka_robosuite_nut_assembly_non_privileged_oracle_code_${TODAY_DATE} --use_oracle_code True 

# # privileged gpt oss 20b
# MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly_privileged.yaml --output_dir ./outputs/franka_robosuite_nut_assembly_privileged_gpt_oss_20b_${TODAY_DATE} --use_oracle_code False 

# # non privileged gpt oss 20b
# MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly.yaml --output_dir ./outputs/franka_robosuite_nut_assembly_non_privileged_gpt_oss_20b_${TODAY_DATE} --use_oracle_code False 

# # non privileged min help gpt oss 20b 
# MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly_reduced_api.yaml --output_dir ./outputs/franka_robosuite_nut_assembly_non_privileged_min_help_gpt_oss_20b_${TODAY_DATE} --use_oracle_code False 

# # non privileged min help exampleless gpt oss 20b 
# MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly_reduced_api_exampleless.yaml --output_dir ./outputs/franka_robosuite_nut_assembly_non_privileged_min_help_gpt_oss_20b_exampleless_${TODAY_DATE} --use_oracle_code False 

# # privileged qwen 2.5 coder 7b instruct
# MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly_privileged.yaml --output_dir ./outputs/franka_robosuite_nut_assembly_privileged_qwen2d5coder7b_${TODAY_DATE} --use_oracle_code False --server_url "http://127.0.0.1:8115/v1/chat/completions" --model "Qwen/Qwen2.5-Coder-7B-Instruct"

# # non privileged qwen 2.5 coder 7b instruct
# MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly.yaml --output_dir ./outputs/franka_robosuite_nut_assembly_non_privileged_qwen2d5coder7b_${TODAY_DATE} --use_oracle_code False --server_url "http://127.0.0.1:8115/v1/chat/completions" --model "Qwen/Qwen2.5-Coder-7B-Instruct"

# # non privileged min help qwen 2.5 coder 7b instruct
# MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly_reduced_api.yaml --output_dir ./outputs/franka_robosuite_nut_assembly_non_privileged_min_help_qwen2d5coder7b_${TODAY_DATE} --use_oracle_code False --server_url "http://127.0.0.1:8115/v1/chat/completions" --model "Qwen/Qwen2.5-Coder-7B-Instruct"

# # non privileged min help exampleless qwen 2.5 coder 7b instruct
# MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly_reduced_api_exampleless.yaml --output_dir ./outputs/franka_robosuite_nut_assembly_non_privileged_min_help_qwen2d5coder7b_exampleless_${TODAY_DATE} --use_oracle_code False --server_url "http://127.0.0.1:8115/v1/chat/completions" --model "Qwen/Qwen2.5-Coder-7B-Instruct"

# # privileged gpt 5.1
# MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly_privileged.yaml --output_dir ./outputs/franka_robosuite_nut_assembly_privileged_gpt51_${TODAY_DATE} --use_oracle_code False --server_url "http://127.0.0.1:8111/v1/chat/completions" --model "azure/openai/gpt-5.1"

# # non privileged gpt 5.1
# MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly.yaml --output_dir ./outputs/franka_robosuite_nut_assembly_non_privileged_gpt51_${TODAY_DATE} --use_oracle_code False --server_url "http://127.0.0.1:8111/v1/chat/completions" --model "azure/openai/gpt-5.1"

# # non privileged min help gpt 5.1
# MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly_reduced_api.yaml --output_dir ./outputs/franka_robosuite_nut_assembly_non_privileged_min_help_gpt51_${TODAY_DATE} --use_oracle_code False --server_url "http://127.0.0.1:8111/v1/chat/completions" --model "azure/openai/gpt-5.1"

# # non privileged min help exampleless gpt 5.1
# MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly_reduced_api_exampleless.yaml --output_dir ./outputs/franka_robosuite_nut_assembly_non_privileged_min_help_gpt51_exampleless_${TODAY_DATE} --use_oracle_code False --server_url "http://127.0.0.1:8111/v1/chat/completions" --model "azure/openai/gpt-5.1"