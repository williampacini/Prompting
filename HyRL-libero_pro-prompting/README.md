# HyRL

Hybrid Reinforcement Learning for Code-Generating V(L)A Agents in Robotics

![HyRLCope](media/HyRL.gif)

HyRL is a framework where a language or vision-language model writes Python executable code that controls a robot through a curated tool API (vision, IK, motion planning, grasping, etc.). The code is executed in a safe sandbox inside a simulator (LIBERO, robosuite, BEHAVIOR, MuJoCo). The simulator verifies success, and GRPO/PPO improves the policy online.

HyRL enables zero-shot skill synthesis, code-as-action RL, real-world robot integration, and experiment-ready integration for modern VLM/LLM agents.

## Quick Start:

```bash
# Clone the repo 
git clone --recurse-submodules https://github.com/Max-Fu/HyRL
cd HyRL

# if already cloned, or some of the submodules are incompletely cloned, run
git submodule update --init --recursive

# install uv if not present
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.10
uv venv -p 3.10
uv sync

# run tests
uv run python -m pytest -q
```

## Evaluation Example
To validate robosuite integration, install the additional extra:
```bash
uv venv .venv-api
source .venv-api/bin/activate
uv sync --active --extra robosuite --extra contactgraspnet --extra molmo
```
Step 1. Run all API Servers in Separate Tmux
```bash
# before each of these, run 
source .venv-api/bin/activate
# start molmo as well
CUDA_VISIBLE_DEVICES=0 uv run --active --no-sync vllm serve allenai/Molmo2-8B --trust-remote-code --port 8122 --max-num-batched-tokens 36864 --dtype bfloat16 --limit-mm-per-prompt.image 2
# start sam3
CUDA_VISIBLE_DEVICES=1 uv run --active --no-sync hyrl/serving/launch_sam3_server.py --port 8114 --device cuda 
# start contact graspnet 
CUDA_VISIBLE_DEVICES=2 uv run --active --no-sync hyrl/serving/launch_contact_graspnet_server.py --port 8115 --device cuda
# Pyroki IK
CUDA_VISIBLE_DEVICES=3 uv run --active --no-sync hyrl/serving/launch_pyroki_server.py --port 8116
# start owlvit
CUDA_VISIBLE_DEVICES=4 uv run --active --no-sync hyrl/serving/launch_owlvit_server --port 8117 --device cuda
# start sam2
CUDA_VISIBLE_DEVICES=5 uv run --active --no-sync hyrl/serving/launch_sam2_server.py --port 8113 --device cuda
# gpt server
export API_KEY=<your api key here>
uv run --no-sync --active hyrl/serving/nv_server_gpt5d1.py --api-key $API_KEY --port 8110
# you can check if the server is alive via `curl -v http://127.0.0.1:port/health`, i.e. `curl -v http://127.0.0.1:8122/health`
```
If you want to host all the API servers to the machine's IP address, run 
```bash
export API_IP=$(hostname -I | awk '{print $1}')
# for each of the server, add `--host $API_IP`
# i.e. 
CUDA_VISIBLE_DEVICES=3 uv run --active --no-sync hyrl/serving/launch_pyroki_server.py --port 8116 -host $API_IP
```

Step 2. Launch a sim eval suite
```bash
uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_cube_stack_privileged.yaml
```
See `env_configs` directory for a full list of available sim environments

To validate non-privileged tool integration, install the additional extra:
```bash
uv sync --extra robosuite --extra contactgraspnet
```
Then you can run
```bash
source .venv/bin/activate
uv run --no-sync --active hyrl/envs/launch.py --config-path env_configs/franka_robosuite_cube_stack.yaml
```

For behavior:
```bash 
# Install BEHAVIOR with IsaacSim
cd hyrl/third_party/b1k
./uv_install.sh --dataset
```
Then you can run
```bash 
uv run hyrl/envs/launch.py --config-path env_configs/r1pro/r1pro_pick_up_trash.yaml
### Running LIBERO-PRO
To set it up run:
```bash
uv sync --extra libero --extra contactgraspnet
```
For single env testing:
```bash
uv run hyrl/envs/launch.py --config-path env_configs/libero_pick_place/franka_libero_pick_place.yaml
```
For batched runs:
```bash
uv run hyrl/envs/run_libero_batch.py
```

### Running Visual Feedback
With Qwen3-VL:
```bash
uv run hyrl/envs/launch.py --config-path env_configs/franka_multi_cube_stack_privileged_code_exec.yaml --model Qwen/Qwen3-VL-8B-Instruct --use_visual_feedback True
```
With GPT-5:
```bash
uv run hyrl/envs/launch.py --config-path env_configs/franka_multi_cube_stack_privileged.yaml --server-url https://api.openai.com/v1/chat/completions  --model gpt-5 --max_tokens 8192 --use_visual_feedback True
```

### Running deepseek exp (WIP)
```bash
uv pip install vllm --extra-index-url https://wheels.vllm.ai/nightly
uv pip install git+https://github.com/deepseek-ai/DeepGEMM.git@v2.1.1.post3 --no-build-isolation # Other versions may also work. We recommend using the latest released version from https://github.com/deepseek-ai/DeepGEMM/releases
uv pip install flashinfer-cubin==0.5.3
source .venv/bin/activate 
vllm serve deepseek-ai/DeepSeek-V3.2-Exp -dp 8 --enable-expert-parallel
```

## Reinforcement Learning with Verifiable Reward
CaP-Gym supports reinforcement learning post-training of coding language models. The experiments in the paper are done with [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct).
### Setup
```bash 
# creating virtual env through uv
uv venv .venv-rl
source .venv-rl/bin/activate
uv sync --extra verl --extra robosuite
# make sure you have logged in on wandb via 
wandb login
# make your you are logged into your hugggingface account as well to download checkpoints
huggingface-cli login
```
### Training
To train RL models, please first make sure your environment is registered in the [_EXEC_ENV_FACTORIES](hyrl/envs/control/__init__.py). We use single node 8xH100 for training. 
```bash
# cube lift
MODEL_PATH=Qwen/Qwen2.5-Coder-7B-Instruct DATA_ROOT=output/franka_cube_lift DATA_SOURCE=franka_lift_code_env_p uv run --no-sync --active bash examples/verl/train_franka_grpo.sh 

# cube stack
MODEL_PATH=Qwen/Qwen2.5-Coder-7B-Instruct DATA_ROOT=output/franka_cube_stack DATA_SOURCE=franka_robosuite_pick_place_code_env uv run --no-sync --active bash examples/verl/train_franka_grpo.sh 

# spill wipe
MODEL_PATH=Qwen/Qwen2.5-Coder-7B-Instruct DATA_ROOT=output/franka_robosuite_spill_wipe_code_env DATA_SOURCE=franka_robosuite_spill_wipe_code_env uv run --no-sync --active bash examples/verl/train_franka_grpo.sh 
```

### Model Evaluation
```bash
export CKPT_PATH=<output_path/global_step_k/actor>
export TARGET_DIR=<output_path/global_step_k/hf_checkpoint>
CUDA_VISIBLE_DEVICES=4 uv run --no-sync --active vllm serve $TARGET_DIR --port 8118 --host 0.0.0.0
uv run --no-sync --active hyrl/envs/launch.py --config-path <path/to/task/config> --server-url http://127.0.0.1:8118/chat/completions --model $TARGET_DIR
```
for example, for cube stacking:
```bash
export CKPT_PATH=hyrl/grpo_Qwen/Qwen2.5-Coder-7B-Instruct_franka_robosuite_pick_place_code_env_0118/global_step_50/actor
export TARGET_DIR=hyrl/grpo_Qwen/Qwen2.5-Coder-7B-Instruct_franka_robosuite_pick_place_code_env_0118/global_step_50/hf_checkpoint
CUDA_VISIBLE_DEVICES=4 uv run --no-sync --active vllm serve $TARGET_DIR --port 8118 --host 0.0.0.0
uv run --no-sync --active hyrl/envs/launch.py --config-path env_configs/cube_stack/franka_robosuite_cube_stack.yaml --server-url http://127.0.0.1:8118/chat/completions --model $TARGET_DIR
```


## Developing
If developing in HyRL, please refer to the [developer readme](devel.md)

## Linting
When contributing, please use ruff (automatically installed) for linting (https://docs.astral.sh/ruff/tutorial/#getting-started)
```bash
ruff check # lint
ruff check --fix # lint and fix anything automatically fixable
ruff format # code format
```
