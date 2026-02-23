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
uv python install 3.12
uv venv -p 3.12
uv sync

# run tests
uv run python -m pytest -q
```

## Evaluation Example
To validate robosuite integration, install the additional extra:
```bash
uv sync --extra robosuite
```
Step 1. Start a vLLM server (if locally serving, GPU Memory requirement depends on the model)
```bash
CUDA_VISIBLE_DEVICES=0 uv run python -m hyrl.serving.vllm_server --model openai/gpt-oss-20b --port 8111
# or tensor parallel
CUDA_VISIBLE_DEVICES=4,5,6,7 uv run python -m hyrl.serving.vllm_server --model openai/gpt-oss-20b --port 8111 --tensor_parallel_size 4
# start molmo as well
CUDA_VISIBLE_DEVICES=3 uv run vllm serve --model allenai/Molmo-7B-D-0924 --port 8112 --trust-remote-code
# start sam2
CUDA_VISIBLE_DEVICES=2 uv run hyrl/serving/launch_sam2_service.py --port 8113 --device cuda
# start sam3
CUDA_VISIBLE_DEVICES=2 uv run hyrl/serving/launch_sam3_server.py --port 8114 --device cuda
# start contact graspnet 
CUDA_VISIBLE_DEVICES=2 uv run hyrl/serving/launch_contact_graspnet_server.py --port 8115 --device cuda
# Pyroki IK
CUDA_VISIBLE_DEVICES=2 uv run hyrl/serving/launch_pyroki_server.py --port 8116
# OWL-ViT
CUDA_VISIBLE_DEVICES=2 uv run python -m hyrl.serving.launch_owlvit_server --port 8117 --device cuda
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
uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_cube_stack.yaml
```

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

## Example for RL (WIP)
Run RL via the following
```bash 
uv sync --extra llm --extra verl --extra robotics --extra robosuite
uv pip install uvloop==0.21.0
uv sync --extra verl
# make sure you have logged in on wandb via 
wandb login

# should yield high success rate after <30min training
MODEL_PATH=Qwen/Qwen2.5-Coder-7B-Instruct DATA_ROOT=/mnt/amlfs-01/home/maxf/research/HyRL/output/franka_qwen2d5coder7b_rl_1030 uv run bash examples/verl/train_franka_grpo_low_temp.sh 

# training using higher temperature (please see the environment variable)
MODEL_PATH=Qwen/Qwen2.5-Coder-7B-Instruct DATA_ROOT=/mnt/amlfs-01/home/maxf/research/HyRL/output/franka_qwen2d5coder7b_rl_1030 uv run bash examples/verl/train_franka_grpo.sh 


MODEL_PATH=Qwen/Qwen2.5-Coder-7B-Instruct DATA_SOURCE=franka_nut_assembly_code_env DATA_ROOT=/mnt/amlfs-01/home/maxf/research/HyRL/output/franka_nut_assembly uv run bash examples/verl/train_franka_grpo.sh 
```
Latest takeaways 
1. When group size is larger, generally you have to have larger temperature (i.e. N=5, $\tau=0.2$ -> N=10, $\tau=1.0$).
2. Training with larger group size may find better solution, but convergence will take longer. 

## Developing
If developing in HyRL, please refer to the [developer readme](devel.md)

## Linting
When contributing, please use ruff (automatically installed) for linting (https://docs.astral.sh/ruff/tutorial/#getting-started)
```bash
ruff check # lint
ruff check --fix # lint and fix anything automatically fixable
ruff format # code format
```
