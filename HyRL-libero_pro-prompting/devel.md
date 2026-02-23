
## Creating New Task
There are the following tasks when you create a new task:
### Creating a High-Freq Control Environment 
Under `hyrl/envs`, create a new file and class that extend the `BaseEnv` class from [`hyrl/envs/base_env.py`](hyrl/envs/base_env.py). You can check for the example under [`hyrl/envs/franka_cubes_low_level.py`](hyrl/envs/franka_cubes_low_level.py). Then register the environment in [`hyrl/envs/__init__.py`](hyrl/envs/__init__.py), i.e. 
```python 
from .base_env import register_env
register_env("franka_cubes_low_level", FrankaCubesEnv)
```
### Creating and Registering APIs
Under `hyrl/integrations`, create a new file and class that extend the `ApiBase` class from [`hyrl/integrations/base_api.py`](hyrl/integrations/base_api.py). You can check for the example under [`hyrl/integrations/franka_control_api.py`](hyrl/integrations/franka_control_api.py). Then register the API in [`hyrl/integrations/__init__.py`](hyrl/integrations/__init__.py), i.e. 
```python
from .base_api import register_api, list_apis
from .franka_control_api import FrankaControlApi
register_api("FrankaControlApi", FrankaControlApi)
```
### Creating High Level Task Environment
Under `hyrl/envs/control`, create a new file and class that extend the `CodeExecutionEnvBase` class from [`hyrl/envs/control/base_executor.py`](hyrl/envs/control/base_executor.py). The purpose of the executor is solely to 1. connect the low-level environment with the APIs and 2. execute code and maintain the global variables. 

For each of the new high level environment, you need to write the following things 
1. A detailed task prompt 
2. A human baseline (ORACLE)
3. A class that extend `CodeExecutionEnvBase`
4. A config object on how you would like to initialize the environment.
You can check for the example under [`hyrl/envs/control/franka_panda/franka_pick_place_privileged.py`](hyrl/envs/control/franka_panda/franka_pick_place_privileged.py). Then register the execution environment in [`hyrl/envs/control/__init__.py`](hyrl/envs/control/__init__.py), i.e. 
```python
from .franka_panda.franka_pick_place_privileged import FrankaPickPlaceCodeEnv
register_exec_env("franka_pick_place_code_env", FrankaPickPlaceCodeEnv)
register_config(
    "franka_pick_place_code_env", 
    CodeExecEnvConfig(
        low_level="franka_cubes_low_level",
        apis=["FrankaControlApi"],
    )
)
```
The reason why the config and environment registration is defined in the init file is because we would want to have one unified access point to find the environment and their corresponding config file. 

### Adding new b1k tasks
1. Create a new ${TASK_NAME}.yaml under OmniGibson/omnigibson/configs
2. Create a new config under env_configs/r1pro and have "controller_cfg: ${TASK_NAME}.yaml" for low_level.
3. uv run --no-sync --active hyrl/envs/launch.py --config-path env_configs/r1pro/${TASK_NAME}.yaml

### Development Cycle
If you wonder how your oracle code perform, you can run
```bash 
uv run tests/test_environments.py --env_name YOUR_ENV_NAME
```

You can also eval a model by running 
```bash 
# in one terminal 
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run python -m hyrl.serving.vllm_server --model Qwen/Qwen2.5-Coder-7B-Instruct --port 8080 --tensor-parallel-size 4
# in a separate terminal 
uv run python examples/franka_vllm_code_demo.py --server-url http://127.0.0.1:8080/v1/chat/completions --model Qwen/Qwen2.5-Coder-7B-Instruct --total_trials 100 --num-workers 25 --output_dir  output/franka_pnp_qwen2d5coder7b --env_type YOUR_ENV_NAME
```

If you wonder what are the available environments, execution environments, configs, apis, you can run 
```python 
from hyrl.envs.control import list_exec_envs, list_configs
from hyrl.envs import list_envs
from hyrl.integrations import list_apis

print("Available environments: ", list_envs())
print("Available execution environments: ", list_exec_envs())
print("Available APIs: ", list_apis())
print("Available configurations: ", list_configs())
```

## Test! 
Here is the list of test to run before merge. When you add new environment, API, etc, before merge, please run the following tests and make sure they all pass! This will keep the codebase healthy!
```bash 
uv pip install pytest 
uv run python -m pytest -q tests/test_environments.py::test_franka_pick_place_code_env
uv run python -m pytest -q tests/test_environments.py::test_franka_nut_assembly_code_env
```

Running all test environments:
`uv run python -m pytest -q tests/test_environments.py`

Additionally please run the following environments and ensure that they match the expected reward listed below:
```
uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_cube_lifting_privileged.yaml
# Expected avg. reward: ~0.99

uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_cube_stack_privileged.yaml
# Expected avg. reward: ~0.90

uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_cube_stack.yaml
# Expected avg. reward: ~0.50

uv run hyrl/envs/launch.py --config-path env_configs/franka_multi_robosuite_cube_stack_privileged.yaml
# Expected avg. reward: ~0.85

uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly_privileged.yaml
# Expected avg. reward: ~0.15

uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_spill_wipe_privileged.yaml
# Expected avg. reward: ~0.25

uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_spill_wipe.yaml
# Expected avg. reward: ~0.20
```
## Accessing sam3
SAM3 by facebookresearch is currently not yet an accessible huggingface autogenerator module, so we install it as a package via third party integrations. ⚠️ Before using SAM 3, please request access to the checkpoints on the SAM 3 Hugging Face repo. https://github.com/facebookresearch/sam3 Once accepted, you need to be authenticated to download the checkpoints. You can do this by the following steps (e.g. hf auth login after generating an access token.)


## Sharp bits
1. For mujoco, use `condim="4"` on bodies where collision matters. The default is 3, which may lead to slippage. See [link](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom-condim).

## Additional Visualization Scripts 
1. Ransac 
```bash
uv pip install matplotlib
uv run python scripts/visualize_ransac.py --cfg.save-path ransac.jpg
```
It will save a plot for running ransac plane fitting on point cloud. 
2. Molmo
The changes here a bit ad hoc.
```bash 
uv sync --extra llm --extra verl --extra robotics
uv pip install tensorflow # checked version: 2.20.0
uv pip install accelerate # checked verion: 1.11.0
# add the following lines at ~/.cache/huggingface/modules/transformers_modules/allenai/Molmo_hyphen_7B_hyphen_D_hyphen_0924/546563490f0318d3a7b9c1b1e0f73927f6eb5c2e/modeling_molmo.py L:2226 to L:2231
"""
def prepare_inputs_for_generation(
    self, input_ids: torch.LongTensor, past_key_values: Optional[List[Tuple]] = None, **kwargs
):
    # start: add these lines # 
    has_past_key_values = past_key_values is not None and any (x != (None, None) for x in past_key_values)
    if not has_past_key_values:
        # Override a list of (None, None) tuples with a single None value as expected by the rest of the code
        past_key_values = None
    # end: add these lines # 

    if past_key_values:
        # This is because we want the model to only process the last generated token.
        input_ids = input_ids[:, -1:]
"""
uv run python scripts/visualize_molmo.py
```

### Cube stack environment entrypoints

- MuJoCo cube stack env:
```bash
uv run hyrl/envs/launch.py --config-path env_configs/franka_cube_stack_mujoco.yaml
```

- robosuite cube stack env:
```bash
uv run hyrl/envs/launch.py --config-path env_configs/franka_stack_robosuite.yaml
```

- robosuite nut assembly env:
```bash
uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_nut_assembly_privileged_code_exec.yaml
```

- Running with Multi-Turn with GPT-5:
mujoco
```bash
uv run hyrl/envs/launch.py --config-path env_configs/franka_multi_cube_stack_privileged_code_exec.yaml --server-url https://api.openai.com/v1/chat/completions  --model gpt-5 --max_tokens 8192
```
robosuite
```bash
uv run hyrl/envs/launch.py --config-path env_configs/franka_robosuite_cube_stack_privileged_code_exec.yaml --server-url https://api.openai.com/v1/chat/completions  --model gpt-5 --max_tokens 8192
```
## Exposed APIs (inside sandbox via `tools.*`)

- `ik_solve(target_pose_se3: np.ndarray) -> np.ndarray`
- `segment_anything(rgb: np.ndarray) -> list[dict]`
- `depth_anything(rgb: np.ndarray) -> np.ndarray`
- `plan_motion(q_start: np.ndarray, q_goal: np.ndarray, obstacles: list[dict]) -> dict`
- `execute_traj(traj: dict) -> bool`
- `execute_policy_bc(task_id: str, hint: str | None = None) -> bool`
- `backproject_depth_to_points(depth: np.ndarray, K: np.ndarray) -> np.ndarray`
- `transform_points(points: np.ndarray, T_cam_to_tool: np.ndarray) -> np.ndarray`

Backends (initialize at startup):

```python
from hyrl.integrations.pyroki import init_pyroki
from hyrl.integrations.sam2 import init_sam2
from hyrl.integrations.depth_moge import init_moge_depth
from hyrl.integrations.grasp_graspnet import init_graspnet

init_pyroki("panda_description", target_link_name="panda_hand")
init_sam2("sam2/configs/sam2.1/sam2.1_hiera_t.yaml", "/abs/path/to/sam2.1_hiera_tiny.pt", device="cuda")
init_moge_depth(device="cuda")
init_graspnet(device="cuda")
```

Train (VeRL, GRPO):
```bash
uv run python -m hyrl.cli.train_grpo --config configs/grpo_libero.yaml
```

# Franka Code-as-Action (VeRL)
```bash
# install dependencies
uv sync --extra llm --extra verl --extra robotics

# CUDA_VISIBLE_DEVICES=7 MODEL_PATH=Qwen/Qwen2.5-1.5B-Instruct uv run bash examples/verl/train_franka_grpo.sh

# Prepare a minimal dataset of empty prompts
uv run python -m hyrl.cli.prepare_verl_dataset --output-dir $HOME/data/hyrl/franka

# Launch GRPO or PPO (set MODEL_PATH to your HF checkpoint)
MODEL_PATH=Qwen/Qwen2.5-1.5B-Instruct \
uv run bash examples/verl/train_franka_grpo.sh

# To switch to PPO: ALGO=ppo uv run bash examples/verl/train_franka_grpo.sh
```

Eval on Gymnasium Robotics FetchReach (code-as-action):
```bash
uv sync --extra robotics
uv run python -m hyrl.cli.eval_fetch --episodes 3 --horizon 50
```

Serve model (vLLM, stub):
```bash
uv run python -m hyrl.serving.vllm_server --model qwen2.5-vl-7b-instruct
```

Integrations
- PyRoki (IK and motion): see docs and paper at [pyroki-toolkit.github.io](https://pyroki-toolkit.github.io/). Initialize with:
```python
from hyrl.integrations.pyroki import init_pyroki
init_pyroki(robot_urdf_path="/path/to/robot.urdf")
```
- SAM 2 (segmentation): repo at [facebookresearch/sam2](https://github.com/facebookresearch/sam2). Initialize with the large model:
```python
from hyrl.integrations.sam2 import init_sam2
init_sam2(model_cfg="sam2/configs/sam2.1/sam2.1_hiera_l.yaml", checkpoint_path="sam2.1_hiera_large.pt")
```

### Checkpoints (MoGe and SAM2)

- MoGe: repo at [microsoft/MoGe](https://github.com/microsoft/moge). The library auto-downloads weights from Hugging Face via `from_pretrained`:
```python
from moge.model.v2 import MoGeModel
model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal")
```
To pre-download with CLI:
```bash
uv pip install 'huggingface_hub[cli]'
huggingface-cli download Ruicheng/moge-2-vitl-normal --local-dir checkpoints/moge-2-vitl-normal
```

- SAM 2: repo at [facebookresearch/sam2](https://github.com/facebookresearch/sam2). Download a checkpoint matching the config (example: large):
```bash
# Example large checkpoint (see SAM2 README for latest links and variants)
cd checkpoints
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt -O sam2.1_hiera_large.pt
```
Then initialize with matching config path:
```python
from hyrl.integrations.sam2 import init_sam2
init_sam2("sam2/configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt", device="cuda")
```

Low-level usage (copied from the SAM2 repo) showing autocast with bfloat16:
```python
import torch
from sam2.build_sam2 import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

checkpoint = "./checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint))

with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    predictor.set_image(<your_image>)
    masks, _, _ = predictor.predict(<input_prompts>)
```

## Training

- Start model server (example):
```bash
uv run python -m hyrl.serving.vllm_server --model qwen2.5-vl-7b-instruct
```

- Run GRPO training with VeRL configs:
```bash
# FetchReach
uv run python -m hyrl.cli.train_grpo --config configs/grpo_fetch.yaml
# LIBERO
uv run python -m hyrl.cli.train_grpo --config configs/grpo_libero.yaml
```

Notes:
- Configure grouped rollouts, stop tokens, and endpoint in the YAMLs under `configs/`.
- For LIBERO, install extra deps: `uv sync --extra libero`.

## Install LIBERO (uv)

Use one uv environment (recommended):

```bash
# Ensure Torch 2.7+ in your HyRL env (choose ONE index)
uv pip install 'torch>=2.7' 'torchvision>=0.22' 'torchaudio>=2.7' --index-url https://download.pytorch.org/whl/cu121
# or cu124
# uv pip install 'torch>=2.7' 'torchvision>=0.22' 'torchaudio>=2.7' --index-url https://download.pytorch.org/whl/cu124
# or CPU
# uv pip install 'torch>=2.7' 'torchvision>=0.22' 'torchaudio>=2.7' --index-url https://download.pytorch.org/whl/cpu

# Install LIBERO via HyRL extra
uv sync --extra libero

# (Optional) Download datasets using LIBERO's helper script
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
uv run python LIBERO/benchmark_scripts/download_libero_datasets.py --use-huggingface

# (Optional) EGL on headless servers
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_EGL_DEVICE_ID=0

# you can install EGL via 
sudo apt-get update && sudo apt-get install -y libegl1 libgl1
export MUJOCO_GL=egl
```

Reference: [LIBERO GitHub](https://github.com/Lifelong-Robot-Learning/LIBERO)

## Install all integrations (one command)

```bash
# After ensuring Torch 2.7+ (choose CUDA index above)
uv sync --extra robotics --extra sam2 --extra depth --extra libero --extra verl
```

## Vendored submodules (optional, for real-data tests)

We vendor some upstream repos for reproducible, offline tests. Initialize submodules after cloning:

```bash
git submodule update --init --recursive
```

### LIBERO (vendored)

```bash
# If not present yet
git submodule add https://github.com/Lifelong-Robot-Learning/LIBERO hyrl/third_party/LIBERO
git submodule update --init --recursive

# Install LIBERO and its requirements from the vendored tree
uv pip install -r hyrl/third_party/LIBERO/requirements.txt
uv pip install -e hyrl/third_party/LIBERO

# Download datasets (large); you can selectively download suites
uv run python hyrl/third_party/LIBERO/benchmark_scripts/download_libero_datasets.py --use-huggingface
```

Then a minimal real smoke run:

```bash
uv run python - <<'PY'
from hyrl.integrations.libero import load_libero_task
h = load_libero_task("libero_spatial", task_id=0, cam_w=128, cam_h=128)
obs, _ = h.reset(seed=0)
for _ in range(3):
    obs, r, d, _ = h.step([0.0]*7)
print("done:", r, d)
PY
```

## GraspNet baseline (vendored third_party recommended)

We recommend vendoring GraspNet baseline as a git submodule so its layout (models/utils/pointnet2/knn) is preserved and importable.

```bash
# Add submodule
git submodule add https://github.com/graspnet/graspnet-baseline hyrl/third_party/graspnet_baseline
git submodule update --init --recursive

# Build CUDA ops (requires torch already installed)
uv pip install -e hyrl/third_party/graspnet_baseline
uv pip install hyrl/third_party/graspnet_baseline/pointnet2 --no-build-isolation
uv pip install hyrl/third_party/graspnet_baseline/knn --no-build-isolation
```

Optional checkpoint (RealSense): unpack and set env for tests/scripts:
```bash
tar -xf checkpoints/checkpoint-rs.tar -C checkpoints/
export HYRL_GRASPNET_CKPT=$PWD/checkpoints/checkpoint-rs.pth
```

Run real GraspNet integration test:
```bash
uv sync --extra dev --extra grasp
export HYRL_INTEGRATION_REAL=1
uv run python -m pytest -q tests/integrations/test_grasp_graspnet.py::test_graspnet_real_depth_to_grasps
```
Notes:
- The `pointnet2`/`knn` CUDA extensions must be built against the active Torch and Python ABI; rebuild if you change Torch.
- The test auto-skips if the extension is unavailable.

## Evaluation

- FetchReach smoke eval (code-as-action):
```bash
uv run python -m hyrl.cli.eval_fetch --episodes 3 --horizon 50
```

- Minimal LIBERO roll:
```python
from hyrl.envs import LiberoCodeEnv

env = LiberoCodeEnv(suite_name="libero_10", task_index=0, max_steps=8)
obs, info = env.reset()
code = "RESULT = {\"action\": [0.0]*7}"
for _ in range(8):
    obs, rew, term, trunc, info = env.step(code)
    if term or trunc:
        break
```

## Closed-source model benchmarking

Run multi-episode benchmarks for GPT/Gemini/others via a provider interface. The script returns average return and per-episode returns.

```bash
# OpenAI (GPT-4o-mini) on FetchReach
export OPENAI_API_KEY=... \
&& uv run python -m hyrl.cli.benchmark_providers \
  --provider openai --model gpt-4o-mini \
  --suite.name fetch --suite.episodes 3 --suite.horizon 50

# OpenAI (GPT-4o-mini) on LIBERO (suite libero_10, task index 0)
uv sync --extra libero
export OPENAI_API_KEY=... \
&& uv run python -m hyrl.cli.benchmark_providers \
  --provider openai --model gpt-4o-mini \
  --suite.name libero --suite.task libero_10 --suite.task_index 0 \
  --suite.episodes 3 --suite.horizon 8
```

Notes:
- Providers live under `hyrl/serving/providers/` and implement a simple `generate_code` method. Extend to Gemini/Claude/Bedrock by adding new provider classes.
- The env and sandbox logic are unchanged; providers only return code strings that call the `tools.*` API.


Note: The sandbox is local and safe-ish. For stronger isolation, use Docker or nsjail.


## Linting
When contributing, please use ruff (automatically installed) for linting (https://docs.astral.sh/ruff/tutorial/#getting-started)
```bash
ruff check # lint
ruff check --fix # lint and fix anything automatically fixable
ruff format # code format
```
