"""
Testing images from multiple views
"""

from __future__ import annotations

import base64
import copy
import functools
import gc
import io
import json
import os
import signal
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import cv2

import fastapi
import imageio.v2 as imageio
import numpy as np
import requests
import tyro
from PIL import Image
from tqdm import tqdm

from hyrl.envs.configs.instantiate import instantiate
from hyrl.envs.control.base_executor import CodeExecutionEnvBase
from hyrl.utils.launch_utils import (
    GPT_MODELS,
    VLM_MODELS,
    ModelQueryArgs,
    TrialSummary,
    _build_multi_turn_decision_prompt,
    _build_multi_turn_decision_prompt_legacy,
    _extract_code,
    _get_visual_feedback,
    _load_config,
    _parse_multi_turn_decision,
    _print_and_save_summary,
    _query_model,
    _save_trial_artifacts,
    _write_video,
    run_server_proc,
)
from hyrl.utils.parallel_eval import run_parallel_batches, run_parallel_with_setup
from hyrl.integrations.franka_libero_api_reduced_multiview import FrankaLiberoApiReducedMultiview


os.environ.setdefault("MUJOCO_GL", "egl")

TRIAL_TIMEOUT_SECONDS = 560
MULTITURN_LIMIT = 30
MAX_TRIAL_RETRIES = 3


@dataclass
class LaunchArgs:
    """Command-line arguments for launch.py.

    Defines the configuration options available when running the launch script.
    Optional overrides for execution parameters (like server URL, vllm model selection).
    """

    # YAML config path (required)
    config_path: str
    """Path to the YAML configuration file defining the environment and task."""

    # vLLM server configuration
    # server_url: str = "http://127.0.0.1:8111/v1/chat/completions" # local vllm server
    # server_url: str = "http://128.32.175.97:8111/v1/chat/completions" # athena2 vllm server
    # server_url: str = "http://128.32.175.42:8111/v1/chat/completions"  # macmini vllm server
    server_url: str = "http://128.32.175.42:8110/chat/completions"  # macmini nv server jump
    # server_url: str = "https://api.openai.com/v1/chat/completions" # openai api

    """URL of the vLLM server's chat completions endpoint."""

    # model: str = "openai/gpt-oss-20b"
    # model: str = "gpt-5.1"
    # model: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    # model: str = "Qwen/Qwen3-VL-8B-Instruct"
    # model: str = "azure/openai/gpt-5.1"
    # model: str = "azure/openai/o4-mini"
    # model: str = "azure/openai/gpt-5.2"
    # model: str = "aws/anthropic/claude-opus-4-5"
    model: str = "gcp/google/gemini-3-pro"
    # model: str = "azure/openai/o1"

    """Name of the model to query on the vLLM server."""

    temperature: float = 1.0
    """Sampling temperature for code generation (higher = more random)."""

    max_tokens: int = 2048 * 10
    """Maximum number of tokens to generate in the model response."""

    reasoning_effort: str = "medium"  # options: minimal, low, medium, high
    """Effort level for reasoning models (if applicable)."""

    api_key: str | None = None
    """Optional API key for authentication with the model server."""

    # Execution configuration (can override YAML values)
    use_visual_feedback: bool | None = None
    """Whether to provide visual feedback (images) to the model during generation."""

    # Image differencing configuration #########################################################
    use_img_differencing: bool | None = None
    """Whether to provide image differencing to the model during generation."""

    use_legacy_multi_turn_decision_prompt: bool | None = None
    """Whether to use the legacy multi-turn decision prompt."""

    # img_differencing_model: str | None = "gpt-5.1"
    # img_differencing_model: str | None = "azure/openai/gpt-5.1"
    # img_differencing_model: str | None = "Qwen/Qwen3-VL-8B-Instruct"
    img_differencing_model: str | None = "gcp/google/gemini-3-pro"
    """Model to use for image differencing."""

    # img_differencing_model_server_url: str | None = "https://api.openai.com/v1/chat/completions"
    img_differencing_model_server_url: str | None = (
        "http://128.32.175.42:8110/chat/completions"  # macmini jump
    )
    # img_differencing_model_server_url: str | None = "http://127.0.0.1:8082/v1/chat/completions" # local vllm server
    """Server URL of the image differencing model."""

    img_differencing_model_api_key: str | None = None
    """API key for authentication with the image differencing model."""
    #############################################################################################

    total_trials: int | None = None
    """Total number of trials to run. Overrides the value in the YAML config."""

    num_workers: int | None = None
    """Number of parallel worker processes to use. Overrides the value in the YAML config."""

    record_video: bool | None = None
    """Whether to record and save videos of the environment execution."""

    output_dir: str | None = None
    """Directory to save trial outputs (code, logs, videos)."""

    debug: bool = False
    """Enable debug logging (prints full model responses)."""

    use_oracle_code: bool | None = None
    """If True, uses pre-defined oracle code instead of querying the model."""


def main(args: LaunchArgs) -> None:
    """Main launch entrypoint.

    Args:
        args: The parsed command-line arguments.
    """
    # Load and merge config
    start_time = time.time()
    env_factory, config, api_servers = _load_config(args)
    server_procs = []

    if api_servers is not None:
        for api_server in api_servers:
            server_proc = run_server_proc(api_server)
            print(f"API server {api_server} started")

    if config["total_trials"] <= 0:
        print("No trials requested; exiting.")
        return

    if config["record_video"] and not config["output_dir"]:
        raise ValueError("record_video requires --output-dir to save generated videos")

    # Run trials
    trial_ids = list(range(1, config["total_trials"] + 1))

    # photos = _take_photo(trial_ids, args=args, env_factory=env_factory, config=config)

    # world_cam = photos["agentview"]["images"]["rgb"]
    # wrist_cam = photos["robot0_eye_in_hand"]["images"]["rgb"]
    # print("Photo Shape", world_cam.shape)
    # print("Photo Shape", wrist_cam.shape)

    # # Saving
    # cv2.imwrite("./world_cam.jpg", world_cam)
    # cv2.imwrite("./wrist_cam.jpg", wrist_cam)

    # test multiview segmentation function
    result = _test_multiview_segmentation(
        trial_ids, 
        args=args, 
        env_factory=env_factory, 
        config=config,
        text_prompt="alphabet soup can"
    )

    if server_procs is not None:
        for server_proc in server_procs:
            server_proc.terminate()
            server_proc.join()


def _take_photo(
    trial_ids: Iterable[int],
    *,
    args: LaunchArgs,
    env_factory: dict[str, Any],
    config: dict[str, Any],
) -> list[TrialSummary]:
    """Run a batch of trials (used for single-worker mode).

    Args:
        trial_ids: List of trial indices to execute in this batch.
        args: Global launch arguments (server URL, model, etc.).
        env_factory: Factory dictionary to instantiate the environment.
        config: Execution configuration.

    Returns:
        List of TrialSummary objects containing results for each trial in the batch.
    """
    trial_indices = list(trial_ids)
    if not trial_indices:
        return []

    # Instantiate environment from factory (one per worker process)
    env = instantiate(env_factory)

    # Parses the env_config.yaml file and gets the multi_turn_prompt if it exists
    multi_turn_prompt = env_factory["cfg"].get("multi_turn_prompt", None)

    summaries: list[TrialSummary] = []
    for trial in tqdm(trial_indices, desc="Running Trials"):
        summary = None
        libero_test = FrankaLiberoApiReducedMultiview(env=env.low_level_env)
        photo = libero_test.functions()["get_observation"]()

    return photo

def _test_multiview_segmentation(
    trial_ids: Iterable[int],
    *,
    args: LaunchArgs,
    env_factory: dict[str, Any],
    config: dict[str, Any],
    text_prompt: str,
) -> dict[str, Any]:
    """Test multiview segmentation functionality.

    Args:
        trial_ids: List of trial indices to execute in this batch.
        args: Global launch arguments (server URL, model, etc.).
        env_factory: Factory dictionary to instantiate the environment.
        config: Execution configuration.
        text_prompt: Text prompt for segmentation.

    Returns:
        Dictionary containing segmentation results.
    """
    trial_indices = list(trial_ids)
    if not trial_indices:
        return {}

    # Instantiate environment from factory
    env = instantiate(env_factory)

    # Create API instance
    libero_api = FrankaLiberoApiReducedMultiview(env=env.low_level_env)
    
    print(f"\nTesting multiview_segment_text_prompt with prompt: '{text_prompt}'")
    
    # Call the multiview segmentation function
    result = libero_api.multiview_segment_text_prompt(text_prompt)
    
    # Print results
    print(f"\nSegmentation Results:")
    print(f"  Agent view mask shape: {result['agentview_mask'].shape}")
    print(f"  Wrist view mask shape: {result['wrist_mask'].shape}")
    print(f"  Agent view score: {result['agentview_score']:.4f}")
    print(f"  Wrist view score: {result['wrist_score']:.4f}")
    print(f"  3D points shape: {result['points_3d'].shape}")
    print(f"  Number of intersection points: {len(result['points_3d'])}")
    print(f"  Number of agent cam points: {len(result['agentview_points_3d'])}")
    print(f"  Number of wrist cam points: {len(result['wrist_points_3d'])}")

    
    # Save visualizations
    obs = libero_api.get_observation()
    agent_rgb = obs["agentview"]["images"]["rgb"]
    wrist_rgb = obs["robot0_eye_in_hand"]["images"]["rgb"]
    
    # Create masked images (darken background)
    agent_masked = agent_rgb.copy()
    agent_masked[~result['agentview_mask']] = agent_masked[~result['agentview_mask']] // 5
    
    wrist_masked = wrist_rgb.copy()
    wrist_masked[~result['wrist_mask']] = wrist_masked[~result['wrist_mask']] // 5
    
    # Save images
    cv2.imwrite("./agent_view_original.jpg", cv2.cvtColor(agent_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite("./wrist_view_original.jpg", cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite("./agent_view_masked.jpg", cv2.cvtColor(agent_masked, cv2.COLOR_RGB2BGR))
    cv2.imwrite("./wrist_view_masked.jpg", cv2.cvtColor(wrist_masked, cv2.COLOR_RGB2BGR))
    
    print("\nSaved visualization images:")
    print("  - agent_view_original.jpg")
    print("  - wrist_view_original.jpg")
    print("  - agent_view_masked.jpg")
    print("  - wrist_view_masked.jpg")
    
    # Save agent view point cloud
    if len(result['agentview_points_3d']) > 0:
        np.save("./agentview_points_3d.npy", result['agentview_points_3d'])
        print("  - agentview_points_3d.npy")
        
        _save_pointcloud_visualization(
            result['agentview_points_3d'],
            './agentview_points_3d_visualization.png',
            f'Agent View Point Cloud ({len(result["agentview_points_3d"])} points)'
        )
        print("  - agentview_points_3d_visualization.png")

    # Save wrist view point cloud
    if len(result['wrist_points_3d']) > 0:
        np.save("./wrist_points_3d.npy", result['wrist_points_3d'])
        print("  - wrist_points_3d.npy")
        
        _save_pointcloud_visualization(
            result['wrist_points_3d'],
            './wrist_points_3d_visualization.png',
            f'Wrist View Point Cloud ({len(result["wrist_points_3d"])} points)'
        )
        print("  - wrist_points_3d_visualization.png")

    # Save intersection point cloud
    if len(result['points_3d']) > 0:
        np.save("./intersection_points_3d.npy", result['points_3d'])
        print("  - intersection_points_3d.npy")
        
        _save_pointcloud_visualization(
            result['points_3d'],
            './intersection_points_3d_visualization.png',
            f'Intersection Point Cloud ({len(result["points_3d"])} points)'
        )
        print("  - intersection_points_3d_visualization.png")
    else:
        print("  No intersection points found - skipping intersection visualization")

    
    return result

def _save_pointcloud_visualization(points: np.ndarray, filename: str, title: str) -> None:
    """Save a 3D point cloud visualization to a PNG file.
    
    Args:
        points: np.ndarray of shape (N, 3), 3D points
        filename: str, output filename (e.g., 'pointcloud.png')
        title: str, title for the plot
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
               c=points[:, 2], cmap='viridis', s=1)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    main(tyro.cli(LaunchArgs))
