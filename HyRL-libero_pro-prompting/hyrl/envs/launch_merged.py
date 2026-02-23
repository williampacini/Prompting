"""Main launch entrypoint for HyRL environments with vLLM code generation.

This module provides a unified interface to run code-generation environments
by querying an OpenAI-compatible vLLM server endpoint. It supports:
- YAML configuration files (backward compatible)
- Direct command-line arguments
- Multiple environment types (franka_pick_place_hier, franka_robosuite_stack, etc.)
- Parallel execution across multiple workers
"""

from __future__ import annotations

import base64
import copy
import functools
import gc
import io
import json
import os
import shutil
import sys
import signal
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    _query_model_ensemble,
    _query_single_model_ensemble,
    _save_trial_artifacts,
    _write_video,
    run_server_proc,
)
from hyrl.utils.parallel_eval import run_parallel_batches, run_parallel_with_setup

os.environ.setdefault("MUJOCO_GL", "egl")

TRIAL_TIMEOUT_SECONDS = 1000
# MULTITURN_LIMIT = 30
MULTITURN_LIMIT = 3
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
    # server_url: str = "http://128.32.175.42:8110/chat/completions"  # macmini nv server jump
    server_url: str = "http://127.0.0.1:8110/chat/completions"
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
        "http://127.0.0.1:8110/chat/completions"  # macmini jump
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

    use_parallel_ensemble: bool | None = None

    use_multimodel: bool | None = None

    use_wrist_camera: bool | None = None
    """Whether to use the wrist camera for rendering."""

    allow_initial_vlm_query: bool | None = None
    """Whether to allow the initial VLM query."""

    enable_skill_refinement: bool | None = None
    """Whether to refine skills after each trial based on experience."""


def main(args: LaunchArgs) -> None:
    """Main launch entrypoint.

    Orchestrates the entire execution pipeline:
    1. Loads and merges the environment configuration from YAML and CLI arguments.
    2. Sets up the output directory if needed.
    3. Distributes trials across parallel workers (or runs sequentially if num_workers=1).
    4. Aggregates results and prints/saves a summary report.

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

    if args.use_oracle_code:
        args.model = "oracle"
    if config["output_dir"]:
        new_out_dir = config["output_dir"].split("/")
        new_out_dir.insert(-1, str(args.model).replace("/", "_"))
        new_out_dir = "/".join(new_out_dir)
        Path(new_out_dir).mkdir(parents=True, exist_ok=True)
        config["output_dir"] = new_out_dir

    # Run trials
    trial_ids = list(range(1, config["total_trials"] + 1))
    if "resume_idx" in config and config["resume_idx"] is not None:
        trial_ids = list(range(config["resume_idx"], config["total_trials"] + 1))

    if config["num_workers"] > 1:
        # Use dynamic work distribution for better load balancing
        setup_fn = functools.partial(_worker_setup, env_factory=env_factory, args=args)
        trial_fn = functools.partial(_run_single_trial_worker, args=args, config=config)
        summaries = run_parallel_with_setup(
            trial_ids,
            num_workers=config["num_workers"],
            setup_fn=setup_fn,
            trial_fn=trial_fn,
        )
    else:
        summaries = _run_trial_batch(trial_ids, args=args, env_factory=env_factory, config=config)

    summaries.sort(key=lambda item: item.trial)

    _print_and_save_summary(summaries, args, config, start_time)

    # save initial prompt to a directory, then a file
    os.makedirs(os.path.join(config["output_dir"], "aaa_done_flag"), exist_ok=True)
    with open(os.path.join(config["output_dir"], "aaa_done_flag", "aaa_done_flag.txt"), "w") as f:
        f.write("1")

    if server_procs is not None:
        for server_proc in server_procs:
            server_proc.terminate()
            server_proc.join()

def _inject_model_query_fn(env: CodeExecutionEnvBase, args: "LaunchArgs") -> None:
    """Inject a model query function into the environment's APIs for skill generation."""
    if hasattr(env, "set_model_query_fn"):
        query_fn = functools.partial(_query_model, args)
        env.set_model_query_fn(query_fn)


def _worker_setupold(*, env_factory: dict[str, Any]) -> tuple[Any, str | None]:
    """Setup function for parallel workers. Creates environment once per worker.

    Args:
        env_factory: Factory dictionary to instantiate the environment.

    Returns:
        Tuple of (environment, multi_turn_prompt).
    """
    env = instantiate(env_factory)
    multi_turn_prompt = env_factory["cfg"].get("multi_turn_prompt", None)
    return (env, multi_turn_prompt)

def _worker_setup(*, env_factory: dict[str, Any], args: "LaunchArgs | None" = None) -> tuple[Any, str | None]:
    env = instantiate(env_factory)
    multi_turn_prompt = env_factory["cfg"].get("multi_turn_prompt", None)
    if args is not None:
        _inject_model_query_fn(env, args)
    return (env, multi_turn_prompt)


def _run_single_trial_worker(
    state: tuple[Any, str | None],
    trial: int,
    *,
    args: LaunchArgs,
    config: dict[str, Any],
) -> TrialSummary:
    """Run a single trial using pre-initialized worker state.

    Args:
        state: Tuple of (environment, multi_turn_prompt) from _worker_setup.
        trial: Trial index to execute.
        args: Global launch arguments.
        config: Execution configuration.

    Returns:
        TrialSummary for this trial.
    """
    env, multi_turn_prompt = state

    for attempt in range(MAX_TRIAL_RETRIES):
        try:
            is_last_attempt = attempt == MAX_TRIAL_RETRIES - 1
            summary = _run_single_trial_with_timeout(
                env=env,
                trial=trial,
                args=args,
                config=config,
                multi_turn_prompt=multi_turn_prompt,
                timeout_s=TRIAL_TIMEOUT_SECONDS,
                raise_on_timeout=not is_last_attempt,
            )
            return summary
        except TimeoutError:
            print(
                f"Trial {trial} timed out (attempt {attempt + 1}/{MAX_TRIAL_RETRIES}). Retrying..."
            )
            continue

    # If all retries exhausted, return a failure summary
    return TrialSummary(
        trial=trial,
        success=False,
        reward=0.0,
        terminated=False,
        truncated=True,
        sandbox_rc=1,
        log=f"Trial {trial} failed after {MAX_TRIAL_RETRIES} timeout retries",
        task_completed=False,
        code_path=None,
        num_regenerations=0,
        num_finishes=0,
        num_code_blocks=0,
    )


def _run_trial_batch(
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
    # OmniGibson / Isaac Sim reads sys.argv and can crash on unknown flags (e.g., our --config-path).
    # Strip our CLI args while instantiating the env to avoid passing them through to SimulationApp.
    original_sys_argv = sys.argv[:]
    try:
        sys.argv = sys.argv[:1]
        env = instantiate(env_factory)
    finally:
        sys.argv = original_sys_argv

    # Parses the env_config.yaml file and gets the multi_turn_prompt if it exists
    multi_turn_prompt = env_factory["cfg"].get("multi_turn_prompt", None)

    summaries: list[TrialSummary] = []
    for trial in tqdm(trial_indices, desc="Running Trials"):
        summary = None
        for attempt in range(MAX_TRIAL_RETRIES):
            try:
                is_last_attempt = attempt == MAX_TRIAL_RETRIES - 1
                summary = _run_single_trial_with_timeout(
                    env=env,
                    trial=trial,
                    args=args,
                    config=config,
                    multi_turn_prompt=multi_turn_prompt,
                    timeout_s=TRIAL_TIMEOUT_SECONDS,
                    raise_on_timeout=not is_last_attempt,
                )
                break
            except TimeoutError:
                print(
                    f"Trial {trial} timed out (attempt {attempt + 1}/{MAX_TRIAL_RETRIES}). Retrying..."
                )
                # Ensure environment is clean for next attempt if possible
                # The next call to _run_single_trial will reset the env, which is sufficient.
                continue

        if summary is not None:
            summaries.append(summary)

    summaries.sort(key=lambda item: item.trial)

    return summaries


def _run_single_trial_with_timeout(
    env: CodeExecutionEnvBase,
    trial: int,
    args: LaunchArgs,
    config: dict[str, Any],
    multi_turn_prompt: str | None,
    timeout_s: float,
    raise_on_timeout: bool = False,
) -> TrialSummary:
    """Run a single trial with a wall-clock timeout."""

    timeout_seconds = max(1, int(timeout_s))
    timed_out = False

    def _timeout_handler(signum: int, frame) -> None:  # type: ignore[override]
        nonlocal timed_out
        timed_out = True
        raise TimeoutError(f"Trial {trial} exceeded {timeout_seconds} seconds")

    previous_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout_seconds)
    partial_artifacts = {}
    try:
        return _run_single_trial(
            env, trial, args, config, multi_turn_prompt, partial_artifacts=partial_artifacts
        )
    except BaseException as exc:
        is_timeout = timed_out or isinstance(exc, TimeoutError)
        # requests may translate signal interruptions into its own timeout errors
        try:
            import requests as _requests  # type: ignore

            is_timeout = is_timeout or isinstance(exc, _requests.exceptions.Timeout)
        except Exception:
            pass

        if not is_timeout:
            raise

        if raise_on_timeout:
            raise TimeoutError(f"Trial {trial} timed out") from exc

        print(f"Trial {trial} timed out after {timeout_seconds} seconds")

        # Recover data from partial_artifacts
        raw_code = partial_artifacts.get("raw_code", "")
        code_blocks = partial_artifacts.get("code_blocks", [])
        code_block_metadata = partial_artifacts.get("code_block_metadata", [])

        annotated_blocks = []
        for i, (block, metadata) in enumerate(zip(code_blocks, code_block_metadata)):
            if metadata.get("regenerated", False):
                header = f"# Code block {i}"
            else:
                header = f"# Code block {i}"
            annotated_blocks.append(f"{header}\n{block}")
        final_code = "\n\n".join(annotated_blocks)

        all_responses = partial_artifacts.get("all_responses", [])
        visual_feedback_imgs = partial_artifacts.get("visual_feedback_imgs", [])
        ensemble_data = partial_artifacts.get("ensemble_data")
        multiturn_ensemble_data = partial_artifacts.get("multiturn_ensemble_data", [])

        info_step = partial_artifacts.get(
            "info_step", {"sandbox_rc": 1, "stdout": "", "stderr": str(exc)}
        )
        if info_step.get("stderr") == "":
            info_step["stderr"] = str(exc)
        else:
            info_step["stderr"] += f"\n\nTimeout Error: {exc}"

        reward = partial_artifacts.get("reward", 0.0)
        terminated = partial_artifacts.get("terminated", False)
        truncated = partial_artifacts.get("truncated", False)
        num_regenerations = partial_artifacts.get("num_regenerations", 0)
        num_finishes = partial_artifacts.get("num_finishes", 0)
        num_code_blocks = partial_artifacts.get("num_code_blocks", len(code_blocks))

        log_lines = [
            "-" * 100,
            f"Trial {trial} timed out after {timeout_seconds} seconds.",
            "Generated program:",
            final_code if final_code else "(no program available due to timeout)",
            "\n\nEnvironment response:",
            "  Sandbox failed: 1",
            f"  Stdout: {info_step.get('stdout', '')}",
            f"  Stderr: {info_step.get('stderr', '')}",
            f"  Reward: {reward}",
            f"  Task Completed: {info_step.get('task_completed', False)}",
            f"  Terminated: {terminated}, Truncated: {truncated}",
            f"  Num Regenerations: {num_regenerations}",
            f"  Num Finishes: {num_finishes}",
            f"  Num Code Blocks: {num_code_blocks}",
            "-" * 100,
        ]

        code_path = _save_trial_artifacts(
            config,
            trial,
            sandbox_rc=1,
            reward=reward,
            task_completed=info_step.get("task_completed", False),
            final_code=final_code,
            raw_code=raw_code,
            all_responses=all_responses,
            log_lines=log_lines,
            visual_feedback_imgs=visual_feedback_imgs,
            ensemble_data=ensemble_data,
            multiturn_ensemble_data=multiturn_ensemble_data,
        )

        return TrialSummary(
            trial=trial,
            success=False,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            sandbox_rc=1,
            log="\n".join(log_lines),
            task_completed=info_step.get("task_completed", False),
            code_path=code_path,
            num_regenerations=num_regenerations,
            num_finishes=num_finishes,
            num_code_blocks=num_code_blocks,
        )
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)

def _get_tracker_from_env(env):
    """Extract the CommonMistakeTracker from any API attached to the environment."""
    for api in env._apis.values():
        if hasattr(api, "_mistake_tracker"):
            return api._mistake_tracker
    return None


def _get_scenario_name(env: CodeExecutionEnvBase) -> str:
    """Derive a clean scenario name from the environment class name.

    Uses the environment's class name (e.g. ``FrankaLiberoPickPlaceCodeEnv``
    -> ``franka_libero_pick_place``) instead of the task prompt to avoid
    garbage scenario names like ``"prompt:_|"`` or full-sentence keys.
    """
    # Primary: use class name, strip trailing "CodeEnv" / "Env" and convert CamelCase to snake_case
    cls_name = type(env).__name__
    # Strip common suffixes
    for suffix in ("CodeEnv", "Env"):
        if cls_name.endswith(suffix):
            cls_name = cls_name[: -len(suffix)]
            break
    # CamelCase -> snake_case
    import re
    scenario = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", cls_name).lower()
    if scenario:
        return scenario
    return "unknown_task"



def _inject_scenario_context(env, obs: dict) -> None:
    """Inject past experience (mistakes & successes) into the initial prompt."""
    tracker = _get_tracker_from_env(env)
    if tracker is None:
        return

    scenario = _get_scenario_name(env)
    scenario_briefing = tracker.get_scenario_summary(scenario)
    common_mistakes = tracker.get_all_common_mistakes(min_frequency=2)

    has_scenario_history = "No history recorded" not in scenario_briefing
    has_common_mistakes = "No frequently recurring" not in common_mistakes

    if not has_scenario_history and not has_common_mistakes:
        return

    context_parts = [
        "\n\n--- PAST EXPERIENCE (from previous trials) ---",
        "Use the information below to avoid known mistakes and build on successful approaches.",
        "You may also call get_scenario_briefing(), get_common_mistakes(), or search_past_mistakes() for more detail.",
    ]
    if has_scenario_history:
        context_parts.append(f"\n{scenario_briefing}")
    if has_common_mistakes:
        context_parts.append(f"\n{common_mistakes}")
    context_parts.append("--- END PAST EXPERIENCE ---\n")

    experience_text = "\n".join(context_parts)
    obs["full_prompt"][-1]["content"][0]["text"] += experience_text


def _get_mistake_context_for_stderr(env, stderr: str) -> str:
    """Search past mistakes relevant to the current error and return context."""
    tracker = _get_tracker_from_env(env)
    if tracker is None:
        return ""

    stderr_lower = stderr.lower()
    search_terms = []
    keyword_pairs = [
        ("grasp", "grasp"), ("gripper", "gripper"), ("collision", "collision"),
        ("segment", "segment"), ("mask", "mask"), ("sam", "perception"),
        ("plan", "planning"), ("trajectory", "trajectory"), ("ik", "ik"),
        ("timeout", "timeout"), ("attributeerror", "attributeerror"),
        ("valueerror", "valueerror"), ("typeerror", "typeerror"),
    ]
    for keyword, term in keyword_pairs:
        if keyword in stderr_lower:
            search_terms.append(term)

    if not search_terms:
        return ""

    all_results = []
    seen_ids = set()
    for term in search_terms:
        results = tracker.search_mistakes(term)
        for scenario_name, m in results:
            if m["id"] not in seen_ids:
                seen_ids.add(m["id"])
                all_results.append((scenario_name, m))

    if not all_results:
        return ""

    lines = [
        "--- RELEVANT PAST MISTAKES (similar errors seen before) ---",
        "Consider these resolutions when fixing the current error:",
    ]
    for scenario_name, m in all_results[:5]:
        freq = m.get("frequency", 1)
        lines.append(f"  [{scenario_name}] [{m['category']}] (seen {freq}x): {m['description']}")
        if m.get("resolution"):
            lines.append(f"    Resolution: {m['resolution']}")
    lines.append("--- END PAST MISTAKES ---")
    return "\n".join(lines)


def _categorize_error(stderr: str) -> str:
    """Categorize an error based on stderr content using prioritized pattern matching.

    Pattern groups are checked in priority order (most specific first) so that
    e.g. "grasp" errors aren't mis-classified as "planning" just because they
    also mention a trajectory.
    """
    stderr_lower = stderr.lower()
    # Priority-ordered: check most specific patterns first
    category_patterns = [
        ("grasp_failure", [
            "grasp", "gripper", "grip failed", "failed to grasp",
            "no grasp", "grasp score", "contact_graspnet",
        ]),
        ("perception", [
            "segment", "mask", "sam", "molmo", "no masks",
            "could not segment", "detection failed", "point_prompt",
            "no rgb", "no depth",
        ]),
        ("collision", [
            "collision", "contact", "self-collision", "in collision",
            "obstacle", "collides",
        ]),
        ("placement", [
            "placement", "place failed", "drop", "basket",
            "wrong position", "target pose",
        ]),
        ("approach", [
            "approach", "pre-grasp", "approach angle",
            "unreachable", "out of reach",
        ]),
        ("planning", [
            "plan", "trajectory", "ik", "inverse kinematics",
            "motion plan", "curobo", "no solution", "infeasible",
            "joint limit",
        ]),
        ("timing", [
            "timeout", "timed out", "time limit", "max steps",
            "exceeded", "too slow",
        ]),
    ]
    for category, patterns in category_patterns:
        if any(p in stderr_lower for p in patterns):
            return category

    # Check for common Python exceptions
    exception_patterns = [
        "attributeerror", "typeerror", "valueerror", "keyerror",
        "indexerror", "nameerror", "importerror", "runtimeerror",
    ]
    if any(e in stderr_lower for e in exception_patterns):
        return "general"

    return "general"


def _auto_record_trial_result(
    env: CodeExecutionEnvBase,
    trial: int,
    success: bool,
    reward: float,
    task_completed: bool,
    sandbox_rc: int,
    stderr: str,
    final_code: str,
) -> None:
    """Automatically record trial outcome to the CommonMistakeTracker.

    Called after every trial completes. Looks for a CommonMistakeTracker
    on any API attached to the environment and records the result.
    This runs outside of generated code so mistakes/successes are logged
    even when the LLM doesn't explicitly call the tracking APIs.
    """
    tracker = _get_tracker_from_env(env)
    if tracker is None:
        return

    scenario = _get_scenario_name(env)

    if task_completed and reward > 0:
        # Build a structured success description
        desc_parts = [f"Trial {trial} succeeded"]
        desc_parts.append(f"reward={reward:.3f}")
        if sandbox_rc == 0:
            desc_parts.append("clean execution (no errors)")
        else:
            desc_parts.append(f"sandbox_rc={sandbox_rc}")
        description = ". ".join(desc_parts)

        tracker.record_success(
            scenario,
            final_code,
            description=description,
            reward=float(reward),
            task_completed=True,
            context={"trial": trial, "sandbox_rc": sandbox_rc},
        )
    elif sandbox_rc != 0 or not task_completed:
        # Extract a short, meaningful description from stderr
        stderr_lines = stderr.strip().splitlines()
        # Take the last non-empty line (usually the actual error)
        error_desc = "Unknown error"
        for line in reversed(stderr_lines):
            line = line.strip()
            if line and not line.startswith("Traceback") and not line.startswith("  "):
                error_desc = line[:200]
                break

        category = _categorize_error(stderr)

        tracker.record_mistake(
            scenario,
            error_desc,
            category=category,
            error_message=stderr[:2000],
            code_snippet=final_code[:2000],
            severity="high" if sandbox_rc != 0 else "medium",
            context={"trial": trial, "reward": float(reward), "sandbox_rc": sandbox_rc},
        )

def _run_single_trial(
    env: CodeExecutionEnvBase,
    trial: int,
    args: LaunchArgs,
    config: dict[str, Any],
    multi_turn_prompt: str | None,
    partial_artifacts: dict[str, Any] | None = None,
) -> TrialSummary:
    """Execute a single trial end-to-end.

    This function handles:
    1. Resetting the environment.
    2. Querying the VLM/LLM for initial code generation.
    3. Executing the generated code block-by-block in the environment.
    4. Handling multi-turn interactions (regenerate, finish) if configured.
    5. Recording logs, rewards, and video artifacts.

    Args:
        env: The instantiated environment.
        trial: The trial index.
        args: Launch arguments.
        config: Configuration dictionary.
        multi_turn_prompt: Optional prompt template for multi-turn interactions.
        partial_artifacts: Optional dictionary to store partial results (for timeout recovery).

    Returns:
        A summary of the trial execution including success status and logs.
    """
    trial_start_time = time.time()
    obs, _ = env.reset(options={'trial': trial}, seed=trial)

    # So APIs (e.g. FrankaLiberoApi) can write debug/rgb+mask to the trial output directory
    if config.get("output_dir"):
        trial_running_dir = Path(config["output_dir"]) / f"trial_{trial:02d}_running"
        trial_running_dir.mkdir(parents=True, exist_ok=True)
        env.low_level_env.output_dir = str(trial_running_dir)

    # Deepcopy full_prompt to avoid accumulating modifications in the reused env instance
    obs["full_prompt"] = copy.deepcopy(obs["full_prompt"])

    # If libero env, get high level goal from env
    if hasattr(env.low_level_env, "handle"):
        libero_handle = env.low_level_env.handle
        if hasattr(libero_handle, "task_language") and "libero_environment_goal" in obs["full_prompt"][-1]["content"][0]["text"]:
            libero_env_goal = getattr(libero_handle, "task_language")
            obs["full_prompt"][-1]["content"][0]["text"] = obs["full_prompt"][-1]["content"][0]["text"].replace(
                "{libero_environment_goal}", libero_env_goal
            )

        #     import pdb; pdb.set_trace()

        # # obs["full_prompt"][-1]["content"][0]["text"].format(
        # import pdb; pdb.set_trace()


    if config["record_video"] and hasattr(env, "enable_video_capture"):
        env.enable_video_capture(True, clear=True)

    raw_code = None
    final_code = None
    code_block_idx = 0
    code_blocks = []
    code_block_metadata = []  # Track origin of each code block
    num_regenerations = 0
    num_finishes = 0
    num_code_blocks = 0
    all_responses = []
    visual_feedback_imgs = []
    visual_feedback_base64_history = []
    stderr_history = []
    sandbox_rc_override = None

    info_step = {"sandbox_rc": -1, "stdout": "", "stderr": ""}
    reward = 0.0
    terminated = truncated = False

    if partial_artifacts is not None:
        partial_artifacts.update(
            {
                "raw_code": raw_code,
                "final_code": final_code,
                "code_blocks": code_blocks,
                "code_block_metadata": code_block_metadata,
                "all_responses": all_responses,
                "visual_feedback_imgs": visual_feedback_imgs,
                "info_step": info_step,
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "num_regenerations": num_regenerations,
                "num_finishes": num_finishes,
                "num_code_blocks": num_code_blocks,
            }
        )

    img_differencing_args = ModelQueryArgs(
        model=args.img_differencing_model,
        server_url=args.img_differencing_model_server_url,
        api_key=args.img_differencing_model_api_key,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        reasoning_effort=args.reasoning_effort,
        debug=args.debug,
    )

    # Initial code generation
    if config["use_oracle_code"]:
        raw_code = env.oracle_code
        # save oracle code to a file
        with open(os.path.join(config["output_dir"], "oracle_code.py"), "w") as f:
            f.write(raw_code)
        reasoning = None

    if config["use_img_differencing"]:
        assert img_differencing_args.model in VLM_MODELS, (
            "Image differencing model must be in the list of VLM models"
        )

    if (
        (config["use_visual_feedback"] and args.model in VLM_MODELS)
        or (config["use_img_differencing"] and img_differencing_args.model in VLM_MODELS)
    ) and hasattr(env, "render"):
        initial_visual_feedback_base64_list, initial_visual_feedback_img_list = _get_visual_feedback(env, use_wrist_camera=config["use_wrist_camera"])
        visual_feedback_imgs.append(initial_visual_feedback_img_list)
        visual_feedback_base64_history.append(initial_visual_feedback_base64_list) # Keep history as list of lists
        # Necessary to save a copy of the task description since it will be modified later
        task_description = copy.deepcopy(obs["full_prompt"][-1]["content"][0]["text"])

    if config["use_visual_feedback"]:
        obs["full_prompt"][-1]["content"][0]["text"] += (
            "\n\nIncluded below is an image of the initial state of the environment."
        )
        for i, img_url in enumerate(initial_visual_feedback_base64_list):
            if i == 0:
                obs["full_prompt"][-1]["content"].append(
                    {"type": "text", "text": "This is an image of the initial state of the environment from the external camera."}
                )
            else:
                obs["full_prompt"][-1]["content"].append(
                    {"type": "text", "text": "This is an image of the initial state of the environment from the wrist camera."}
                )
            obs["full_prompt"][-1]["content"].append(
                {"type": "image_url", "image_url": {"url": img_url}}
            )

    if config["use_img_differencing"]:
        # TODO: need to better prompt with there being a robot or smth
        initial_env_description_prompt_content = [
            {
                "type": "text",
                "text": task_description,
            },
            {
                "type": "text",
                "text": "Describe the initial state of the environment with the goal of the task in mind. You should try to provide objective information and no assumptions. Do *NOT* write any code.",
            },
        ]

        for i, img_url in enumerate(initial_visual_feedback_base64_list):
            if i == 0:
                initial_env_description_prompt_content.append(
                    {"type": "text", "text": "This is an image of the initial state of the environment from the external camera."}
                )
            else:
                initial_env_description_prompt_content.append(
                    {"type": "text", "text": "This is an image of the initial state of the environment from the wrist camera."}
                )
            initial_env_description_prompt_content.append(
                {"type": "image_url", "image_url": {"url": img_url}}
            )

        initial_env_description_prompt = [
            {
                "role": "system",
                "content": "You are a helpful assistant that describes the initial state of the environment with the goal of the task in mind. You should try to provide objective information and no assumptions. Do *NOT* write any code.",
            }
        ]
        initial_env_description_prompt.append(
            {"role": "user", "content": initial_env_description_prompt_content}
        )
        initial_env_description_out = _query_model(
            img_differencing_args, initial_env_description_prompt
        )
        initial_env_description = initial_env_description_out["content"]
        initial_img_differencing_feedback = f"The initial state of the environment is described as follows:\n{initial_env_description}"
        obs["full_prompt"][-1]["content"][0]["text"] += f"\n\n{initial_img_differencing_feedback}"

    # ---- Inject past experience (mistakes & successes) into initial prompt ---- #
    _inject_scenario_context(env, obs)

    ensemble_data = None
    multiturn_ensemble_data = []  # List to store ensemble data from each regeneration
    while raw_code is None:
        with open(os.path.join(config["output_dir"], "initial_prompt.txt"), "w") as f:
            f.write(str(obs["full_prompt"]))

        if config["use_parallel_ensemble"]:
            if config.get("use_multimodel", False):
                print("RUNNING MULTIMODEL ENSEMBLE QUERY")
                out = _query_model_ensemble(args, obs["full_prompt"], is_multiturn=False)
            else:
                print("RUNNING SINGLE MODEL ENSEMBLE QUERY")
                out = _query_single_model_ensemble(args, obs["full_prompt"], args.model, is_multiturn=False)
            ensemble_data = {
                "ensemble_candidates_txt": out["ensemble_candidates_txt"],
                "ensemble_synthesis_txt": out["ensemble_synthesis_txt"],
            }
        else:
            out = _query_model(args, obs["full_prompt"])
        raw_code = out["content"]
        reasoning = out["reasoning"]

        if partial_artifacts is not None:
            partial_artifacts["raw_code"] = raw_code
            partial_artifacts["ensemble_data"] = ensemble_data
            partial_artifacts["multiturn_ensemble_data"] = multiturn_ensemble_data

    initial_blocks = _extract_code(raw_code)

    # if initial_blocks[-1] != "" and multi_turn_prompt is not None: # if last block is not empty, add fake breakpoint
    #     initial_blocks.append("")

    code_blocks.extend(initial_blocks)
    # Mark initial blocks as generation 0
    code_block_metadata.extend([{"generation": 0, "regenerated": False}] * len(initial_blocks))
    all_responses.append(
        {
            "block_idx": [code_block_idx],
            "code_blocks": initial_blocks,
            "decision": "initial",
            "initial_prompt": copy.deepcopy(obs["full_prompt"]),
            "reasoning": reasoning if reasoning is not None else "",
        }
    )

    info_step = {"sandbox_rc": -1, "stdout": "", "stderr": ""}
    reward = 0.0
    terminated = truncated = False

    # max_turns=0: run only first block (oracle) then exit, no multi-turn model query
    multiturn_limit = config.get("max_turns", MULTITURN_LIMIT)
    effective_limit = 1 if multiturn_limit == 0 else multiturn_limit

    while code_block_idx < len(code_blocks) and code_block_idx < effective_limit:
        code = code_blocks[code_block_idx]
        code_block_idx += 1

        obs_next, reward, terminated, truncated, info_step = env.step(code)


        if partial_artifacts is not None:
            partial_artifacts.update(
                {
                    "info_step": info_step,
                    "reward": reward,
                    "terminated": terminated,
                    "truncated": truncated,
                }
            )

        obs = obs_next

        # Multi-turn code generation (skip when max_turns=0 so we only run oracle and exit)
        if multi_turn_prompt and multiturn_limit != 0:
            # Compute the executed and remaining code blocks
            executed_code = "\n".join(code_blocks[:code_block_idx])
            # remaining_code = "\n".join(code_blocks[code_block_idx:])
            if (
                "terminated episode" in info_step["stderr"]
            ):  # Doing this by string match is slightly sus but works for now w/ only robosuite
                truncated = True
                break

            complete_multi_turn_prompt = multi_turn_prompt.format(
                executed_code=executed_code,
                #remaining_code=remaining_code,
                console_stdout=info_step["stdout"],
                console_stderr=info_step["stderr"],
                task_completed=info_step.get("task_completed", "unknown"),
                reward=reward,
            )

            if info_step["stderr"] != "":
                stderr_history.append(
                    info_step["stderr"]
                )  # append stderr to history since it only reflects latest executed code block
                            # Inject relevant past mistakes into the multi-turn prompt
                mistake_context = _get_mistake_context_for_stderr(env, info_step["stderr"])
                if mistake_context:
                    complete_multi_turn_prompt += f"\n\n{mistake_context}"
            visual_feedback_base64_list = None

            if (
                (config["use_visual_feedback"] and args.model in VLM_MODELS)
                or (config["use_img_differencing"] and img_differencing_args.model in VLM_MODELS)
            ) and hasattr(env, "render"):
                visual_feedback_base64_list, visual_feedback_img_list = _get_visual_feedback(env, use_wrist_camera=config["use_wrist_camera"])
                visual_feedback_imgs.append(visual_feedback_img_list)
                visual_feedback_base64_history.append(visual_feedback_base64_list)

            img_differencing_feedback = None
            if config["use_img_differencing"] and len(visual_feedback_base64_history) >= 2:
                img_differencing_prompt_content = [
                    {
                        "type": "text",
                        "text": task_description,
                    },
                    {
                        "type": "text",
                        "text": "Describe the difference between the current state of the environment and the previous state of the environment with the goal of the task in mind and whether the task has been completed. You should try to provide objective information and no assumptions. Do *NOT* write any code..",
                    },
                    {
                        "type": "text",
                        "text": "Previous state:",
                    },
                ]

                for i, img_url in enumerate(visual_feedback_base64_history[-2]):
                    if i == 0:
                        img_differencing_prompt_content.append(
                            {"type": "text", "text": "This is an image of the previous state of the environment from the external camera."}
                        )
                    else:
                        img_differencing_prompt_content.append(
                            {"type": "text", "text": "This is an image of the previous state of the environment from the wrist camera."}
                        )
                    img_differencing_prompt_content.append(
                        {"type": "image_url", "image_url": {"url": img_url}}
                    )

                img_differencing_prompt_content.append({
                    "type": "text",
                    "text": "Current state:",
                })

                for i, img_url in enumerate(visual_feedback_base64_history[-1]):
                    if i == 0:
                        img_differencing_prompt_content.append(
                            {"type": "text", "text": "This is an image of the current state of the environment from the external camera."}
                        )
                    else:
                        img_differencing_prompt_content.append(
                            {"type": "text", "text": "This is an image of the current state of the environment from the wrist camera."}
                        )
                    img_differencing_prompt_content.append(
                        {"type": "image_url", "image_url": {"url": img_url}}
                    )
                img_differencing_prompt = [
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that describes the difference between the current state of the environment and the previous state of the environment with the goal of the task in mind and whether the task has been completed. You should try to provide objective information and no assumptions. Do *NOT* write any code.",
                    }
                ]
                img_differencing_prompt.append(
                    {"role": "user", "content": img_differencing_prompt_content}
                )
                img_diff_response = _query_model(img_differencing_args, img_differencing_prompt)
                img_differencing_feedback = img_diff_response["content"]

            # Need to zero this out if we're doing img differencing but not visual feedback
            if not config["use_visual_feedback"]:
                visual_feedback_base64_list = None

            if args.use_legacy_multi_turn_decision_prompt:
                print("Using legacy multi-turn decision prompt")
                multi_turn_decision_prompt = _build_multi_turn_decision_prompt_legacy(
                    obs, complete_multi_turn_prompt, visual_feedback_base64_list, img_differencing_feedback
                )
            else:
                # print("Using default multi-turn decision prompt")
                multi_turn_decision_prompt = _build_multi_turn_decision_prompt(
                    obs, complete_multi_turn_prompt, visual_feedback_base64_list, img_differencing_feedback
                )

            if config["use_parallel_ensemble"]:
                if config.get("use_multimodel", False):
                    print("RUNNING MULTITURN MULTIMODEL ENSEMBLE QUERY")
                    out = _query_model_ensemble(args, multi_turn_decision_prompt, is_multiturn=True)
                else:
                    print("RUNNING MULTITURN SINGLE MODEL ENSEMBLE QUERY")
                    out = _query_single_model_ensemble(args, multi_turn_decision_prompt, args.model, is_multiturn=True)
                content = out
                # Save ensemble data for this regeneration
                multiturn_ensemble_data.append({
                    "regeneration": num_regenerations + 1,
                    "ensemble_candidates_txt": out.get("ensemble_candidates_txt", ""),
                    "ensemble_synthesis_txt": out.get("ensemble_synthesis_txt", ""),
                })
            else:
                content = _query_model(args, multi_turn_decision_prompt)
            reasoning = content["reasoning"]
            decision, new_code = _parse_multi_turn_decision(content["content"])

            if decision == "regenerate":
                print("Model chose to regenerate code")
                new_blocks = _extract_code(new_code)
                all_responses.append(
                    {
                        "multi_turn_prompt": multi_turn_decision_prompt,
                        "block_idx": [code_block_idx],
                        "code_blocks": new_blocks,
                        "decision": "regenerate",
                        "reasoning": reasoning if reasoning is not None else "",
                    }
                )
                # Remove remaining blocks and their metadata
                del code_blocks[code_block_idx:]
                del code_block_metadata[code_block_idx:]
                # Add new blocks with regeneration metadata
                code_blocks.extend(new_blocks)
                code_block_metadata.extend(
                    [
                        {
                            "generation": num_regenerations + 1,
                            "regenerated": True,
                            "regenerated_at_idx": code_block_idx,
                        }
                    ]
                    * len(new_blocks)
                )
                num_regenerations += 1
                if partial_artifacts is not None:
                    partial_artifacts["num_regenerations"] = num_regenerations
            elif decision == "finish":
                trial_success = bool(reward == 1.0)
                all_responses.append(
                    {
                        "multi_turn_prompt": multi_turn_decision_prompt,
                        "decision": "finish",
                        "trial_success": trial_success,
                        "reasoning": reasoning
                        if reasoning is not None
                        else new_code
                        if new_code is not None
                        else "",
                        "reasoning": reasoning
                        if reasoning is not None
                        else new_code
                        if new_code is not None
                        else "",
                    }
                )
                print("Model chose to finish")
                num_finishes += 1
                if partial_artifacts is not None:
                    partial_artifacts["num_finishes"] = num_finishes
                break

        print(f"Code block {code_block_idx} done")
        print(f"Number of code blocks: {len(code_blocks)}")

        # Join code blocks with metadata comments
        annotated_blocks = []
        for i, (block, metadata) in enumerate(zip(code_blocks, code_block_metadata, strict=False)):
            if metadata["regenerated"]:
                header = f"# Code block {i}"
            else:
                header = f"# Code block {i}"
            annotated_blocks.append(f"{header}\n{block}")

        final_code = "\n\n".join(annotated_blocks)

        log_lines = [
            "-" * 100,
            "Generated program:",
            final_code,
        ]
        # Save the results (generated code, stdout/stderr logs, visual feedback images)
        code_path = _save_trial_artifacts(
            config,
            trial,
            info_step["sandbox_rc"],
            reward,
            info_step["task_completed"],
            "\n\n".join(annotated_blocks),
            raw_code,
            all_responses,
            log_lines,
            visual_feedback_imgs,
        )
        # Save rollout video
        if config["record_video"] and hasattr(env, "get_video_frames"):
            frames = env.get_video_frames(clear=True)
            if frames and config["output_dir"]:
                if isinstance(frames, list):
                    _write_video(
                        frames,
                        os.path.join(
                            config["output_dir"],
                            f"trial_{trial:02d}_sandboxrc_{info_step['sandbox_rc']}_reward_{reward:.3f}_taskcompleted_{int(info_step['task_completed'])}",
                        ),
                        suffix=f"{reward:.3f}_{len(code_blocks)}",
                    )
                elif isinstance(frames, dict):
                    for key, frame in frames.items():
                        _write_video(
                            frame,
                            os.path.join(
                                config["output_dir"],
                                f"trial_{trial:02d}_sandboxrc_{info_step['sandbox_rc']}_reward_{reward:.3f}_taskcompleted_{int(info_step['task_completed'])}",
                            ),
                            suffix=f"{reward:.3f}_{len(code_blocks)}_{key}",
                        )

    print("Code blocks done")

    # Join code blocks with metadata comments
    annotated_blocks = []
    for i, (block, metadata) in enumerate(zip(code_blocks, code_block_metadata, strict=False)):
        if metadata["regenerated"]:
            header = f"# Code block {i}"
        else:
            header = f"# Code block {i}"
        annotated_blocks.append(f"{header}\n{block}")

    final_code = "\n\n".join(annotated_blocks)
    num_code_blocks += len(code_blocks)

    if partial_artifacts is not None:
        partial_artifacts["final_code"] = final_code
        partial_artifacts["num_code_blocks"] = num_code_blocks

    log_lines = [
        "-" * 100,
        "Generated program:",
        final_code,
    ]

    if (
        "executing action in terminated episode" in info_step["stderr"]
    ):  # Doing this by string match is slightly sus but works for now w/ only robosuite
        sandbox_rc_override = 0  # we don't want sandbox rc to be 1 if max steps are reached

    if sandbox_rc_override is not None:
        info_step["sandbox_rc"] = (
            sandbox_rc_override  # if agent chooses to continue when stderr is not empty, the rest of the code is not executable
        )

    if len(stderr_history) > 0:
        stderr = "\n\n".join(stderr_history)
    else:
        stderr = info_step["stderr"]

    log_lines.extend(
        [
            "\n\nEnvironment response:",
            f"  Sandbox failed: {info_step['sandbox_rc']}",
            f"  Stdout: {info_step['stdout']}",
            f"  Stderr: {stderr}",
            f"  Reward: {reward}",
            f"  Task Completed: {info_step['task_completed']}"
            if "task_completed" in info_step
            else "N/A",
            f"  Terminated: {terminated}, Truncated: {truncated}",
            f"  Num Regenerations: {num_regenerations}",
            f"  Num Finishes: {num_finishes}",
            f"  Num Code Blocks: {num_code_blocks}",
            "-" * 100,
        ]
    )

    code_path = _save_trial_artifacts(
        config,
        trial,
        info_step["sandbox_rc"],
        reward,
        info_step["task_completed"],
        final_code,
        raw_code,
        all_responses,
        log_lines,
        visual_feedback_imgs,
        ensemble_data=ensemble_data,
        multiturn_ensemble_data=multiturn_ensemble_data,
    )
    # Save rollout video
    if config["record_video"] and hasattr(env, "get_video_frames"):
        frames = env.get_video_frames(clear=True)
        if frames and config["output_dir"]:
            if isinstance(frames, list):
                _write_video(
                    frames,
                    os.path.join(
                        config["output_dir"],
                        f"trial_{trial:02d}_sandboxrc_{info_step['sandbox_rc']}_reward_{reward:.3f}_taskcompleted_{int(info_step['task_completed'])}",
                    ),
                    suffix=f"{reward:.3f}",
                )
            elif isinstance(frames, dict):
                for key, frame in frames.items():
                    _write_video(
                        frame,
                        os.path.join(
                            config["output_dir"],
                            f"trial_{trial:02d}_sandboxrc_{info_step['sandbox_rc']}_reward_{reward:.3f}_taskcompleted_{int(info_step['task_completed'])}",
                        ),
                        suffix=f"{reward:.3f}_{key}",
                    )

    # Merge trial_running (mask images, curobo debug) into final trial directory
    if config.get("output_dir"):
        trial_running_dir = Path(config["output_dir"]) / f"trial_{trial:02d}_running"
        trial_final_dir = Path(config["output_dir"]) / f"trial_{trial:02d}_sandboxrc_{info_step['sandbox_rc']}_reward_{reward:.3f}_taskcompleted_{int(info_step['task_completed'])}"
        if trial_running_dir.exists() and trial_final_dir.exists():
            for f in trial_running_dir.iterdir():
                shutil.move(str(f), str(trial_final_dir / f.name))
            trial_running_dir.rmdir()

    success = info_step["sandbox_rc"] == 0
        # ---- Post-trial: auto-record mistakes and successes ---- #
    _auto_record_trial_result(
        env=env,
        trial=trial,
        success=success,
        reward=reward,
        task_completed=info_step.get("task_completed", False),
        sandbox_rc=info_step["sandbox_rc"],
        stderr=stderr,
        final_code=final_code or "",
    )
        # Post-trial skill refinement
    if config.get("enable_skill_refinement", False):
        try:
            task_desc = env.cfg.prompt or ""
            for api in env._apis.values():
                if hasattr(api, "refine_skills_from_experience"):
                    refinement_result = api.refine_skills_from_experience(
                        task_description=task_desc,
                        executed_code=final_code or "",
                        success=bool(info_step.get("task_completed", False)),
                        reward=float(reward),
                        stdout=info_step.get("stdout", ""),
                        stderr=stderr,
                        trial_number=trial,
                    )
                    print(f"[SkillRefinement] Trial {trial}:\n{refinement_result}")
                    break
        except Exception as e:
            print(f"[SkillRefinement] Warning: skill refinement failed for trial {trial}: {e}")
    trial_end_time = time.time()
    print(f"Trial {trial} took {trial_end_time - trial_start_time:.2f} seconds")

    # garbage collect the environment
    gc.collect()

    return TrialSummary(
        trial=trial,
        success=success,
        reward=reward,
        terminated=terminated,
        truncated=truncated,
        sandbox_rc=info_step["sandbox_rc"],
        log="\n".join(log_lines),
        task_completed=info_step.get("task_completed", None),
        code_path=code_path,
        num_regenerations=num_regenerations,
        num_finishes=num_finishes,
        num_code_blocks=num_code_blocks,
        stderr=stderr,
    )


if __name__ == "__main__":
    main(tyro.cli(LaunchArgs))
