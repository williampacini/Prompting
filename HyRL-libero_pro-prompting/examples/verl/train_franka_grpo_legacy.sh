#!/usr/bin/env bash # stable, pre code refactor training that still works after refactoring
set -euo pipefail

DATE=$(date +%m%d)
echo "DATE: ${DATE}"
DATA_SOURCE=${DATA_SOURCE:-franka_pick_place_code_env}
ENGINE=${ENGINE:-vllm}
ALGO=${ALGO:-grpo}
GROUP_SIZE=${GROUP_SIZE:-48}
TRAIN_SIZE=${TRAIN_SIZE:-1024}
VAL_SIZE=${VAL_SIZE:-1024}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-Coder-7B-Instruct}
DATA_ROOT=${DATA_ROOT:-$HOME/data/hyrl/franka}

if [[ ! -d "${DATA_ROOT}" ]]; then
  mkdir -p "${DATA_ROOT}"
  echo "Preparing dataset..."

  python -m hyrl.cli.prepare_verl_dataset \
    --output-dir "${DATA_ROOT}" \
    --train-size ${TRAIN_SIZE} \
    --val-size ${VAL_SIZE} \
    --data-source ${DATA_SOURCE}
fi

USE_KL_LOSS=false
if [[ "${ALGO}" == "grpo" ]]; then
  USE_KL_LOSS=true
fi

# Configure mini/micro batches; fall back to smaller values when the dataset is tiny.
ACTOR_MINI=${ACTOR_MINI:-512}
ACTOR_MICRO=${ACTOR_MICRO:-2}
REF_MICRO=${REF_MICRO:-8}
ROLLOUT_MICRO=${ROLLOUT_MICRO:-8}

if (( TRAIN_SIZE < ACTOR_MINI )); then
  ACTOR_MINI=${TRAIN_SIZE}
fi
if (( ACTOR_MINI < 1 )); then
  ACTOR_MINI=1
fi

if (( ACTOR_MINI < ACTOR_MICRO )); then
  ACTOR_MICRO=${ACTOR_MINI}
fi
if (( ACTOR_MICRO < 1 )); then
  ACTOR_MICRO=1
fi
if (( VAL_SIZE < REF_MICRO )); then
  REF_MICRO=${VAL_SIZE}
fi
if (( REF_MICRO < 1 )); then
  REF_MICRO=1
fi
if (( TRAIN_SIZE < ROLLOUT_MICRO )); then
  ROLLOUT_MICRO=${TRAIN_SIZE}
fi
if (( ROLLOUT_MICRO < 1 )); then
  ROLLOUT_MICRO=1
fi

export MUJOCO_GL=egl
python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=${ALGO} \
  data.train_files=${DATA_ROOT}/train.parquet \
  data.val_files=${DATA_ROOT}/test.parquet \
  data.train_batch_size=${TRAIN_SIZE} \
  data.val_batch_size=${VAL_SIZE} \
  data.max_prompt_length=1024 \
  data.max_response_length=2048 \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.return_raw_chat=True \
  actor_rollout_ref.model.path=${MODEL_PATH} \
  actor_rollout_ref.actor.optim.lr=5e-6 \
  actor_rollout_ref.actor.use_kl_loss=${USE_KL_LOSS} \
  actor_rollout_ref.actor.kl_loss_coef=0.02 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.ppo_mini_batch_size=${ACTOR_MINI} \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ACTOR_MICRO} \
  actor_rollout_ref.rollout.name=${ENGINE} \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.agent.num_workers=25 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.75 \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${ROLLOUT_MICRO} \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.2 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${REF_MICRO} \
  algorithm.use_kl_in_reward=False \
  custom_reward_function.path=verl_agent_reward/hyrl_franka_reward.py \
  custom_reward_function.name=compute_score \
  trainer.critic_warmup=0 \
  trainer.logger=[wandb] \
  trainer.project_name=hyrl \
  trainer.experiment_name=${ALGO}_${MODEL_PATH}_${DATA_SOURCE}_${DATE} \
  trainer.n_gpus_per_node=8 \
  trainer.nnodes=1 \
  trainer.save_freq=5 \
  trainer.default_local_dir=/mnt/amlfs-02/shared/checkpoints/maxf/\${trainer.project_name}/\${trainer.experiment_name} \
  trainer.test_freq=-1 \
  trainer.total_epochs=15 \
  trainer.val_before_train=False "$@" \
  reward_model.launch_reward_fn_async=True

  # +ray_kwargs.ray_init.runtime_env.env_vars.MUJOCO_GL=egl \